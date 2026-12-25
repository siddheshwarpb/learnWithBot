import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.preprocess import TextPreprocessor

ApproachName = Literal["tfidf", "semantic", "hybrid"]

_WHITESPACE_RE = re.compile(r"\s+")


def _clean_raw(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", (text or "").strip())


@dataclass
class MatchCandidate:
    entry_id: str
    score: float
    tfidf_score: float
    semantic_score: float | None = None


@dataclass
class MatchResult:
    candidates: list[MatchCandidate]
    top_score: float
    second_score: float
    margin: float
    approach_used: ApproachName


class MatchingEngine:
    """Supports Approach A (TF-IDF word+char), B (Semantic), and C (Hybrid).

    Guardrail: `TextPreprocessor` is used strictly for lexical/TF-IDF matching,
    while raw unmutated text is passed to semantic embeddings (`all-MiniLM-L6-v2`).
    """

    def __init__(
        self,
        entries: list[dict],
        enable_semantic: bool = False,
        model_name: str = "all-MiniLM-L6-v2",
        hybrid_alpha: float = 0.35,
        default_approach: ApproachName = "tfidf",
        index_dir: Path | None = None,
    ) -> None:
        self.entries = entries
        self.entry_ids = [e["id"] for e in entries]
        self.preprocessor = TextPreprocessor.from_kb_entries(entries)
        self.hybrid_alpha = hybrid_alpha
        self.default_approach = default_approach
        self.model_name = model_name
        self.index_dir = index_dir
        self.semantic_ready = False
        self._embedder = None

        # Preprocessed documents for lexical/TF-IDF retrieval
        self.documents = [self._build_entry_document(e, preprocess=True) for e in entries]
        self.variation_docs: list[tuple[int, str]] = []
        # Raw unmutated documents for semantic retrieval
        self.raw_documents = [self._build_entry_document(e, preprocess=False) for e in entries]
        self.raw_variation_docs: list[tuple[int, str]] = []

        for idx, e in enumerate(entries):
            variants = [e["question"], *e.get("variations", [])]
            for v in variants:
                self.variation_docs.append((idx, self.preprocessor.preprocess(v)))
                self.raw_variation_docs.append((idx, _clean_raw(v)))

        # Approach A: Combined word + char_wb TF-IDF over preprocessed KB documents
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            token_pattern=r"(?u)\S+",
            sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )

        self.word_vectorizer.fit(self.documents)
        self.char_vectorizer.fit(self.documents)

        self._doc_matrix = self._encode_tfidf(self.documents)
        var_texts = [text for _, text in self.variation_docs]
        self._var_matrix = self._encode_tfidf(var_texts)
        self._var_entry_indices = np.array([idx for idx, _ in self.variation_docs])

        if enable_semantic:
            self.load_semantic_model()

    def _build_entry_document(self, entry: dict, preprocess: bool) -> str:
        parts = [
            entry.get("topic", ""),
            entry.get("question", ""),
            *entry.get("variations", []),
            entry.get("answer", ""),
        ]
        joined = " ".join(parts)
        return self.preprocessor.preprocess(joined) if preprocess else _clean_raw(joined)

    def _encode_tfidf(self, texts: list[str]):
        word_mat = self.word_vectorizer.transform(texts)
        char_mat = self.char_vectorizer.transform(texts)
        return hstack([word_mat * 0.65, char_mat * 0.35]).tocsr()

    def load_semantic_model(self) -> bool:
        """Load sentence-transformers model on CPU and load or precompute raw KB embeddings."""
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.model_name, device="cpu")
            npz_path = (self.index_dir / "semantic_embeddings.npz") if self.index_dir else None
            loaded_from_disk = False
            if npz_path and npz_path.exists():
                data = np.load(npz_path, allow_pickle=False)
                is_raw = bool(data["raw_text"][0]) if "raw_text" in data else False
                if (
                    is_raw
                    and list(data["entry_ids"]) == self.entry_ids
                    and len(data["var_embeddings"]) == len(self.raw_variation_docs)
                ):
                    self._doc_embeddings = data["doc_embeddings"]
                    self._var_embeddings = data["var_embeddings"]
                    loaded_from_disk = True

            if not loaded_from_disk:
                raw_var_texts = [text for _, text in self.raw_variation_docs]
                self._var_embeddings = self._embedder.encode(
                    raw_var_texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                self._doc_embeddings = self._embedder.encode(
                    self.raw_documents,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            self.semantic_ready = True
            return True
        except Exception:
            self.semantic_ready = False
            return False

    def _tfidf_scores(self, processed_query: str) -> np.ndarray:
        q_vec = self._encode_tfidf([processed_query])
        doc_sims = cosine_similarity(q_vec, self._doc_matrix).ravel()
        var_sims = cosine_similarity(q_vec, self._var_matrix).ravel()

        max_var = np.zeros(len(self.entries), dtype=np.float64)
        for entry_idx in range(len(self.entries)):
            mask = self._var_entry_indices == entry_idx
            if np.any(mask):
                max_var[entry_idx] = float(np.max(var_sims[mask]))

        return 0.70 * max_var + 0.30 * doc_sims

    def _semantic_scores(self, raw_query: str) -> np.ndarray | None:
        if not self.semantic_ready or self._embedder is None:
            return None
        q_emb = self._embedder.encode(
            [_clean_raw(raw_query)],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        doc_sims = self._doc_embeddings @ q_emb
        var_sims = self._var_embeddings @ q_emb

        max_var = np.zeros(len(self.entries), dtype=np.float64)
        for entry_idx in range(len(self.entries)):
            mask = self._var_entry_indices == entry_idx
            if np.any(mask):
                max_var[entry_idx] = float(np.max(var_sims[mask]))

        return 0.75 * max_var + 0.25 * doc_sims

    def match(
        self,
        query: str,
        approach: ApproachName | None = None,
        top_k: int = 5,
    ) -> MatchResult:
        chosen: ApproachName = approach or self.default_approach
        if chosen in ("semantic", "hybrid") and not self.semantic_ready:
            chosen = "tfidf"

        processed = self.preprocessor.preprocess(query)
        tfidf_scores = self._tfidf_scores(processed)
        sem_scores = self._semantic_scores(query) if chosen in ("semantic", "hybrid") else None

        if chosen == "semantic" and sem_scores is not None:
            final_scores = sem_scores
        elif chosen == "hybrid" and sem_scores is not None:
            final_scores = self.hybrid_alpha * tfidf_scores + (1.0 - self.hybrid_alpha) * sem_scores
        else:
            final_scores = tfidf_scores
            chosen = "tfidf"

        ranked_indices = np.argsort(-final_scores)[:top_k]
        candidates: list[MatchCandidate] = []
        for idx in ranked_indices:
            i = int(idx)
            candidates.append(
                MatchCandidate(
                    entry_id=self.entry_ids[i],
                    score=float(final_scores[i]),
                    tfidf_score=float(tfidf_scores[i]),
                    semantic_score=float(sem_scores[i]) if sem_scores is not None else None,
                )
            )

        top_score = candidates[0].score if candidates else 0.0
        second_score = candidates[1].score if len(candidates) > 1 else 0.0
        return MatchResult(
            candidates=candidates,
            top_score=top_score,
            second_score=second_score,
            margin=max(0.0, top_score - second_score),
            approach_used=chosen,
        )


def load_kb_entries(kb_path: Path) -> list[dict]:
    with kb_path.open("r", encoding="utf-8") as f:
        return json.load(f)
