"""Precompute and save TF-IDF and semantic embeddings for the knowledge base."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from app.services.matcher import MatchingEngine, load_kb_entries

BASE_DIR = Path(__file__).resolve().parent.parent
KB_PATH = BASE_DIR / "data" / "knowledge_base.json"
INDEX_DIR = BASE_DIR / "data" / "index"


def build_index(enable_semantic: bool = True) -> None:
    entries = load_kb_entries(KB_PATH)
    engine = MatchingEngine(entries=entries, enable_semantic=enable_semantic)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with (INDEX_DIR / "tfidf_index.pkl").open("wb") as f:
        pickle.dump(
            {
                "word_vectorizer": engine.word_vectorizer,
                "char_vectorizer": engine.char_vectorizer,
                "doc_matrix": engine._doc_matrix,
                "var_matrix": engine._var_matrix,
                "var_entry_indices": engine._var_entry_indices,
                "entry_ids": engine.entry_ids,
            },
            f,
        )
    print(f"Saved TF-IDF index for {len(entries)} entries to {INDEX_DIR / 'tfidf_index.pkl'}")

    if enable_semantic and engine.semantic_ready:
        np.savez_compressed(
            INDEX_DIR / "semantic_embeddings.npz",
            doc_embeddings=engine._doc_embeddings,
            var_embeddings=engine._var_embeddings,
            var_entry_indices=engine._var_entry_indices,
            entry_ids=np.array(engine.entry_ids),
            raw_text=np.array([True]),
        )
        print(
            f"Saved semantic embeddings ({engine.model_name}) to "
            f"{INDEX_DIR / 'semantic_embeddings.npz'}"
        )
    elif enable_semantic:
        print("Warning: Semantic model failed to load; only TF-IDF index was saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build PyPal retrieval indices")
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="Only build the TF-IDF index without downloading/running sentence-transformers",
    )
    args = parser.parse_args()
    build_index(enable_semantic=not args.no_semantic)
