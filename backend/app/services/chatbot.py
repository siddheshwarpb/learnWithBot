import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.schemas import (
    ChatMode,
    ChatResponse,
    ChatSource,
    HistoryTurn,
    RelatedTopic,
    TopicDetail,
    TopicSummary,
)
from app.services.context import QueryContextualizer
from app.services.llm_client import LLMUnavailableError, OllamaClient, build_grounded_prompt
from app.services.matcher import ApproachName, MatchingEngine
from app.services.traceback_analyzer import analyze_traceback_input


@dataclass(frozen=True)
class ThresholdConfig:
    answer_score: float
    clarify_score: float
    min_margin: float
    min_semantic_for_answer: float = 0.0
    min_suggestion_score: float = 0.25


DEFAULT_THRESHOLDS: dict[str, ThresholdConfig] = {
    "tfidf": ThresholdConfig(
        answer_score=0.42,
        clarify_score=0.28,
        min_margin=0.04,
        min_suggestion_score=0.25,
    ),
    "semantic": ThresholdConfig(
        answer_score=0.54,
        clarify_score=0.46,
        min_margin=0.02,
        min_suggestion_score=0.38,
    ),
    "hybrid": ThresholdConfig(
        answer_score=0.42,
        clarify_score=0.34,
        min_margin=0.06,
        min_semantic_for_answer=0.46,
        min_suggestion_score=0.28,
    ),
}

_GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|good morning|good afternoon|good evening|howdy|greetings|yo|sup)[\s!.,?]*$",
    re.IGNORECASE,
)
_THANKS_PATTERN = re.compile(
    r"^(thanks|thank you|thx|ty|cheers|appreciate it|got it|cool thanks)[\s!.,?]*$",
    re.IGNORECASE,
)

_OTHER_LANGUAGE_RE = re.compile(
    r"(?:^|[\s(,;:/])(?:c\+\+|c#)(?=$|[\s),.;:!?/])|"
    r"\b(?:cpp|csharp|java|javascript|js|typescript|ts|rust|golang|php|ruby|swift|kotlin|scala|perl)\b",
    re.IGNORECASE,
)

# Python-specific signals required to override an explicit non-Python language mention
_PYTHON_SPECIFIC_HINTS = {
    "python", "py", "cpython", "pythonic", "django", "fastapi", "flask",
    "pandas", "numpy", "pytest", "pip", "venv", "pydantic", "elif",
    "kwargs", "args", "__init__", "keyerror", "unboundlocalerror",
    "indentationerror", "valueerror", "indexerror", "nameerror",
    "attributeerror", "zerodivisionerror", "modulenotfounderror",
    "stopiteration", "pathlib", "itertools", "functools", "dataclasses",
}
_OFF_TOPIC_HINTS = {
    "weather", "forecast", "rain", "temperature", "match", "cricket", "football",
    "soccer", "score", "movie", "film", "song", "music", "recipe", "cook", "dinner",
    "lunch", "breakfast", "president", "capital", "country", "stock", "bitcoin",
    "joke", "horoscope", "news", "celebrity", "restaurant", "hotel", "flight",
    "doctor", "medicine", "workout", "gym", "game", "gta", "minecraft", "guitar",
    "cake", "train", "spanish",
}
_PYTHON_HINTS = {
    "python", "py", "list", "lists", "tuple", "tuples", "set", "sets", "dict",
    "dictionary", "dictionaries", "str", "string", "strings", "int", "float",
    "bool", "boolean", "var", "variable", "variables", "func", "function",
    "functions", "def", "class", "classes", "object", "oop", "loop", "loops",
    "for", "while", "if", "elif", "else", "try", "except", "finally", "raise",
    "error", "exception", "keyerror", "valueerror", "typeerror", "indexerror",
    "syntaxerror", "indentationerror", "importerror", "modulenotfounderror",
    "attributeerror", "nameerror", "zerodivisionerror", "unboundlocalerror",
    "recursionerror", "filenotfounderror", "stopiteration", "comprehension",
    "generator", "yield", "iterator", "decorator", "lambda", "pip", "venv",
    "virtual", "module", "package", "import", "file", "open", "json", "csv",
    "slice", "slicing", "sort", "sorted", "append", "extend", "pop", "strip",
    "split", "join", "range", "enumerate", "zip", "map", "filter", "args",
    "kwargs", "init", "self", "super", "inheritance", "async", "await", "f-string",
    "print", "input", "len", "type", "isinstance", "return", "break", "continue",
    "pass", "global", "scope", "closure", "recursion", "regex", "datetime",
    "collections", "pathlib", "pytest", "unittest", "traceback", "pep", "code",
}


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ChatbotService:
    """Multi-mode conversational Python study companion:
    - kb_exact (verified KB card)
    - debug_traceback (traceback & exception diagnosis)
    - synthesized (grounded local LLM fallback when enabled)
    - clarify / not_found / off_topic / greeting / invalid
    """

    MAX_QUERY_LENGTH = 500
    MAX_CODE_LENGTH = 4000

    def __init__(
        self,
        entries: list[dict],
        engine: MatchingEngine,
        thresholds: dict[str, ThresholdConfig] | None = None,
        log_path: Path | None = None,
        llm_client: OllamaClient | None = None,
        llm_enabled_default: bool = False,
    ) -> None:
        self.entries = entries
        self.entry_map: dict[str, dict] = {e["id"]: e for e in entries}
        self.engine = engine
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.log_path = log_path
        self.llm_client = llm_client
        self.llm_enabled_default = llm_enabled_default
        self.contextualizer = QueryContextualizer()

    def _to_related(self, entry_id: str) -> RelatedTopic | None:
        entry = self.entry_map.get(entry_id)
        if not entry:
            return None
        return RelatedTopic(
            id=entry["id"],
            topic=entry["topic"],
            question=entry["question"],
            level=entry["level"],
        )

    def _build_kb_response(
        self,
        entry: dict,
        message: str | None = None,
        mode: ChatMode = "kb_exact",
        source: ChatSource = "verified_kb",
        source_badge: str | None = "Verified KB",
        approach_used: str | None = None,
        is_follow_up: bool = False,
        rewritten_query: str | None = None,
        latency_ms: float = 0.0,
    ) -> ChatResponse:
        related = [
            rel
            for rid in entry.get("related", [])
            if (rel := self._to_related(rid)) is not None
        ]
        return ChatResponse(
            status="answer",
            mode=mode,
            source=source,
            source_badge=source_badge,
            message=message or entry["answer"],
            entry_id=entry["id"],
            topic=entry["topic"],
            level=entry["level"],
            python_version=entry.get("python_version", "3.11+"),
            question=entry["question"],
            answer=entry["answer"],
            code=entry["code"],
            raises_error=bool(entry.get("raises_error", False)),
            expected_error=entry.get("expected_error"),
            source_url=entry.get("source_url"),
            related=related,
            approach_used=approach_used,
            is_follow_up=is_follow_up,
            rewritten_query=rewritten_query,
            latency_ms=latency_ms,
        )

    def _looks_off_topic(self, query: str) -> bool:
        tokens = set(re.findall(r"[a-zA-Z_]+", query.lower()))
        if _OTHER_LANGUAGE_RE.search(query) and not (tokens & _PYTHON_SPECIFIC_HINTS):
            return True
        if tokens & _PYTHON_HINTS:
            return False
        if tokens & _OFF_TOPIC_HINTS:
            return True
        return False

    def _log_unanswered(self, question: str, status: str, top_id: str | None) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "status": status,
            "closest_entry_id": top_id,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def list_topics(self, query: str | None = None) -> list[TopicSummary]:
        q = (query or "").strip().lower()
        results: list[TopicSummary] = []
        for entry in self.entries:
            if q:
                haystack = " ".join(
                    [
                        entry["topic"],
                        entry["question"],
                        entry["level"],
                        *entry.get("variations", []),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            results.append(
                TopicSummary(
                    id=entry["id"],
                    topic=entry["topic"],
                    level=entry["level"],
                    question=entry["question"],
                    python_version=entry.get("python_version", "3.11+"),
                )
            )
        return results

    def get_topic(self, topic_id: str) -> TopicDetail | None:
        entry = self.entry_map.get(topic_id)
        if not entry:
            return None
        related = [
            rel
            for rid in entry.get("related", [])
            if (rel := self._to_related(rid)) is not None
        ]
        return TopicDetail(
            id=entry["id"],
            topic=entry["topic"],
            level=entry["level"],
            python_version=entry.get("python_version", "3.11+"),
            question=entry["question"],
            variations=entry.get("variations", []),
            answer=entry["answer"],
            code=entry["code"],
            raises_error=bool(entry.get("raises_error", False)),
            expected_error=entry.get("expected_error"),
            related=related,
            source_url=entry["source_url"],
        )

    def _handle_quick_followup(
        self,
        action: str,
        prev_entry: dict,
        t0: float,
    ) -> ChatResponse:
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        if action == "example":
            msg = f"Here is the verified code example for {prev_entry['topic']} ({prev_entry['question']}):"
        elif action == "explain":
            msg = (
                f"{prev_entry['answer']} "
                f"(Level: {prev_entry['level']}, Python {prev_entry.get('python_version', '3.11+')}). "
                "Explore the related topics below for connected concepts."
            )
        elif action == "edge_cases":
            related_names = [
                self.entry_map[rid]["question"]
                for rid in prev_entry.get("related", [])
                if rid in self.entry_map
            ]
            hint = (
                f" Related edge cases/topics to check next: {'; '.join(related_names[:2])}."
                if related_names
                else ""
            )
            err_note = (
                f" Note: this snippet intentionally demonstrates `{prev_entry.get('expected_error')}`."
                if prev_entry.get("raises_error")
                else ""
            )
            msg = f"Key considerations for {prev_entry['topic']}: {prev_entry['answer']}{err_note}{hint}"
        else:  # quiz / refactor
            msg = (
                f"Quick self-check on {prev_entry['topic']}: try rewriting `{prev_entry['question']}` "
                "with your own values, or check what happens when given an empty or boundary input."
            )
        return self._build_kb_response(
            prev_entry,
            message=msg,
            mode="kb_exact",
            source="verified_kb",
            source_badge="Verified KB",
            is_follow_up=True,
            latency_ms=elapsed,
        )

    def _synthesize_with_llm(
        self,
        question: str,
        candidate_ids: list[str],
        code_snippet: str | None,
        history_summary: str,
        approach_used: str,
        t0: float,
    ) -> ChatResponse | None:
        if not self.llm_client:
            return None
        kb_context = [self.entry_map[eid] for eid in candidate_ids if eid in self.entry_map]
        sys_prompt, user_prompt = build_grounded_prompt(
            question=question,
            kb_context=kb_context,
            code_snippet=code_snippet,
            history_summary=history_summary,
        )
        try:
            generated = self.llm_client.generate(user_prompt, system_prompt=sys_prompt)
        except LLMUnavailableError:
            return None

        related = [
            rel
            for eid in candidate_ids[:3]
            if (rel := self._to_related(eid)) is not None
        ]
        return ChatResponse(
            status="answer",
            mode="synthesized",
            source="synthesized",
            source_badge="Generated from context (not directly in verified KB)",
            message=generated,
            answer=generated,
            related=related,
            approach_used=approach_used,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _prepare_response(
        self,
        raw_question: str,
        code_snippet: str | None = None,
        last_topic_id: str | None = None,
        history: list[HistoryTurn] | None = None,
        approach: ApproachName | None = None,
        log_unanswered: bool = False,
        allow_llm: bool | None = None,
        force_synthesize: bool = False,
    ) -> tuple[ChatResponse, dict]:
        """Core decision pipeline returning (ChatResponse, stream_context_metadata)."""
        t0 = time.perf_counter()
        question = raw_question.strip()
        snippet = (code_snippet or "").strip() or None
        llm_allowed = self.llm_enabled_default if allow_llm is None else allow_llm

        if not question and not snippet:
            return (
                ChatResponse(
                    status="invalid",
                    mode="invalid",
                    source="system",
                    message="Please enter a Python question or paste a code snippet/traceback.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        if len(question) > self.MAX_QUERY_LENGTH:
            return (
                ChatResponse(
                    status="invalid",
                    mode="invalid",
                    source="system",
                    message=f"Please keep your question under {self.MAX_QUERY_LENGTH} characters.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        if snippet and len(snippet) > self.MAX_CODE_LENGTH:
            return (
                ChatResponse(
                    status="invalid",
                    mode="invalid",
                    source="system",
                    message=f"Please keep pasted code/tracebacks under {self.MAX_CODE_LENGTH} characters.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "analyzing_traceback"},
            )

        effective_input = question or "Explain and fix this Python code or traceback."

        if not snippet and _GREETING_PATTERN.match(effective_input):
            return (
                ChatResponse(
                    status="greeting",
                    mode="greeting",
                    source="system",
                    message="Hi! I'm learnWithBot. Ask me any Python question, paste a traceback, or explore a topic in the sidebar.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        if not snippet and _THANKS_PATTERN.match(effective_input):
            return (
                ChatResponse(
                    status="greeting",
                    mode="greeting",
                    source="system",
                    message="You're welcome! Let me know if you want to explore another Python concept or debug a snippet.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        # Off-topic / non-Python language guard BEFORE traceback or KB matching
        if not snippet and self._looks_off_topic(effective_input):
            if log_unanswered:
                self._log_unanswered(effective_input, "off_topic", None)
            return (
                ChatResponse(
                    status="off_topic",
                    mode="off_topic",
                    source="system",
                    message="I only answer Python programming questions. Try asking about Python syntax, data structures, functions, classes, or tracebacks!",
                    approach_used=approach or self.engine.default_approach,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        # Multi-turn context resolution
        ctx = self.contextualizer.resolve(
            question=effective_input,
            entry_map=self.entry_map,
            history=history,
            last_topic_id=last_topic_id,
        )
        if not snippet and ctx.quick_action and ctx.resolved_topic_id:
            prev_entry = self.entry_map[ctx.resolved_topic_id]
            return (
                self._handle_quick_followup(ctx.quick_action, prev_entry, t0),
                {"stage": "searching_kb"},
            )

        # Traceback / code diagnosis mode
        tb = analyze_traceback_input(effective_input, code_snippet=snippet)
        if tb.detected:
            if tb.matched_entry_id and tb.matched_entry_id in self.entry_map:
                entry = self.entry_map[tb.matched_entry_id]
                line_info = f" (line {tb.line_number})" if tb.line_number else ""
                detail_info = f": `{tb.exception_detail}`" if tb.exception_detail else ""
                diag_msg = (
                    f"Detected `{tb.exception_name}`{line_info}{detail_info}.\n\n"
                    f"{entry['answer']}"
                )
                return (
                    self._build_kb_response(
                        entry,
                        message=diag_msg,
                        mode="debug_traceback",
                        source="error_diagnosis",
                        source_badge="Error Match",
                        approach_used=approach or self.engine.default_approach,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    ),
                    {"stage": "analyzing_traceback"},
                )

            tb_match = self.engine.match(tb.extracted_query or effective_input, approach=approach, top_k=5)
            top_tb = tb_match.candidates[0] if tb_match.candidates else None
            cfg_tb = self.thresholds[tb_match.approach_used]
            if top_tb and top_tb.score >= cfg_tb.clarify_score:
                entry = self.entry_map[top_tb.entry_id]
                diag_msg = f"Code/error analysis matched **{entry['topic']}**: {entry['answer']}"
                return (
                    self._build_kb_response(
                        entry,
                        message=diag_msg,
                        mode="debug_traceback",
                        source="error_diagnosis",
                        source_badge="Error Match",
                        approach_used=tb_match.approach_used,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    ),
                    {"stage": "analyzing_traceback"},
                )

            if llm_allowed and self.llm_client:
                cand_ids = [c.entry_id for c in tb_match.candidates[:3]]
                return (
                    ChatResponse(status="not_found", mode="synthesized", source="synthesized", message=""),
                    {
                        "stage": "synthesizing",
                        "defer_llm": True,
                        "prompt_question": effective_input,
                        "candidate_ids": cand_ids,
                        "code_snippet": snippet,
                        "history_summary": ctx.history_summary,
                        "approach_used": tb_match.approach_used,
                        "t0": t0,
                    },
                )

        retrieval_query = ctx.effective_query
        match_result = self.engine.match(retrieval_query, approach=approach, top_k=5)
        cfg = self.thresholds[match_result.approach_used]
        top = match_result.candidates[0] if match_result.candidates else None
        cand_ids = [c.entry_id for c in match_result.candidates[:3]]

        # Explicit "Ask AI to synthesize anyway"
        if force_synthesize and llm_allowed and self.llm_client:
            return (
                ChatResponse(status="not_found", mode="synthesized", source="synthesized", message=""),
                {
                    "stage": "synthesizing",
                    "defer_llm": True,
                    "prompt_question": effective_input,
                    "candidate_ids": cand_ids,
                    "code_snippet": snippet,
                    "history_summary": ctx.history_summary,
                    "approach_used": match_result.approach_used,
                    "t0": t0,
                    "fallback_candidates": match_result.candidates[:3],
                    "min_suggestion_score": cfg.min_suggestion_score,
                    "raw_question": effective_input,
                    "log_unanswered": log_unanswered,
                },
            )

        # Confidence gating with semantic + sparse floor guardrails for hybrid mode
        semantic_too_low = (
            match_result.approach_used == "hybrid"
            and top is not None
            and top.semantic_score is not None
            and top.semantic_score < cfg.min_semantic_for_answer
            and top.tfidf_score < 0.50
        )
        sparse_too_low = (
            match_result.approach_used == "hybrid"
            and top is not None
            and top.tfidf_score < 0.14
            and (top.semantic_score or 0.0) < 0.70
        )
        sparse_dense_conflict = (
            match_result.approach_used == "hybrid"
            and len(match_result.candidates) > 1
            and top is not None
            and top.semantic_score is not None
            and match_result.candidates[1].semantic_score is not None
            and match_result.candidates[1].semantic_score > top.semantic_score + 0.01
            and match_result.margin < 0.12
        )

        if top is None or top.score < cfg.clarify_score:
            if llm_allowed and self.llm_client:
                return (
                    ChatResponse(status="not_found", mode="synthesized", source="synthesized", message=""),
                    {
                        "stage": "synthesizing",
                        "defer_llm": True,
                        "prompt_question": effective_input,
                        "candidate_ids": cand_ids,
                        "code_snippet": snippet,
                        "history_summary": ctx.history_summary,
                        "approach_used": match_result.approach_used,
                        "t0": t0,
                        "fallback_candidates": match_result.candidates[:3],
                        "min_suggestion_score": cfg.min_suggestion_score,
                        "raw_question": effective_input,
                        "log_unanswered": log_unanswered,
                    },
                )

            close_suggestions = [
                rel
                for c in match_result.candidates[:3]
                if c.score >= cfg.min_suggestion_score and (rel := self._to_related(c.entry_id)) is not None
            ]
            msg = (
                "That topic isn't in the 159-entry Python core knowledge base."
                if not close_suggestions
                else "That topic isn't directly covered in the 159-entry Python core knowledge base, but these close topics might help:"
            )
            if log_unanswered:
                self._log_unanswered(effective_input, "not_found", top.entry_id if top else None)
            return (
                ChatResponse(
                    status="not_found",
                    mode="not_found",
                    source="system",
                    message=msg,
                    suggestions=close_suggestions,
                    approach_used=match_result.approach_used,
                    rewritten_query=retrieval_query if ctx.was_rewritten else None,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        other_lang_mixed = bool(_OTHER_LANGUAGE_RE.search(effective_input)) and top.score < 0.65

        is_ambiguous = (
            top.score < cfg.answer_score
            or semantic_too_low
            or sparse_too_low
            or sparse_dense_conflict
            or other_lang_mixed
            or (
                len(match_result.candidates) > 1
                and match_result.margin < cfg.min_margin
                and match_result.candidates[1].score >= cfg.clarify_score
            )
        )

        if is_ambiguous:
            suggestions = [
                rel
                for c in match_result.candidates[:3]
                if c.score >= cfg.clarify_score * 0.75
                and (rel := self._to_related(c.entry_id)) is not None
            ]
            if log_unanswered:
                self._log_unanswered(effective_input, "clarify", top.entry_id)
            return (
                ChatResponse(
                    status="clarify",
                    mode="clarify",
                    source="system",
                    message="Your question matches a few different Python topics. Which one did you mean?",
                    suggestions=suggestions,
                    approach_used=match_result.approach_used,
                    rewritten_query=retrieval_query if ctx.was_rewritten else None,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ),
                {"stage": "searching_kb"},
            )

        best_entry = self.entry_map[top.entry_id]
        return (
            self._build_kb_response(
                best_entry,
                mode="kb_exact",
                source="verified_kb",
                source_badge="Verified KB",
                approach_used=match_result.approach_used,
                is_follow_up=ctx.was_rewritten,
                rewritten_query=retrieval_query if ctx.was_rewritten else None,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            ),
            {"stage": "searching_kb"},
        )

    def answer(
        self,
        raw_question: str,
        code_snippet: str | None = None,
        last_topic_id: str | None = None,
        history: list[HistoryTurn] | None = None,
        approach: ApproachName | None = None,
        log_unanswered: bool = False,
        allow_llm: bool | None = None,
        force_synthesize: bool = False,
    ) -> ChatResponse:
        resp, meta = self._prepare_response(
            raw_question=raw_question,
            code_snippet=code_snippet,
            last_topic_id=last_topic_id,
            history=history,
            approach=approach,
            log_unanswered=log_unanswered,
            allow_llm=allow_llm,
            force_synthesize=force_synthesize,
        )
        if meta.get("defer_llm"):
            llm_resp = self._synthesize_with_llm(
                question=meta["prompt_question"],
                candidate_ids=meta["candidate_ids"],
                code_snippet=meta["code_snippet"],
                history_summary=meta["history_summary"],
                approach_used=meta["approach_used"],
                t0=meta["t0"],
            )
            if llm_resp is not None:
                return llm_resp

            # Graceful fallback when local LLM is offline
            fallback_cands = meta.get("fallback_candidates", [])
            min_sugg = float(meta.get("min_suggestion_score", 0.28))
            close_suggestions = [
                rel
                for c in fallback_cands
                if c.score >= min_sugg and (rel := self._to_related(c.entry_id)) is not None
            ]
            if meta.get("log_unanswered") and meta.get("raw_question"):
                self._log_unanswered(
                    meta["raw_question"],
                    "not_found",
                    fallback_cands[0].entry_id if fallback_cands else None,
                )
            return ChatResponse(
                status="not_found",
                mode="not_found",
                source="system",
                message=(
                    "That topic is not in the 159-entry Python core KB and the local LLM provider is currently unavailable."
                    + (" Closest verified topics:" if close_suggestions else "")
                ),
                suggestions=close_suggestions,
                approach_used=meta["approach_used"],
                llm_unavailable=True,
                latency_ms=round((time.perf_counter() - meta["t0"]) * 1000, 2),
            )
        return resp

    def stream_answer(
        self,
        raw_question: str,
        code_snippet: str | None = None,
        last_topic_id: str | None = None,
        history: list[HistoryTurn] | None = None,
        approach: ApproachName | None = None,
        log_unanswered: bool = False,
        allow_llm: bool | None = None,
        force_synthesize: bool = False,
    ) -> Iterator[str]:
        """Yield SSE events (`status`, `meta`, `delta`, `done`)."""
        resp, meta = self._prepare_response(
            raw_question=raw_question,
            code_snippet=code_snippet,
            last_topic_id=last_topic_id,
            history=history,
            approach=approach,
            log_unanswered=log_unanswered,
            allow_llm=allow_llm,
            force_synthesize=force_synthesize,
        )
        yield _sse_event("status", {"stage": meta.get("stage", "searching_kb")})

        if meta.get("defer_llm") and self.llm_client:
            cand_ids = meta["candidate_ids"]
            related = [
                rel.model_dump()
                for eid in cand_ids[:3]
                if (rel := self._to_related(eid)) is not None
            ]
            yield _sse_event(
                "meta",
                {
                    "status": "answer",
                    "mode": "synthesized",
                    "source": "synthesized",
                    "source_badge": "Generated from context (not directly in verified KB)",
                    "related": related,
                    "approach_used": meta["approach_used"],
                },
            )
            kb_context = [self.entry_map[eid] for eid in cand_ids if eid in self.entry_map]
            sys_prompt, user_prompt = build_grounded_prompt(
                question=meta["prompt_question"],
                kb_context=kb_context,
                code_snippet=meta["code_snippet"],
                history_summary=meta["history_summary"],
            )
            chunks: list[str] = []
            try:
                for token in self.llm_client.stream_generate(user_prompt, system_prompt=sys_prompt):
                    chunks.append(token)
                    yield _sse_event("delta", {"text": token})
                full_text = "".join(chunks).strip()
                if not full_text:
                    raise LLMUnavailableError("Empty stream")
                final_resp = ChatResponse(
                    status="answer",
                    mode="synthesized",
                    source="synthesized",
                    source_badge="Generated from context (not directly in verified KB)",
                    message=full_text,
                    answer=full_text,
                    related=[RelatedTopic(**r) for r in related],
                    approach_used=meta["approach_used"],
                    latency_ms=round((time.perf_counter() - meta["t0"]) * 1000, 2),
                )
                yield _sse_event("done", final_resp.model_dump())
                return
            except LLMUnavailableError:
                fallback_cands = meta.get("fallback_candidates", [])
                min_sugg = float(meta.get("min_suggestion_score", 0.28))
                close_suggestions = [
                    rel
                    for c in fallback_cands
                    if c.score >= min_sugg and (rel := self._to_related(c.entry_id)) is not None
                ]
                fallback_msg = (
                    "That topic is not in the 159-entry Python core KB and the local LLM provider is currently unavailable."
                    + (" Closest verified topics:" if close_suggestions else "")
                )
                fallback_resp = ChatResponse(
                    status="not_found",
                    mode="not_found",
                    source="system",
                    message=fallback_msg,
                    suggestions=close_suggestions,
                    approach_used=meta["approach_used"],
                    llm_unavailable=True,
                    latency_ms=round((time.perf_counter() - meta["t0"]) * 1000, 2),
                )
                yield _sse_event("meta", fallback_resp.model_dump())
                yield _sse_event("delta", {"text": fallback_msg})
                yield _sse_event("done", fallback_resp.model_dump())
                return

        yield _sse_event("meta", resp.model_dump())
        # Stream KB / diagnostic text in natural word-level chunks
        words = resp.message.split(" ")
        for i in range(0, len(words), 4):
            chunk = " ".join(words[i : i + 4])
            if i + 4 < len(words):
                chunk += " "
            yield _sse_event("delta", {"text": chunk})
        yield _sse_event("done", resp.model_dump())
