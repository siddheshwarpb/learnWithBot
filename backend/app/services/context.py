import re
from dataclasses import dataclass

from app.schemas import HistoryTurn

_FOLLOWUP_EXAMPLE_RE = re.compile(
    r"^(show( me)?( an)? example|give( me)?( an)? example|example please|another example|code example|show code)[\s!.,?]*$",
    re.IGNORECASE,
)
_FOLLOWUP_EXPLAIN_RE = re.compile(
    r"^(explain more|tell me more|more details|elaborate|why|how does that work|go deeper)[\s!.,?]*$",
    re.IGNORECASE,
)
_FOLLOWUP_EDGE_CASES_RE = re.compile(
    r"^(edge cases|show edge cases|common pitfalls|gotchas|when does (it|that) fail)[\s!.,?]*$",
    re.IGNORECASE,
)
_FOLLOWUP_QUIZ_RE = re.compile(
    r"^(refactor|quiz me|refactor / quiz me|test me|practice question)[\s!.,?]*$",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"\b(it|that|this|those|them|same|shorter version|comprehension|instead|what about|now do|how about)\b",
    re.IGNORECASE,
)


@dataclass
class ContextualizedQuery:
    resolved_topic_id: str | None
    quick_action: str | None  # "example" | "explain" | "edge_cases" | "quiz" | None
    effective_query: str
    was_rewritten: bool
    history_summary: str


class QueryContextualizer:
    """Resolves prior topic state and rewrites anaphoric follow-ups using bounded history."""

    MAX_HISTORY_TURNS = 8

    def resolve(
        self,
        question: str,
        entry_map: dict[str, dict],
        history: list[HistoryTurn] | None = None,
        last_topic_id: str | None = None,
    ) -> ContextualizedQuery:
        bounded = (history or [])[-self.MAX_HISTORY_TURNS :]
        resolved_id = last_topic_id if (last_topic_id and last_topic_id in entry_map) else None
        if not resolved_id:
            for turn in reversed(bounded):
                if turn.topic_id and turn.topic_id in entry_map:
                    resolved_id = turn.topic_id
                    break

        history_lines = [
            f"{turn.role}: {turn.content[:180]}"
            for turn in bounded[-4:]
        ]
        history_summary = "\n".join(history_lines)

        clean_q = question.strip()
        if resolved_id:
            if _FOLLOWUP_EXAMPLE_RE.match(clean_q):
                return ContextualizedQuery(resolved_id, "example", clean_q, False, history_summary)
            if _FOLLOWUP_EXPLAIN_RE.match(clean_q):
                return ContextualizedQuery(resolved_id, "explain", clean_q, False, history_summary)
            if _FOLLOWUP_EDGE_CASES_RE.match(clean_q):
                return ContextualizedQuery(resolved_id, "edge_cases", clean_q, False, history_summary)
            if _FOLLOWUP_QUIZ_RE.match(clean_q):
                return ContextualizedQuery(resolved_id, "quiz", clean_q, False, history_summary)

            # Rewrite short/anaphoric follow-ups into self-contained retrieval queries
            if len(clean_q.split()) <= 12 and _ANAPHORA_RE.search(clean_q):
                prev = entry_map[resolved_id]
                rewritten = f"{prev['topic']} ({prev['question']}): {clean_q}"
                return ContextualizedQuery(
                    resolved_topic_id=resolved_id,
                    quick_action=None,
                    effective_query=rewritten,
                    was_rewritten=True,
                    history_summary=history_summary,
                )

        return ContextualizedQuery(
            resolved_topic_id=resolved_id,
            quick_action=None,
            effective_query=clean_q,
            was_rewritten=False,
            history_summary=history_summary,
        )
