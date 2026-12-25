import re
from dataclasses import dataclass

# Maps common Python exception names to curated KB entry IDs
EXCEPTION_TO_ENTRY_ID: dict[str, str] = {
    "keyerror": "errors_001",
    "indexerror": "errors_002",
    "typeerror": "errors_003",
    "valueerror": "errors_004",
    "nameerror": "errors_005",
    "attributeerror": "errors_006",
    "indentationerror": "errors_007",
    "syntaxerror": "errors_008",
    "zerodivisionerror": "errors_009",
    "filenotfounderror": "errors_010",
    "modulenotfounderror": "errors_011",
    "importerror": "errors_011",
    "unboundlocalerror": "errors_012",
    "recursionerror": "errors_013",
    "stopiteration": "errors_016",
}

_EXCEPTION_PATTERN = re.compile(
    r"\b(KeyError|IndexError|TypeError|ValueError|NameError|AttributeError|"
    r"IndentationError|SyntaxError|ZeroDivisionError|FileNotFoundError|"
    r"ModuleNotFoundError|ImportError|UnboundLocalError|RecursionError|"
    r"StopIteration|RuntimeError)\b(?:\s*:\s*(.+))?",
    re.IGNORECASE,
)
_TRACEBACK_HINT_RE = re.compile(
    r"Traceback\s*\(most recent call last\)|File\s+\".+?\",\s+line\s+\d+|```",
    re.IGNORECASE,
)
_LINE_RE = re.compile(r"File\s+\"([^\"]+)\",\s+line\s+(\d+)")


@dataclass
class TracebackDiagnosis:
    detected: bool
    exception_name: str | None = None
    exception_detail: str | None = None
    line_number: int | None = None
    matched_entry_id: str | None = None
    extracted_query: str = ""


def analyze_traceback_input(question: str, code_snippet: str | None = None) -> TracebackDiagnosis:
    """Detect Python tracebacks, exception names, or code snippets and extract diagnostic cues."""
    combined = "\n".join(part for part in (question.strip(), (code_snippet or "").strip()) if part)
    if not combined:
        return TracebackDiagnosis(detected=False)

    exc_match = _EXCEPTION_PATTERN.search(combined)
    has_tb_or_fence = bool(_TRACEBACK_HINT_RE.search(combined)) or bool(code_snippet and code_snippet.strip())

    # Only treat as traceback/code debug if we see traceback markers, fenced/attached code,
    # or an exception message with traceback/error context (not a plain conceptual question like "what causes KeyError?")
    is_pure_conceptual_question = (
        not has_tb_or_fence
        and bool(re.match(r"^(what|how|why|when)\b", question.strip(), re.IGNORECASE))
        and "\n" not in question.strip()
        and ":" not in question.strip()
    )
    if is_pure_conceptual_question:
        return TracebackDiagnosis(detected=False)

    if not exc_match and not has_tb_or_fence:
        return TracebackDiagnosis(detected=False)

    exc_name = exc_match.group(1) if exc_match else None
    exc_detail = exc_match.group(2).strip() if (exc_match and exc_match.group(2)) else None
    line_match = _LINE_RE.search(combined)
    line_num = int(line_match.group(2)) if line_match else None

    matched_entry_id = EXCEPTION_TO_ENTRY_ID.get(exc_name.lower()) if exc_name else None

    # Build a clean retrieval query from question + exception + code snippet lines
    query_parts = [question.strip()]
    if exc_name:
        query_parts.append(exc_name)
    if exc_detail:
        query_parts.append(exc_detail)
    if code_snippet and not exc_name:
        query_parts.append(code_snippet.strip()[:300])

    return TracebackDiagnosis(
        detected=True,
        exception_name=exc_name,
        exception_detail=exc_detail,
        line_number=line_num,
        matched_entry_id=matched_entry_id,
        extracted_query=" ".join(p for p in query_parts if p),
    )
