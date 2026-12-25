import re
from functools import lru_cache
from typing import Iterable

# Protected Python syntax tokens (order matters: longer tokens first)
_SYNTAX_PATTERN = re.compile(
    r"\*\*kwargs|\*args|__[a-zA-Z0-9_]+__|"
    r"==|!=|<=|>=|\+=|-=|\*=|/=|//=|\*\*|//|->|:=|\[\]|\{\}|\(\)|="
)

# Tokenize into protected syntax placeholders, word-like tokens, or punctuation
_TOKEN_PATTERN = re.compile(r"__SYNTAX_\d+__|[a-zA-Z0-9_]+|[^\s]")

ABBREVIATIONS: dict[str, str] = {
    "dict": "dictionary",
    "dicts": "dictionaries",
    "func": "function",
    "funcs": "functions",
    "fn": "function",
    "var": "variable",
    "vars": "variables",
    "param": "parameter",
    "params": "parameters",
    "oop": "object oriented programming",
    "venv": "virtual environment",
    "err": "error",
    "wat": "what",
    "wht": "what",
    "hw": "how",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "ty": "thank you",
    "u": "you",
    "ur": "your",
    "diff": "difference",
    "eg": "example",
    "py": "python",
}

COMMON_ENGLISH_VOCAB: set[str] = {
    "about", "above", "access", "actual", "actually", "after", "again", "against",
    "also", "always", "another", "answer", "anything", "apply", "arguments", "around",
    "assign", "assignment", "avoid", "basic", "basics", "because", "before", "being",
    "between", "both", "build", "built", "call", "called", "calling", "cannot",
    "catch", "cause", "causes", "change", "changeable", "check", "choose", "class",
    "classes", "clear", "close", "code", "collection", "collections", "common",
    "compare", "condition", "conditional", "convert", "copy", "correct", "could",
    "count", "create", "creating", "current", "data", "declare", "default", "define",
    "delete", "detail", "details", "dictionary", "dictionaries", "different",
    "difference", "does", "doesn", "doing", "done", "each", "either", "element",
    "elements", "empty", "enter", "equal", "error", "errors", "even", "every",
    "example", "examples", "exception", "exceptions", "execute", "exist", "exists",
    "explain", "expression", "extract", "false", "fast", "file", "files", "filter",
    "find", "first", "fixed", "float", "format", "from", "function", "functions",
    "generate", "generator", "generators", "getting", "give", "given", "good",
    "handle", "handling", "happens", "have", "hello", "help", "here", "immutable",
    "import", "include", "index", "input", "inside", "instead", "integer", "into",
    "item", "items", "iterate", "iteration", "iterator", "iterators", "just",
    "keep", "keyword", "keywords", "know", "known", "lambda", "language", "last",
    "learn", "length", "like", "line", "lines", "list", "lists", "local", "loop",
    "loops", "make", "making", "many", "match", "mean", "meaning", "means", "method",
    "methods", "missing", "mode", "module", "modules", "more", "most", "much",
    "multiple", "mutable", "name", "names", "need", "never", "next", "none",
    "normal", "number", "numbers", "object", "objects", "only", "open", "operator",
    "operators", "order", "ordered", "other", "output", "package", "packages",
    "pair", "pairs", "parameter", "parameters", "part", "pass", "passing", "path",
    "pattern", "people", "place", "please", "point", "position", "positional",
    "prevent", "print", "problem", "program", "programming", "python", "pythonic",
    "question", "questions", "raise", "raises", "range", "read", "reading", "real",
    "reference", "remove", "repeat", "replace", "return", "returns", "reverse",
    "right", "running", "safe", "safely", "same", "save", "scope", "search",
    "second", "sequence", "series", "sets", "several", "short", "should", "show",
    "simple", "single", "slice", "slicing", "some", "something", "sort", "sorted",
    "sorting", "specific", "start", "statement", "statements", "step", "stop",
    "store", "storing", "string", "strings", "style", "such", "support", "syntax",
    "table", "take", "takes", "tell", "text", "than", "thank", "thanks", "that",
    "their", "them", "then", "there", "these", "they", "thing", "things", "this",
    "those", "through", "time", "topic", "topics", "true", "tuple", "tuples",
    "type", "typed", "types", "understand", "unique", "unordered", "until", "update",
    "used", "user", "uses", "using", "value", "values", "variable", "variables",
    "various", "version", "very", "virtual", "want", "ways", "what", "when",
    "where", "which", "while", "whole", "whose", "will", "with", "within",
    "without", "word", "words", "work", "working", "works", "would", "write",
    "writing", "written", "wrong", "your",
}

# Meaningful Python keywords that must NEVER be removed as stop words
PROTECTED_PYTHON_WORDS: set[str] = {
    "is", "in", "not", "for", "while", "and", "or", "if", "elif", "else",
    "as", "from", "import", "with", "try", "except", "finally", "raise",
    "def", "class", "return", "yield", "lambda", "pass", "break", "continue",
    "del", "global", "nonlocal", "assert", "async", "await", "true", "false",
    "none", "set", "int", "str", "float", "bool", "list", "tuple", "dict",
}


def _damerau_levenshtein(a: str, b: str) -> int:
    """Compute optimal string alignment (Damerau-Levenshtein) distance."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            val = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, dp[i - 2][j - 2] + cost)
            dp[i][j] = val
    return dp[la][lb]


class TextPreprocessor:
    """Preprocess both knowledge-base documents and user queries identically."""

    def __init__(self, extra_vocab: Iterable[str] = ()) -> None:
        self.vocab: set[str] = set(COMMON_ENGLISH_VOCAB) | PROTECTED_PYTHON_WORDS
        for word in extra_vocab:
            cleaned = word.lower().strip()
            if len(cleaned) >= 2 and cleaned.isalpha():
                self.vocab.add(cleaned)
        self._sorted_vocab = sorted(self.vocab)

    @classmethod
    def from_kb_entries(cls, entries: list[dict]) -> "TextPreprocessor":
        """Build vocabulary directly from knowledge base text fields."""
        words: set[str] = set()
        for entry in entries:
            chunks = [
                entry.get("topic", ""),
                entry.get("question", ""),
                entry.get("answer", ""),
                *entry.get("variations", []),
            ]
            for chunk in chunks:
                for token in re.findall(r"[a-zA-Z]+", chunk.lower()):
                    if len(token) >= 3:
                        words.add(token)
        return cls(extra_vocab=words)

    @lru_cache(maxsize=4096)
    def _correct_typo(self, token: str) -> str:
        """Correct light typos against KB + common English vocabulary without over-correcting real words."""
        if (
            len(token) < 4
            or not token.isalpha()
            or token in self.vocab
            or token in ABBREVIATIONS
        ):
            return token

        # Use strict distance-1 (including adjacent transpositions via Damerau-Levenshtein)
        # so valid English/technical words like 'printing', 'inception', or 'metaclasses'
        # are never warped into unrelated KB words.
        max_dist = 1
        best_word = token
        best_dist = max_dist + 1

        t_len = len(token)
        for candidate in self._sorted_vocab:
            if abs(len(candidate) - t_len) > max_dist:
                continue
            # Require shared first character for 4-char tokens to avoid warping short words
            if t_len == 4 and token[0] != candidate[0]:
                continue
            dist = _damerau_levenshtein(token, candidate)
            if dist < best_dist:
                best_dist = dist
                best_word = candidate
                if dist == 1 and token[0] == candidate[0]:
                    break
        return best_word if best_dist <= max_dist else token

    def preprocess(self, text: str) -> str:
        """Normalize, protect Python syntax, expand abbreviations, and fix light typos."""
        if not text:
            return ""

        protected: list[str] = []

        def _stash(match: re.Match[str]) -> str:
            idx = len(protected)
            protected.append(match.group(0).lower())
            return f" __SYNTAX_{idx}__ "

        # 1. Protect Python syntax tokens before punctuation cleanup
        stashed_text = _SYNTAX_PATTERN.sub(_stash, text)

        # 2. Collapse whitespace and inspect tokens
        raw_tokens = _TOKEN_PATTERN.findall(stashed_text)
        out_tokens: list[str] = []

        for idx, tok in enumerate(raw_tokens):
            if tok.startswith("__SYNTAX_") and tok.endswith("__"):
                syntax_idx = int(tok[len("__SYNTAX_") : -len("__")])
                out_tokens.append(protected[syntax_idx])
                continue

            # Drop ordinary sentence punctuation while keeping word/underscore tokens
            if len(tok) == 1 and not tok.isalnum() and tok != "_":
                continue

            lowered = tok.lower()

            # Keep snake_case or alphanumeric identifiers intact (after typo/expansion skip)
            if "_" in lowered or any(ch.isdigit() for ch in lowered):
                out_tokens.append(lowered)
                continue

            # Check if immediately followed by '(' or '.' in original stashed text (method/call)
            next_tok = raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else ""
            prev_tok = raw_tokens[idx - 1] if idx > 0 else ""
            is_code_call = next_tok in {".", "()"} or prev_tok == "."

            if not is_code_call and lowered in ABBREVIATIONS:
                out_tokens.extend(ABBREVIATIONS[lowered].split())
                continue

            corrected = lowered if is_code_call else self._correct_typo(lowered)
            if not is_code_call and corrected in ABBREVIATIONS:
                out_tokens.extend(ABBREVIATIONS[corrected].split())
            else:
                out_tokens.append(corrected)

        return " ".join(out_tokens)
