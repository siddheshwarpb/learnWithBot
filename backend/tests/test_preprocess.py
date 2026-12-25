from app.services.preprocess import TextPreprocessor


def _pp() -> TextPreprocessor:
    return TextPreprocessor(
        extra_vocab=[
            "dictionary",
            "dictionaries",
            "function",
            "functions",
            "variable",
            "variables",
            "tuple",
            "tuples",
            "list",
            "lists",
            "python",
            "exception",
        ]
    )


def test_preserves_python_syntax_tokens():
    pp = _pp()
    out = pp.preprocess("Difference between = and ==, *args, **kwargs, __init__, [], {}?")
    assert "=" in out.split()
    assert "==" in out.split()
    assert "*args" in out.split()
    assert "**kwargs" in out.split()
    assert "__init__" in out.split()
    assert "[]" in out.split()
    assert "{}" in out.split()


def test_keeps_meaningful_python_keywords():
    pp = _pp()
    out = pp.preprocess("is not in for while and or")
    tokens = out.split()
    for kw in ("is", "not", "in", "for", "while", "and", "or"):
        assert kw in tokens


def test_expands_abbreviations_and_corrects_typos():
    pp = _pp()
    assert pp.preprocess("wat is dictonary") == "what is dictionary"
    assert pp.preprocess("how to write a func in py") == "how to write a function in python"
    assert pp.preprocess("how does dict work") == "how does dictionary work"
    # Method calls like dict.get() should not corrupt 'dict' before '.'
    assert "dictionary" not in pp.preprocess("use dict.get() safely")
    # Real English or distinct Python terms must not be over-corrected
    assert "metaclasses" in pp.preprocess("how do python metaclasses work")
    assert "printing" in pp.preprocess("printing items with dashes")
