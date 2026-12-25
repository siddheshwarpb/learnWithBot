import json
import subprocess
import sys
from pathlib import Path

import pytest

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
REQUIRED_FIELDS = {
    "id",
    "topic",
    "level",
    "python_version",
    "question",
    "variations",
    "answer",
    "code",
    "related",
    "source_url",
}


def load_kb() -> list[dict]:
    with KB_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_kb_schema_and_links():
    entries = load_kb()
    assert len(entries) >= 150

    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)), "Duplicate entry IDs found"
    id_set = set(ids)

    for entry in entries:
        missing = REQUIRED_FIELDS - set(entry.keys())
        assert not missing, f"{entry.get('id')} missing fields: {missing}"
        assert 3 <= len(entry["variations"]) <= 5, f"{entry['id']} must have 3-5 variations"
        assert entry["level"] in {"beginner", "intermediate", "advanced"}
        assert entry["source_url"].startswith("https://docs.python.org/3/")
        assert entry["answer"].strip()
        assert entry["code"].strip()
        for rel_id in entry["related"]:
            assert rel_id in id_set, f"{entry['id']} has broken related link: {rel_id}"
            assert rel_id != entry["id"], f"{entry['id']} links to itself"


@pytest.mark.parametrize("entry", load_kb(), ids=lambda e: e["id"])
def test_kb_code_example_runs(entry: dict):
    code = entry["code"]
    raises_error = bool(entry.get("raises_error", False))
    expected_error = entry.get("expected_error")

    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if raises_error:
        assert proc.returncode != 0, f"{entry['id']} expected error {expected_error} but succeeded"
        if expected_error:
            assert expected_error in proc.stderr, (
                f"{entry['id']} expected {expected_error} in stderr, got: {proc.stderr}"
            )
    else:
        assert proc.returncode == 0, f"{entry['id']} code failed:\n{proc.stderr}"
