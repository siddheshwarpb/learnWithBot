from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.chatbot import ChatbotService, ThresholdConfig
from app.services.matcher import MatchingEngine, load_kb_entries

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


def test_thresholds_and_followups_and_logging(tmp_path: Path):
    entries = load_kb_entries(KB_PATH)
    engine = MatchingEngine(entries=entries, enable_semantic=False, default_approach="tfidf")
    log_file = tmp_path / "unanswered.jsonl"
    bot = ChatbotService(
        entries=entries,
        engine=engine,
        thresholds={"tfidf": ThresholdConfig(answer_score=0.35, clarify_score=0.23, min_margin=0.04)},
        log_path=log_file,
    )

    # Ambiguous query triggers clarify with 2-3 suggestions
    ambig = bot.answer("how to sort")
    assert ambig.status == "clarify"
    assert 2 <= len(ambig.suggestions) <= 3

    # Unanswered with log_unanswered=False does not create log file
    missed = bot.answer("how do Python metaclasses work", log_unanswered=False)
    assert missed.status in ("not_found", "clarify")
    assert not log_file.exists()

    # Unanswered with log_unanswered=True appends locally
    missed_logged = bot.answer("how do Python metaclasses work", log_unanswered=True)
    assert missed_logged.status in ("not_found", "clarify")
    assert log_file.exists()
    assert "metaclasses" in log_file.read_text(encoding="utf-8")

    # Follow-up without prior topic falls back safely; with last_topic_id works
    ans = bot.answer("What is a list?")
    assert ans.status == "answer"
    f1 = bot.answer("show an example", last_topic_id=ans.entry_id)
    assert f1.status == "answer" and f1.is_follow_up and f1.code
    f2 = bot.answer("explain more", last_topic_id=ans.entry_id)
    assert f2.status == "answer" and f2.is_follow_up and "Python" in f2.message


def test_special_characters_and_xss_safety_with_hybrid():
    app = create_app(enable_semantic=True, default_approach="hybrid")
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["kb_count"] >= 150
        assert h["semantic_ready"] is True
        assert h["active_approach"] == "hybrid"

        # Python syntax symbols
        r_syn = client.post("/api/chat", json={"question": "what do *args and **kwargs mean?"})
        assert r_syn.status_code == 200
        assert r_syn.json()["status"] == "answer"
        assert r_syn.json()["entry_id"] == "functions_002"

        # Script injection input is treated purely as text and never executed
        r_xss = client.post("/api/chat", json={"question": "<script>alert('xss')</script>"})
        assert r_xss.status_code == 200
        assert r_xss.json()["status"] in ("not_found", "off_topic", "clarify")

        # Paraphrase and typo with hybrid
        r_para = client.post("/api/chat", json={"question": "how do i store many items in order"})
        assert r_para.json()["status"] == "answer"
        assert r_para.json()["entry_id"] == "lists_001"

        r_typo = client.post("/api/chat", json={"question": "wat is dictonary"})
        assert r_typo.json()["status"] == "answer"
        assert r_typo.json()["entry_id"] == "dicts_001"
