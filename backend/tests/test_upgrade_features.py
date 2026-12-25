import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import load_settings
from app.main import create_app
from app.services.llm_client import OllamaClient
from app.services.matcher import MatchingEngine, load_kb_entries
from app.services.chatbot import ChatbotService
from scripts.triage_misses import cluster_misses, draft_kb_skeletons

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


def test_learnwithbot_env_fallback(monkeypatch):
    monkeypatch.delenv("LEARNWITHBOT_ENABLE_SEMANTIC", raising=False)
    monkeypatch.delenv("LEARNWITHBOT_APPROACH", raising=False)
    monkeypatch.setenv("PYPAL_ENABLE_SEMANTIC", "false")
    monkeypatch.setenv("PYPAL_APPROACH", "tfidf")
    settings = load_settings()
    assert settings.app_name == "learnWithBot"
    assert settings.enable_semantic is False
    assert settings.default_approach == "tfidf"

    # LEARNWITHBOT_* takes precedence over PYPAL_*
    monkeypatch.setenv("LEARNWITHBOT_ENABLE_SEMANTIC", "true")
    monkeypatch.setenv("LEARNWITHBOT_APPROACH", "hybrid")
    settings2 = load_settings()
    assert settings2.enable_semantic is True
    assert settings2.default_approach == "hybrid"


def test_debug_traceback_routing():
    app = create_app(enable_semantic=False, default_approach="tfidf")
    with TestClient(app) as client:
        tb_payload = (
            "Traceback (most recent call last):\n"
            '  File "app.py", line 14, in bump\n'
            "    count += 1\n"
            "UnboundLocalError: cannot access local variable 'count'"
        )
        r = client.post(
            "/api/chat",
            json={"question": "Why did my function crash?", "code_snippet": tb_payload},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "answer"
        assert body["mode"] == "debug_traceback"
        assert body["source"] == "error_diagnosis"
        assert body["entry_id"] == "errors_012"
        assert "UnboundLocalError" in body["message"]

        # Fenced code + KeyError directly inside question
        r2 = client.post(
            "/api/chat",
            json={"question": "```python\nd = {'a': 1}\nprint(d['b'])\n```\nKeyError: 'b'"},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["mode"] == "debug_traceback"
        assert b2["entry_id"] == "errors_001"


def test_multiturn_history_and_contextual_rewriting():
    app = create_app(enable_semantic=False, default_approach="tfidf")
    with TestClient(app) as client:
        history = [
            {"role": "user", "content": "What is a list in Python?"},
            {
                "role": "assistant",
                "content": "A list is an ordered, changeable collection of items.",
                "topic_id": "lists_001",
                "mode": "kb_exact",
            },
        ]
        # Explicit quick action via history without last_topic_id
        r1 = client.post(
            "/api/chat",
            json={"question": "edge cases", "history": history},
        )
        assert r1.status_code == 200
        assert r1.json()["is_follow_up"] is True
        assert r1.json()["entry_id"] == "lists_001"

        # Anaphoric follow-up rewritten into self-contained query
        r2 = client.post(
            "/api/chat",
            json={"question": "how do I sort it?", "history": history},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["rewritten_query"] is not None
        assert "Lists" in b2["rewritten_query"]


def test_synthesized_fallback_with_mocked_ollama_and_offline_degradation():
    entries = load_kb_entries(KB_PATH)
    engine = MatchingEngine(entries=entries, enable_semantic=False, default_approach="tfidf")

    # Mocked online Ollama client (supports both /api/generate non-stream and stream)
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream"):
            ndjson = (
                json.dumps({"response": "Metaclasses ", "done": False}) + "\n"
                + json.dumps({"response": "control class creation.", "done": True}) + "\n"
            )
            return httpx.Response(200, text=ndjson)
        return httpx.Response(200, json={"response": "Metaclasses control class creation in Python."})

    mock_client = OllamaClient(
        base_url="http://mock-ollama.local",
        model="qwen2.5-coder:3b",
        transport=httpx.MockTransport(_mock_handler),
    )
    app = create_app(
        enable_semantic=False,
        default_approach="tfidf",
        llm_client=mock_client,
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/chat",
            json={"question": "how do Python metaclasses work", "allow_llm": True, "force_synthesize": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "answer"
        assert body["mode"] == "synthesized"
        assert body["source"] == "synthesized"
        assert "not directly in verified KB" in (body["source_badge"] or "")
        assert "Metaclasses" in body["message"]

        # Stream endpoint event order for synthesized response
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"question": "how do Python metaclasses work", "allow_llm": True, "force_synthesize": True},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            raw = "".join(stream_resp.iter_text())
            events = [line.split("event: ")[1] for line in raw.splitlines() if line.startswith("event: ")]
            assert events[0] == "status"
            assert "meta" in events
            assert "delta" in events
            assert events[-1] == "done"

    # Offline Ollama degrades cleanly to not_found
    def _offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    offline_client = OllamaClient(
        base_url="http://offline-ollama.local",
        transport=httpx.MockTransport(_offline_handler),
    )
    bot = ChatbotService(
        entries=entries,
        engine=engine,
        llm_client=offline_client,
        llm_enabled_default=True,
    )
    res_offline = bot.answer("how do Python metaclasses customize class creation", force_synthesize=True)
    assert res_offline.status == "not_found"
    assert res_offline.llm_unavailable is True
    assert "unavailable" in res_offline.message.lower()


def test_sse_stream_kb_event_ordering():
    app = create_app(enable_semantic=False, default_approach="tfidf")
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["app_name"] == "learnWithBot"
        assert h["sandbox_enabled"] is False

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"question": "What is a list in Python?"},
        ) as resp:
            assert resp.status_code == 200
            text = "".join(resp.iter_text())
            events = [line.split("event: ")[1] for line in text.splitlines() if line.startswith("event: ")]
            assert events[0] == "status"
            assert events[1] == "meta"
            assert "delta" in events
            assert events[-1] == "done"


def test_sandbox_disabled_by_default_and_triage_cli():
    app = create_app(enable_semantic=False, default_approach="tfidf", enable_sandbox=False)
    with TestClient(app) as client:
        r = client.post("/api/sandbox/run", json={"code": "print(1 + 1)"})
        assert r.status_code == 403

    records = [
        {"question": "how does asyncio.gather work?", "status": "not_found", "closest_entry_id": "functions_001"},
        {"question": "how does asyncio gather work", "status": "not_found", "closest_entry_id": "functions_001"},
        {"question": "what are python metaclasses", "status": "not_found", "closest_entry_id": "oop_001"},
    ]
    clusters = cluster_misses(records)
    assert len(clusters) == 2
    assert len(clusters[0]) == 2
    drafts = draft_kb_skeletons(clusters)
    assert len(drafts) == 2
    assert drafts[0]["occurrences"] == 2
    assert len(drafts[0]["variations"]) == 3


def test_off_topic_cpp_data_types():
    app = create_app(enable_semantic=True, default_approach="hybrid")
    with TestClient(app) as client:
        r = client.post("/api/chat", json={"question": "what are data typed in cpp"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "off_topic"
        assert body["mode"] == "off_topic"
        assert body["entry_id"] is None
        assert body["topic"] is None


def test_not_found_django_no_noisy_suggestions():
    app = create_app(enable_semantic=True, default_approach="hybrid")
    with TestClient(app) as client:
        r = client.post(
            "/api/chat",
            json={"question": "how to learn django ?", "allow_llm": False},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "not_found"
        assert body["mode"] == "not_found"
        assert body["suggestions"] == []
