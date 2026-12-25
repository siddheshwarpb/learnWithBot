from fastapi.testclient import TestClient

from app.main import create_app


def test_health_and_topics():
    app = create_app(enable_semantic=False, default_approach="tfidf")
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["kb_count"] >= 20

        topics = client.get("/api/topics")
        assert topics.status_code == 200
        assert len(topics.json()) >= 20

        filtered = client.get("/api/topics?q=list")
        assert filtered.status_code == 200
        assert any(item["id"] == "lists_001" for item in filtered.json())

        detail = client.get("/api/topics/lists_001")
        assert detail.status_code == 200
        assert detail.json()["topic"] == "Lists"

        missing = client.get("/api/topics/does_not_exist")
        assert missing.status_code == 404


def test_chat_scenarios():
    app = create_app(enable_semantic=False, default_approach="tfidf")
    with TestClient(app) as client:
        # Known
        r1 = client.post("/api/chat", json={"question": "What is a list?"})
        assert r1.status_code == 200
        assert r1.json()["status"] == "answer"
        assert r1.json()["entry_id"] == "lists_001"

        # Paraphrase
        r2 = client.post("/api/chat", json={"question": "how do i store many items in order"})
        assert r2.json()["status"] == "answer"
        assert r2.json()["entry_id"] == "lists_001"

        # Typo
        r3 = client.post("/api/chat", json={"question": "wat is dictonary"})
        assert r3.json()["status"] == "answer"
        assert r3.json()["entry_id"] == "dicts_001"

        # Greeting
        r4 = client.post("/api/chat", json={"question": "hi"})
        assert r4.json()["status"] == "greeting"

        # Off-topic
        r5 = client.post("/api/chat", json={"question": "Who won the cricket match?"})
        assert r5.json()["status"] == "off_topic"

        # Empty
        r6 = client.post("/api/chat", json={"question": "   "})
        assert r6.json()["status"] == "invalid"

        # Too long (pydantic validation or service validation)
        r7 = client.post("/api/chat", json={"question": "a" * 501})
        assert r7.status_code == 422

        # Follow-up
        r8 = client.post(
            "/api/chat",
            json={"question": "show an example", "last_topic_id": "lists_001"},
        )
        assert r8.json()["status"] == "answer"
        assert r8.json()["is_follow_up"] is True
        assert r8.json()["entry_id"] == "lists_001"
