from typing import Literal
from pydantic import BaseModel, Field


class RelatedTopic(BaseModel):
    id: str
    topic: str
    question: str
    level: str


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=1200)
    topic_id: str | None = None
    mode: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(default="", max_length=500)
    code_snippet: str | None = Field(default=None, max_length=4000)
    last_topic_id: str | None = None
    history: list[HistoryTurn] = Field(default_factory=list, max_length=16)
    approach: Literal["tfidf", "semantic", "hybrid"] | None = None
    log_unanswered: bool = False
    allow_llm: bool | None = None
    force_synthesize: bool = False


ChatMode = Literal[
    "kb_exact",
    "debug_traceback",
    "synthesized",
    "clarify",
    "not_found",
    "off_topic",
    "greeting",
    "invalid",
]
ChatSource = Literal["verified_kb", "error_diagnosis", "synthesized", "system"]


class ChatResponse(BaseModel):
    status: Literal["answer", "clarify", "not_found", "greeting", "off_topic", "invalid"]
    mode: ChatMode = "kb_exact"
    source: ChatSource = "verified_kb"
    source_badge: str | None = None
    message: str
    entry_id: str | None = None
    topic: str | None = None
    level: str | None = None
    python_version: str | None = None
    question: str | None = None
    answer: str | None = None
    code: str | None = None
    raises_error: bool = False
    expected_error: str | None = None
    source_url: str | None = None
    related: list[RelatedTopic] = Field(default_factory=list)
    suggestions: list[RelatedTopic] = Field(default_factory=list)
    approach_used: str | None = None
    is_follow_up: bool = False
    rewritten_query: str | None = None
    llm_unavailable: bool = False
    latency_ms: float = 0.0


class TopicSummary(BaseModel):
    id: str
    topic: str
    level: str
    question: str
    python_version: str


class TopicDetail(BaseModel):
    id: str
    topic: str
    level: str
    python_version: str
    question: str
    variations: list[str]
    answer: str
    code: str
    raises_error: bool = False
    expected_error: str | None = None
    related: list[RelatedTopic] = Field(default_factory=list)
    source_url: str


class HealthResponse(BaseModel):
    status: str
    app_name: str = "learnWithBot"
    kb_count: int
    active_approach: str
    semantic_ready: bool
    llm_provider: str = "ollama"
    llm_enabled: bool = False
    llm_available: bool = False
    sandbox_enabled: bool = False
    python_version: str


class SandboxRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=2000)


class SandboxResponse(BaseModel):
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False
