import sys
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SandboxRequest,
    SandboxResponse,
    TopicDetail,
    TopicSummary,
)
from app.services.sandbox import run_python_sandboxed

router = APIRouter(prefix="/api", tags=["learnWithBot"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    chatbot = request.app.state.chatbot
    engine = request.app.state.engine
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        kb_count=len(chatbot.entries),
        active_approach=engine.default_approach,
        semantic_ready=engine.semantic_ready,
        llm_provider=settings.llm_provider,
        llm_enabled=settings.llm_enabled,
        llm_available=bool(chatbot.llm_client and chatbot.llm_client.is_available()),
        sandbox_enabled=settings.enable_sandbox,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    chatbot = request.app.state.chatbot
    return chatbot.answer(
        raw_question=payload.question,
        code_snippet=payload.code_snippet,
        last_topic_id=payload.last_topic_id,
        history=payload.history,
        approach=payload.approach,
        log_unanswered=payload.log_unanswered,
        allow_llm=payload.allow_llm,
        force_synthesize=payload.force_synthesize,
    )


@router.post("/chat/stream")
def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    chatbot = request.app.state.chatbot
    return StreamingResponse(
        chatbot.stream_answer(
            raw_question=payload.question,
            code_snippet=payload.code_snippet,
            last_topic_id=payload.last_topic_id,
            history=payload.history,
            approach=payload.approach,
            log_unanswered=payload.log_unanswered,
            allow_llm=payload.allow_llm,
            force_synthesize=payload.force_synthesize,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/sandbox/run", response_model=SandboxResponse)
def sandbox_run(payload: SandboxRequest, request: Request) -> SandboxResponse:
    settings = request.app.state.settings
    if not settings.enable_sandbox:
        raise HTTPException(
            status_code=403,
            detail="Code execution sandbox is disabled. Set LEARNWITHBOT_ENABLE_SANDBOX=true to enable.",
        )
    return run_python_sandboxed(payload.code)


@router.get("/topics", response_model=list[TopicSummary])
def list_topics(
    request: Request,
    q: str | None = Query(default=None, max_length=100),
) -> list[TopicSummary]:
    chatbot = request.app.state.chatbot
    return chatbot.list_topics(query=q)


@router.get("/topics/{topic_id}", response_model=TopicDetail)
def get_topic(topic_id: str, request: Request) -> TopicDetail:
    chatbot = request.app.state.chatbot
    detail = chatbot.get_topic(topic_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Topic '{topic_id}' not found")
    return detail
