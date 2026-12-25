from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import AppSettings, load_settings
from app.routes import router
from app.services.chatbot import ChatbotService
from app.services.llm_client import OllamaClient
from app.services.matcher import ApproachName, MatchingEngine, load_kb_entries

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = BASE_DIR / "data" / "knowledge_base.json"
DEFAULT_INDEX_DIR = BASE_DIR / "data" / "index"
DEFAULT_LOG_PATH = BASE_DIR / "data" / "logs" / "unanswered.jsonl"


def create_app(
    kb_path: Path = DEFAULT_KB_PATH,
    enable_semantic: bool | None = None,
    default_approach: ApproachName | None = None,
    llm_client: OllamaClient | None = None,
    enable_sandbox: bool | None = None,
) -> FastAPI:
    loaded = load_settings()
    resolved_semantic = loaded.enable_semantic if enable_semantic is None else enable_semantic
    resolved_approach: ApproachName = (
        default_approach if default_approach is not None else loaded.default_approach  # type: ignore[assignment]
    )
    resolved_sandbox = loaded.enable_sandbox if enable_sandbox is None else enable_sandbox
    settings = AppSettings(
        app_name=loaded.app_name,
        enable_semantic=resolved_semantic,
        default_approach=resolved_approach,
        llm_provider=loaded.llm_provider,
        llm_enabled=loaded.llm_enabled,
        ollama_url=loaded.ollama_url,
        ollama_model=loaded.ollama_model,
        enable_sandbox=resolved_sandbox,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        entries = load_kb_entries(kb_path)
        engine = MatchingEngine(
            entries=entries,
            enable_semantic=resolved_semantic,
            default_approach=resolved_approach,
            index_dir=DEFAULT_INDEX_DIR,
        )
        if resolved_approach in ("semantic", "hybrid") and not engine.semantic_ready:
            engine.default_approach = "tfidf"

        resolved_llm_client = llm_client
        if resolved_llm_client is None and settings.llm_provider == "ollama":
            resolved_llm_client = OllamaClient(
                base_url=settings.ollama_url,
                model=settings.ollama_model,
            )

        app.state.settings = settings
        app.state.engine = engine
        app.state.chatbot = ChatbotService(
            entries=entries,
            engine=engine,
            log_path=DEFAULT_LOG_PATH,
            llm_client=resolved_llm_client,
            llm_enabled_default=settings.llm_enabled,
        )
        yield

    app = FastAPI(
        title="learnWithBot API",
        description="Conversational Python study companion over a curated KB, traceback diagnosis, and optional grounded local LLM",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    app.include_router(router)
    return app


app = create_app()
