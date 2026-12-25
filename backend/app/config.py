import os
from dataclasses import dataclass


def get_env(primary: str, legacy: str | None = None, default: str = "") -> str:
    """Read an environment variable with backward-compatible legacy fallback."""
    val = os.getenv(primary)
    if val is not None and val != "":
        return val
    if legacy:
        legacy_val = os.getenv(legacy)
        if legacy_val is not None and legacy_val != "":
            return legacy_val
    return default


@dataclass(frozen=True)
class AppSettings:
    app_name: str
    enable_semantic: bool
    default_approach: str
    llm_provider: str
    llm_enabled: bool
    ollama_url: str
    ollama_model: str
    enable_sandbox: bool


def load_settings() -> AppSettings:
    return AppSettings(
        app_name="learnWithBot",
        enable_semantic=get_env("LEARNWITHBOT_ENABLE_SEMANTIC", "PYPAL_ENABLE_SEMANTIC", "true").lower() == "true",
        default_approach=get_env("LEARNWITHBOT_APPROACH", "PYPAL_APPROACH", "hybrid").lower(),
        llm_provider=get_env("LEARNWITHBOT_LLM_PROVIDER", None, "ollama").lower(),
        llm_enabled=get_env("LEARNWITHBOT_LLM_ENABLED", None, "false").lower() == "true",
        ollama_url=get_env("LEARNWITHBOT_OLLAMA_URL", None, "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=get_env("LEARNWITHBOT_OLLAMA_MODEL", None, "qwen2.5-coder:3b"),
        enable_sandbox=get_env("LEARNWITHBOT_ENABLE_SANDBOX", None, "false").lower() == "true",
    )
