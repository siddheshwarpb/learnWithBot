import json
from typing import Iterator

import httpx


class LLMUnavailableError(RuntimeError):
    """Raised when the configured local LLM provider cannot be reached."""


def build_grounded_prompt(
    question: str,
    kb_context: list[dict],
    code_snippet: str | None = None,
    history_summary: str | None = None,
) -> tuple[str, str]:
    """Construct system and user prompts strictly grounded on retrieved KB context."""
    system_prompt = (
        "You are learnWithBot, a calm, concise Python 3.11+ tutor. "
        "Ground your explanation in the retrieved knowledge-base snippets below whenever applicable. "
        "If the user's question covers a Python topic outside the snippets, give an accurate, concise Python 3.11+ explanation "
        "and clearly note what is inferred versus verified. Keep code examples short and runnable."
    )

    context_blocks: list[str] = []
    for item in kb_context[:3]:
        context_blocks.append(
            f"- [{item.get('id')}] {item.get('topic')}: {item.get('question')}\n"
            f"  Answer: {item.get('answer')}\n"
            f"  Code:\n{item.get('code')}"
        )

    parts: list[str] = []
    if history_summary:
        parts.append(f"Recent conversation context:\n{history_summary}")
    if context_blocks:
        parts.append("Closest verified KB entries:\n" + "\n".join(context_blocks))
    if code_snippet and code_snippet.strip():
        parts.append(f"User code / traceback:\n```python\n{code_snippet.strip()}\n```")
    parts.append(f"User question: {question}")

    return system_prompt, "\n\n".join(parts)


class OllamaClient:
    """HTTP client for local Ollama inference (with streaming support)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5-coder:3b",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.transport = transport

    def is_available(self, timeout: float = 0.5) -> bool:
        try:
            with httpx.Client(timeout=timeout, transport=self.transport) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        timeout: float = 20.0,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
        }
        try:
            with httpx.Client(timeout=timeout, transport=self.transport) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
                text = (data.get("response") or "").strip()
                if not text:
                    raise LLMUnavailableError("Local LLM returned an empty response.")
                return text
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Ollama unavailable at {self.base_url}: {exc}") from exc

    def stream_generate(
        self,
        prompt: str,
        system_prompt: str = "",
        timeout: float = 30.0,
    ) -> Iterator[str]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": True,
        }
        try:
            with httpx.Client(timeout=timeout, transport=self.transport) as client:
                with client.stream("POST", f"{self.base_url}/api/generate", json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Ollama stream unavailable at {self.base_url}: {exc}") from exc
