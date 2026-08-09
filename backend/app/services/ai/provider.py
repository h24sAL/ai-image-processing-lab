"""Optional LLM provider. Heuristic path is always available offline.

LLM output is interpretive only — never used as the optimality score.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Protocol


class TextProvider(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class HeuristicProvider:
    """Deterministic local provider used when no LLM API is configured."""

    def complete(self, system: str, user: str) -> str:
        # Heuristic provider does not generate free-form text here.
        # Callers should prefer structured heuristic methods on AIService.
        return (
            "[heuristic-provider] LLM is not configured. "
            "Using rule-based interpretation of quantitative metrics."
        )


class OpenAICompatibleProvider:
    """Minimal OpenAI-compatible chat completions client via stdlib."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response: {body}") from exc


def get_text_provider() -> tuple[TextProvider, str]:
    """Return (provider, mode) where mode is 'llm' or 'heuristic'."""
    api_key = os.getenv("AI_LAB_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return HeuristicProvider(), "heuristic"

    base_url = os.getenv("AI_LAB_LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("AI_LAB_LLM_MODEL", "gpt-4o-mini")
    return (
        OpenAICompatibleProvider(api_key=api_key, base_url=base_url, model=model),
        "llm",
    )


def try_parse_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None
        return None
