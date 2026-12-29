"""
OpenAI-compatible chat completions backend.

Covers Groq and any local server that speaks the same shape (ollama, vLLM,
llama.cpp server). One class, two config blocks, because the wire format is
identical and duplicating it would just be two places to fix a bug.
"""

from __future__ import annotations

import os

from ..http_util import HttpError, get_json, post_json
from ..logging_setup import get
from .base import LLMError, LLMProvider, LLMResponse

log = get("llm.openai_compat")


class OpenAICompatLLM(LLMProvider):
    def __init__(self, cfg, key: str, is_cloud: bool):
        super().__init__(cfg, config_prefix=f"llm.{key}")
        self.name = key
        self.is_cloud = is_cloud
        prefix = f"llm.{key}"
        self.base_url = cfg.get(f"{prefix}.base_url", "")
        self.model = cfg.get(f"{prefix}.model", "")
        self.key_env = cfg.get(f"{prefix}.api_key_env", "")
        self.max_tokens = int(cfg.get(f"{prefix}.max_tokens", 8000))
        self.temperature = float(cfg.get(f"{prefix}.temperature", 0.0))
        # Only the reasoning models take this, and a server rejects it for the
        # others, so it is sent only when the config block asks for it.
        self.effort = str(cfg.get(f"{prefix}.reasoning_effort", "") or "").strip()
        self.timeout = int(cfg.get(f"{prefix}.timeout_seconds", 180))
        self.retries = int(cfg.get(f"{prefix}.max_retries", 4))
        self._enabled = bool(cfg.get(f"{prefix}.enabled", False))

    def available(self) -> tuple[bool, str]:
        if not self._enabled:
            return False, "disabled in config"
        if not self.base_url or not self.model:
            return False, "base_url or model missing from config"
        if self.key_env and not os.environ.get(self.key_env, "").strip():
            return False, f"{self.key_env} not set"
        return True, "ready"

    def confirm_model(self, timeout: int = 3) -> tuple[bool | None, str]:
        """
        Ask the provider whether the configured model is one it will serve.

        `available()` reads config and the environment, and neither can know
        that a model was retired: the key stays valid, the check stays green,
        and every analysis fails. This makes the one free request that answers
        it. True and False are the provider's own answer; None means it could
        not be asked, which is not evidence of anything and is reported as such.
        """
        headers = {}
        if self.key_env:
            headers["Authorization"] = f"Bearer {os.environ.get(self.key_env, '').strip()}"
        try:
            data = get_json(f"{self.base_url}/models", headers=headers, timeout=timeout)
        except HttpError as exc:
            if exc.status == 401:
                return False, f"{self.name} rejected the key in {self.key_env}"
            why = f"HTTP {exc.status}" if exc.status else "no answer"
            return None, f"could not ask {self.name} whether '{self.model}' is offered ({why})"

        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            return None, f"could not read {self.name}'s model list"
        if self.model in {e.get("id") for e in entries if isinstance(e, dict)}:
            return True, f"ready: {self.name}"
        return False, (
            f"{self.name} does not offer '{self.model}' to this key; it may have been "
            f"retired. Set {self.config_prefix}.model in pipeline.yaml to one it lists."
        )

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> LLMResponse:
        ok, why = self.available()
        if not ok:
            raise LLMError(f"{self.name} unavailable: {why}")

        headers = {}
        if self.key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.key_env].strip()}"

        payload = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        if self.effort:
            payload["reasoning_effort"] = self.effort
        try:
            data = post_json(
                f"{self.base_url}/chat/completions",
                payload,
                headers=headers,
                timeout=self.timeout,
                max_retries=self.retries,
                direct=not self.is_cloud,
            )
        except HttpError as exc:
            # Not every server supports response_format, and not every model takes
            # reasoning_effort. Retry once without them rather than failing the
            # whole recording over a hint.
            if exc.status in (400, 422):
                payload.pop("response_format", None)
                payload.pop("reasoning_effort", None)
                try:
                    data = post_json(
                        f"{self.base_url}/chat/completions", payload,
                        headers=headers, timeout=self.timeout, max_retries=1,
                        direct=not self.is_cloud,
                    )
                except HttpError as exc2:
                    raise LLMError(f"{self.name} request failed: {exc2.explained}") from exc2
            else:
                raise LLMError(f"{self.name} request failed: {exc.explained}") from exc

        choices = data.get("choices") or []
        # A reasoning model that spends its whole budget thinking answers with a
        # null content. That is an empty answer, not a crash.
        text = (choices[0].get("message", {}).get("content") or "") if choices else ""
        usage = data.get("usage", {}) or {}
        input_tokens = int(usage.get("prompt_tokens", 0))
        output_tokens = int(usage.get("completion_tokens", 0))
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self.price(input_tokens, output_tokens),
            raw=data,
        )
