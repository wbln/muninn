"""Client for the LiteLLM gateway (OpenAI-compatible): STT and chat completions.

Everything that talks to a model goes through here, so the contract lives in one
place: url and key from env, model names from env, nothing hardcoded.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
import numpy as np

from ..config import Settings
from ..errors import GatewayError
from . import audio

log = logging.getLogger("muninn.gateway")


class GatewayClient:
    def __init__(
        self, settings: Settings, *, stt_model: str | None = None, summary_model: str | None = None
    ) -> None:
        self.settings = settings
        # UI settings (meta) override the env defaults; resolved per stage so a
        # model change affects the next run, never the one in flight.
        self.stt_model = stt_model or settings.stt_model
        self.summary_model = summary_model or settings.summary_model

    # ------------------------------------------------------------- plumbing

    def _url(self, path: str) -> str:
        if not self.settings.litellm_url:
            raise GatewayError("LITELLM_URL is not set")
        return f"{self.settings.litellm_url}{path}"

    def _headers(self) -> dict[str, str]:
        if not self.settings.litellm_api_key:
            raise GatewayError("LITELLM_API_KEY is not set")
        return {"Authorization": f"Bearer {self.settings.litellm_api_key}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(max(1, self.settings.http_retries)):
            try:
                response = httpx.request(
                    method,
                    self._url(path),
                    headers=self._headers(),
                    timeout=self.settings.http_timeout_s,
                    **kwargs,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                log.warning("%s %s failed (%s), attempt %d", method, path, exc, attempt + 1)
            else:
                if response.status_code < 500 and response.status_code != 429:
                    if response.status_code >= 400:
                        raise GatewayError(
                            f"{method} {path} -> HTTP {response.status_code}: {response.text[:300]}"
                        )
                    return response
                last_error = GatewayError(f"{method} {path} -> HTTP {response.status_code}")
                log.warning(
                    "%s %s -> HTTP %d, attempt %d", method, path, response.status_code, attempt + 1
                )
            time.sleep(self.settings.http_retry_backoff_s * (attempt + 1))
        raise GatewayError(f"{method} {path} failed after retries: {last_error}")

    # ------------------------------------------------------------------ STT

    def transcribe(self, pcm: np.ndarray, sample_rate: int) -> str:
        """One chunk of audio -> text with punctuation. Empty text means silence, not failure."""
        wav = audio.wav_bytes(pcm, sample_rate)
        response = self._request(
            "POST",
            "/v1/audio/transcriptions",
            files={"file": ("chunk.wav", wav, "audio/wav")},
            data={"model": self.stt_model},
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise GatewayError(f"transcriptions reply is not JSON: {response.text[:200]}") from exc
        text = payload.get("text")
        if text is None:
            raise GatewayError(f"transcriptions reply has no 'text': {str(payload)[:200]}")
        return str(text).strip()

    # ----------------------------------------------------------------- chat

    def chat(
        self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float = 0.3
    ) -> str:
        response = self._request(
            "POST",
            "/v1/chat/completions",
            json={
                "model": self.summary_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        try:
            payload = response.json()
            choice = payload["choices"][0]
        except (ValueError, KeyError, IndexError) as exc:
            raise GatewayError(f"chat reply is malformed: {response.text[:200]}") from exc
        content = (choice.get("message") or {}).get("content") or ""
        content = str(content).strip()
        if not content:
            raise GatewayError("chat reply is empty (model produced no content)")
        return content

    # --------------------------------------------------------------- health

    def models(self) -> list[str] | None:
        """Model aliases the gateway serves; None when the gateway is unreachable —
        /api/status must not report an unreachable gateway as a healthy one."""
        try:
            response = self._request("GET", "/v1/models")
            data = response.json().get("data", [])
        except (GatewayError, ValueError):
            return None
        return [str(item.get("id")) for item in data if isinstance(item, dict)]
