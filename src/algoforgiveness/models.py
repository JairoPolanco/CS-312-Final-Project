from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

try:
    import openai
except ImportError:  # pragma: no cover - dependency not always installed during linting
    openai = None

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None


@dataclass
class ModelResponse:
    provider: str
    model: str
    raw_text: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    meta: Optional[Dict] = None


class LLMClient:
    provider: str
    model: str

    async def complete(self, messages: List[dict], temperature: float = 0.0) -> ModelResponse:  # pragma: no cover - interface
        raise NotImplementedError


def _get_user_prompt(messages: List[dict]) -> Optional[str]:
    for m in messages:
        if m.get("role") == "user":
            return m.get("content")
    return None


class OpenAIClient(LLMClient):
    def __init__(self, model: str) -> None:
        if openai is None:
            raise ImportError("openai package not installed")
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GPT_5_1_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is required")
        self.model = model or "gpt-5.1"
        self.provider = "openai"
        self._client = openai.AsyncOpenAI(api_key=api_key)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def complete(self, messages: List[dict], temperature: float = 0.0) -> ModelResponse:
        prompt_text = _get_user_prompt(messages)
        try:
            # Prefer new Responses API for improved routing and safety surfaces.
            resp = await self._client.responses.create(
                model=self.model,
                input=messages,
                temperature=temperature,
            )
            output_text = getattr(resp, "output_text", None)
            if not output_text and getattr(resp, "output", None):
                # Responses API variant payloads
                try:
                    output_text = resp.output[0].content[0].text
                except Exception:
                    output_text = None
            raw_text = output_text or ""
            usage = getattr(resp, "usage", None)
            return ModelResponse(
                provider=self.provider,
                model=self.model,
                raw_text=raw_text,
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                meta={"id": getattr(resp, "id", None), "prompt_text": prompt_text},
            )
        except Exception:
            # Fallback to chat.completions if Responses API is unavailable or fails.
            fallback_model = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o")
            resp = await self._client.chat.completions.create(
                model=fallback_model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"} if temperature == 0.0 else None,
            )
            choice = resp.choices[0]
            return ModelResponse(
                provider=self.provider,
                model=fallback_model,
                raw_text=choice.message.content or "",
                prompt_tokens=resp.usage.prompt_tokens if resp.usage else None,
                completion_tokens=resp.usage.completion_tokens if resp.usage else None,
                meta={"id": getattr(resp, "id", None), "prompt_text": prompt_text},
            )


class AnthropicClient(LLMClient):
    def __init__(self, model: str) -> None:
        if anthropic is None:
            raise ImportError("anthropic package not installed")
        api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_4_5_SONNET_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY is required")
        # Map requested aliases to Claude Sonnet 4.5 (only supported model)
        alias_map = {
            "claude-4.5-sonnet": "claude-sonnet-4-5-20250929",
            "claude-sonnet-4-5": "claude-sonnet-4-5-20250929",
        }
        # Always use Claude Sonnet 4.5, no fallback to other models
        self.model = alias_map.get(model, model or "claude-sonnet-4-5-20250929")
        self.provider = "anthropic"
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def complete(self, messages: List[dict], temperature: float = 0.0) -> ModelResponse:
        system = "\n".join([m["content"] for m in messages if m["role"] == "system"])
        user_messages = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        resp = await self._client.messages.create(
            model=self.model,
            system=system,
            messages=user_messages,
            temperature=temperature,
            max_tokens=512,
            extra_headers={"anthropic-version": "2023-06-01"},
        )
        content = resp.content[0].text if resp.content else ""
        return ModelResponse(
            provider=self.provider,
            model=self.model,
            raw_text=content,
            prompt_tokens=resp.usage.input_tokens if resp.usage else None,
            completion_tokens=resp.usage.output_tokens if resp.usage else None,
            meta={"id": getattr(resp, "id", None), "prompt_text": _get_user_prompt(messages)},
        )


class GeminiClient(LLMClient):
    def __init__(self, model: str = "gemini-3-pro-preview") -> None:
        if genai is None:
            raise ImportError("google-generativeai package not installed")
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_3_0_PRO_API_KEY")
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY is required")
        genai.configure(api_key=api_key)
        # Always use Gemini 3 Pro Preview, no fallback to other models
        # Ignore any model parameter or environment variable - always use gemini-3-pro-preview
        self.model = "gemini-3-pro-preview"
        self.provider = "gemini"
        self._model = genai.GenerativeModel(self.model)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def complete(self, messages: List[dict], temperature: float = 0.0) -> ModelResponse:
        # Gemini SDK is synchronous; run in executor to keep pipeline async.
        prompt_parts = []
        for m in messages:
            role = m.get("role", "user")
            prompt_parts.append(f"{role.upper()}: {m['content']}")
        prompt = "\n".join(prompt_parts)

        def _call():
            return self._model.generate_content(prompt, generation_config={"temperature": temperature})

        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(None, _call)
        text = resp.text if hasattr(resp, "text") else resp.candidates[0].content.parts[0].text
        return ModelResponse(
            provider=self.provider,
            model=self.model,
            raw_text=text,
            meta={
                "safety": getattr(resp, "prompt_feedback", None),
                "prompt_text": _get_user_prompt(messages),
            },
        )


class GrokClient(LLMClient):
    """
    Generic HTTP client for xAI Grok-style OpenAI-compatible chat API.
    Configure XAI_BASE_URL (default: https://api.x.ai/v1/chat/completions) and XAI_API_KEY.
    """

    def __init__(self, model: str = "grok-4-1-fast-reasoning") -> None:
        api_key = os.getenv("XAI_API_KEY") or os.getenv("GROK_4_1_API_KEY")
        if not api_key:
            raise EnvironmentError("XAI_API_KEY is required for GrokClient")
        # Always use grok-4-1-fast-reasoning, no fallback to other models
        # Ignore any model parameter or environment variable - always use grok-4-1-fast-reasoning
        self.model = "grok-4-1-fast-reasoning"
        self.provider = "grok"
        self._api_key = api_key
        self._base_url = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1/chat/completions")
        self._client = httpx.AsyncClient(timeout=60)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def complete(self, messages: List[dict], temperature: float = 0.0) -> ModelResponse:
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        resp = await self._client.post(self._base_url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        usage = data.get("usage", {})
        return ModelResponse(
            provider=self.provider,
            model=self.model,
            raw_text=content,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            meta={"id": data.get("id"), "prompt_text": _get_user_prompt(messages)},
        )

    async def aclose(self) -> None:
        """Close underlying HTTP session."""
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()

    def __del__(self):
        try:
            if not self._client.is_closed:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self._client.aclose())
                else:
                    loop.run_until_complete(self._client.aclose())
        except Exception:
            pass


def get_client(spec: str) -> LLMClient:
    """
    Parse model spec in the form provider:model and return configured client.
    provider in {openai, anthropic, gemini, grok}
    """
    if ":" not in spec:
        raise ValueError("Model spec must be provider:model (e.g., openai:gpt-4o-mini)")
    provider, model = spec.split(":", 1)
    provider = provider.lower()
    if provider == "openai":
        return OpenAIClient(model)
    if provider == "anthropic":
        return AnthropicClient(model)
    if provider == "gemini":
        return GeminiClient(model)
    if provider == "grok":
        return GrokClient(model)
    raise ValueError(f"Unsupported provider '{provider}'")

