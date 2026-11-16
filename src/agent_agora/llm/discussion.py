from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

from ..domain import Agent, DiscussionTopic, MemoryRecord
from ..environment import setting_or_env
from .fake import DeterministicLanguageModel
from .prompts import (
    DEFAULT_GENERATION_LIMITS,
    GenerationLimits,
    build_discussion_system_prompt,
    build_post_prompt,
    build_reply_prompt,
)


class DiscussionCompletion(Protocol):
    def __call__(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        seed: int,
    ) -> str: ...


class PromptedDiscussionModel:
    """Generate forum text from persona-aware, length-aware prompts."""

    def __init__(
        self,
        complete: DiscussionCompletion,
        *,
        limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
        seed: int = 42,
        model_name: str = "prompted_discussion",
    ):
        self.complete = complete
        self.limits = limits
        self.seed = seed
        self.model_name = model_name
        self.system_prompt = build_discussion_system_prompt(limits)
        self._stance_model = DeterministicLanguageModel()

    def write_post(
        self, agent: Agent, topic: DiscussionTopic, memories: list[MemoryRecord]
    ) -> str:
        user_prompt = build_post_prompt(agent, topic, memories, self.limits)
        return self._complete(
            user_prompt,
            max_tokens=self.limits.post_max_tokens,
            request_kind="post",
        )

    def write_reply(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        parent_text: str,
        memories: list[MemoryRecord],
    ) -> str:
        user_prompt = build_reply_prompt(
            agent, topic, parent_text, memories, self.limits
        )
        return self._complete(
            user_prompt,
            max_tokens=self.limits.reply_max_tokens,
            request_kind="reply",
        )

    def answer_stance_question(self, agent: Agent, topic: DiscussionTopic) -> str:
        # Stance scoring is still the deterministic embedded-score placeholder.
        return self._stance_model.answer_stance_question(agent, topic)

    def _complete(self, user_prompt: str, *, max_tokens: int, request_kind: str) -> str:
        request_seed = _stable_seed(self.seed, request_kind, user_prompt)
        text = self.complete(
            self.system_prompt,
            user_prompt,
            max_tokens=max_tokens,
            seed=request_seed,
        ).strip()
        if not text:
            raise RuntimeError(f"discussion model returned an empty {request_kind}")
        return text


class OpenAICompatibleChatCompletion:
    """Small stdlib client for an OpenAI-compatible chat-completions API."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
        max_tokens_field: str = "max_tokens",
        extra_headers: Mapping[str, str] | None = None,
    ):
        if not model:
            raise ValueError("discussion_generation.model is required")
        if not base_url:
            raise ValueError("discussion_generation base URL is required")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("discussion_generation.temperature must be between 0 and 2")
        if max_tokens_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError(
                "discussion_generation.max_tokens_field must be max_tokens "
                "or max_completion_tokens"
            )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_tokens_field = max_tokens_field
        self.extra_headers = dict(extra_headers or {})

    def __call__(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        seed: int,
    ) -> str:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ValueError(
                f"environment variable {self.api_key_env} is required for discussion generation"
            )
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "seed": seed,
            self.max_tokens_field: max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"discussion generation request failed ({exc.code}): {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"discussion generation request failed: {exc.reason}") from exc

        try:
            choice = result["choices"][0]
            text = str(choice["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("discussion generation response has an invalid shape") from exc
        if choice.get("finish_reason") == "length":
            raise RuntimeError(
                "discussion generation reached its hard token limit; refusing to archive "
                "possibly truncated text"
            )
        return text


def make_discussion_model(
    config: Mapping[str, Any] | None,
    *,
    experiment_seed: int,
):
    settings = dict(config or {})
    backend = str(settings.get("backend", "deterministic"))
    if backend in {"deterministic", "fake"}:
        return DeterministicLanguageModel()
    if backend not in {"openai_compatible", "openrouter"}:
        raise ValueError(f"unsupported discussion_generation backend: {backend}")

    is_openrouter = backend == "openrouter"
    model = setting_or_env(
        settings,
        "model",
        env_name_setting="model_env",
        default_env_name="OPENROUTER_MODEL" if is_openrouter else "",
    )
    base_url = setting_or_env(
        settings,
        "base_url",
        env_name_setting="base_url_env",
        default_env_name="OPENROUTER_BASE_URL" if is_openrouter else "",
        default="" if is_openrouter else "https://api.openai.com/v1",
    )
    if not model:
        expected = "OPENROUTER_MODEL" if is_openrouter else "discussion_generation.model"
        raise ValueError(f"discussion model is required; set {expected}")
    if not base_url:
        expected = (
            "OPENROUTER_BASE_URL" if is_openrouter else "discussion_generation.base_url"
        )
        raise ValueError(f"discussion base URL is required; set {expected}")

    site_url = setting_or_env(
        settings,
        "site_url",
        env_name_setting="site_url_env",
        default_env_name="OPENROUTER_SITE_URL" if is_openrouter else "",
    )
    app_name = setting_or_env(
        settings,
        "app_name",
        env_name_setting="app_name_env",
        default_env_name="OPENROUTER_APP_NAME" if is_openrouter else "",
    )
    extra_headers = {}
    if site_url:
        extra_headers["HTTP-Referer"] = site_url
    if app_name:
        extra_headers["X-Title"] = app_name

    limit_settings = dict(settings.get("limits", {}))
    limits = GenerationLimits(
        post_target_tokens=int(limit_settings.get("post_target_tokens", 140)),
        post_max_tokens=int(limit_settings.get("post_max_tokens", 180)),
        reply_target_tokens=int(limit_settings.get("reply_target_tokens", 90)),
        reply_max_tokens=int(limit_settings.get("reply_max_tokens", 120)),
        reflection_target_tokens=int(
            limit_settings.get("reflection_target_tokens", 140)
        ),
        reflection_max_tokens=int(limit_settings.get("reflection_max_tokens", 180)),
    )
    completion = OpenAICompatibleChatCompletion(
        model=model,
        base_url=base_url,
        api_key_env=str(
            settings.get(
                "api_key_env", "OPENROUTER_API_KEY" if is_openrouter else "OPENAI_API_KEY"
            )
        ),
        temperature=float(settings.get("temperature", 0.2)),
        timeout_seconds=float(settings.get("timeout_seconds", 60.0)),
        max_tokens_field=str(
            settings.get(
                "max_tokens_field", "max_completion_tokens" if is_openrouter else "max_tokens"
            )
        ),
        extra_headers=extra_headers,
    )
    return PromptedDiscussionModel(
        completion,
        limits=limits,
        seed=int(settings.get("seed", experiment_seed)),
        model_name=f"{backend}:{model}",
    )


def _stable_seed(base_seed: int, request_kind: str, prompt: str) -> int:
    digest = hashlib.sha256(
        f"{base_seed}\0{request_kind}\0{prompt}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
