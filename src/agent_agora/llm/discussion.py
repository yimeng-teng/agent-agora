from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import ssl
import time
import urllib.error
import urllib.request
from http.client import IncompleteRead
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..domain import Agent, DiscussionTopic, ForumAction, MemoryRecord
from ..environment import setting_or_env
from .fake import DeterministicLanguageModel
from .prompts import (
    DEFAULT_GENERATION_LIMITS,
    GenerationLimits,
    build_choice_prompt,
    build_choice_system_prompt,
    build_discussion_system_prompt,
    build_note_from_reply_prompt,
    build_post_prompt,
    build_reply_and_update_prompt,
    build_shorten_prompt,
    build_stance_update_prompt,
    build_reply_prompt,
    build_stance_prompt,
    parse_forum_action,
    parse_reply_and_note,
    strip_stance_tags,
)

LOGGER = logging.getLogger(__name__)
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True, slots=True)
class CompletionResponse:
    """Completion text plus provider-reported accounting metadata."""

    text: str
    accounting: dict[str, Any] = field(default_factory=dict)


class CompletionTokenLimitError(RuntimeError):
    """Raised when a provider truncates a completion at the requested limit."""

    def __init__(
        self,
        message: str,
        *,
        text: str = "",
        accounting: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.text = text
        self.accounting = dict(accounting or {})


class TransientCompletionError(RuntimeError):
    """Raised when a completion request fails for a retryable network reason."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class DiscussionCompletion(Protocol):
    def __call__(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        seed: int,
    ) -> str | CompletionResponse: ...


class PromptedDiscussionModel:
    """Generate posts, replies, and stance answers with a shared length budget.

    Truncated post/stance/choice output is discarded and retried with a
    tighter instructed max. A truncated reply+note keeps the fragment and
    shortens only that fragment, without resending the thread.
    """

    def __init__(
        self,
        complete: DiscussionCompletion,
        *,
        limits: GenerationLimits = DEFAULT_GENERATION_LIMITS,
        seed: int = 42,
        model_name: str = "prompted_discussion",
        token_limit_retries: int = 5,
        retry_backoff_seconds: float = 1.0,
    ):
        if token_limit_retries < 0:
            raise ValueError("token_limit_retries must not be negative")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must not be negative")
        self.complete = complete
        self.limits = limits
        self.seed = seed
        self.model_name = model_name
        self.token_limit_retries = token_limit_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.system_prompt = build_discussion_system_prompt(limits)
        self._billing_records: list[dict[str, Any]] = []

    def write_post(
        self, agent: Agent, topic: DiscussionTopic, memories: list[MemoryRecord]
    ) -> str:
        return self._complete(
            "post",
            lambda limits: build_post_prompt(agent, topic, memories, limits),
            agent=agent,
        )

    def write_reply(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        parent_text: str,
        memories: list[MemoryRecord],
        parent_author: str = "",
    ) -> str:
        return self._complete(
            "reply",
            lambda limits: build_reply_prompt(
                agent,
                topic,
                parent_text,
                memories,
                limits,
                parent_author=parent_author,
            ),
            agent=agent,
        )

    def write_reply_and_update(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        prior: float,
        post_text: str,
        memories: list[MemoryRecord],
        parent_author: str = "",
    ) -> tuple[str, str]:
        limits = self.limits
        api_max = limits.reply_max_tokens + limits.reflection_max_tokens
        system = build_discussion_system_prompt(limits)
        user = build_reply_and_update_prompt(
            agent, topic, post_text, memories, limits, parent_author=parent_author
        )
        base_seed = _stable_seed(
            _agent_generation_seed(agent, self.seed), "reply", user
        )
        response: str | CompletionResponse | None = None
        for attempt in range(self.token_limit_retries + 1):
            seed = (base_seed + attempt) & 0x7FFFFFFF
            try:
                response = self.complete(
                    system, user, max_tokens=api_max, seed=seed
                )
                break
            except CompletionTokenLimitError as error:
                self._record("reply", error.accounting)
                return self._finish_truncated_reply_and_note(agent, error.text)
            except TransientCompletionError as error:
                if attempt == self.token_limit_retries:
                    raise
                delay = _retry_delay(self.retry_backoff_seconds, attempt, error)
                if delay:
                    time.sleep(delay)
        if response is None:
            raise RuntimeError("discussion model returned an empty reply")
        raw = self._record_response("reply", response)
        reply, note = parse_reply_and_note(raw)
        if not reply:
            raise RuntimeError("discussion model returned an empty reply")
        if not note:
            note = self._note_from_reply(agent, reply)
        return reply, strip_stance_tags(note)

    def _finish_truncated_reply_and_note(
        self, agent: Agent, truncated: str
    ) -> tuple[str, str]:
        reply, note = parse_reply_and_note(truncated)
        if not reply:
            reply = (truncated or "").strip()
        if not reply:
            raise RuntimeError("discussion model returned an empty reply")
        reply = self._shorten(agent, "reply", reply)
        if note:
            note = self._shorten(agent, "reflection", note)
        else:
            note = self._note_from_reply(agent, reply)
        return reply, strip_stance_tags(note)

    def _shorten(self, agent: Agent, kind: str, text: str) -> str:
        return self._complete(
            kind,
            lambda limits: build_shorten_prompt(text, kind=kind, limits=limits),
            agent=agent,
        )

    def _note_from_reply(self, agent: Agent, reply: str) -> str:
        return strip_stance_tags(
            self._complete(
                "reflection",
                lambda limits: build_note_from_reply_prompt(reply, limits),
                agent=agent,
            )
        )

    def _record_response(
        self, request_kind: str, response: str | CompletionResponse
    ) -> str:
        if isinstance(response, CompletionResponse):
            self._record(request_kind, response.accounting)
            return response.text.strip()
        self._record(request_kind, None)
        return response.strip()

    def _record(self, request_kind: str, accounting: Mapping[str, Any] | None) -> None:
        if accounting:
            self._billing_records.append({"request_kind": request_kind, **accounting})
            return
        self._billing_records.append(
            {
                "request_kind": request_kind,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": None,
                "cost_source": "unavailable",
            }
        )

    def answer_stance_question(
        self, agent: Agent, topic: DiscussionTopic, forum_text: str = ""
    ) -> str:
        return self._complete(
            "stance",
            lambda limits: build_stance_prompt(
                agent, topic, limits, forum_text=forum_text
            ),
            agent=agent,
        )

    def update_stance(
        self,
        agent: Agent,
        topic: DiscussionTopic,
        prior: float,
        post_text: str,
    ) -> str:
        return self._complete(
            "reflection",
            lambda limits: build_stance_update_prompt(
                agent, topic, prior, post_text, limits
            ),
            agent=agent,
        )

    def choose_action(
        self,
        agent: Agent,
        legal_actions: Sequence[ForumAction],
        catalog: Sequence[Mapping[str, Any]],
    ) -> ForumAction | None:
        if not legal_actions:
            return None
        text = self._complete(
            "choice",
            lambda limits: build_choice_prompt(agent, legal_actions, catalog, limits),
            agent=agent,
        )
        return parse_forum_action(text, legal_actions)

    def _complete(
        self,
        request_kind: str,
        build_user: Callable[[GenerationLimits], str],
        *,
        agent: Agent,
    ) -> str:
        """Shared retry path used by post, reply, stance, stance update, and choose_action."""
        limits = self.limits
        api_max = getattr(self.limits, f"{request_kind}_max_tokens")
        base_seed = _agent_generation_seed(agent, self.seed)
        for attempt in range(self.token_limit_retries + 1):
            system_prompt = _system_prompt_for(request_kind, limits)
            user_prompt = build_user(limits)
            seed = (
                _stable_seed(base_seed, request_kind, user_prompt) + attempt
            ) & 0x7FFFFFFF
            try:
                response = self.complete(
                    system_prompt,
                    user_prompt,
                    max_tokens=api_max,
                    seed=seed,
                )
                break
            except (CompletionTokenLimitError, TransientCompletionError) as error:
                if attempt == self.token_limit_retries:
                    raise
                if isinstance(error, CompletionTokenLimitError):
                    limits = limits.tighten(request_kind)
                delay = _retry_delay(self.retry_backoff_seconds, attempt, error)
                LOGGER.warning(
                    "completion attempt %d failed (%s); retrying in %.1fs "
                    "(instructed %s_max_tokens=%d, api_max_tokens=%d)",
                    attempt + 1,
                    error,
                    delay,
                    request_kind,
                    getattr(limits, f"{request_kind}_max_tokens"),
                    api_max,
                )
                if delay:
                    time.sleep(delay)
        text = self._record_response(request_kind, response)
        if not text:
            raise RuntimeError(f"discussion model returned an empty {request_kind}")
        return text

    def billing_report(self) -> dict[str, Any]:
        records = [dict(record) for record in self._billing_records]
        priced = [record for record in records if record.get("cost_usd") is not None]
        summary = {
            "request_count": len(records),
            "priced_request_count": len(priced),
            "prompt_tokens": sum(int(record.get("prompt_tokens", 0)) for record in records),
            "cached_prompt_tokens": sum(
                int(record.get("cached_prompt_tokens", 0)) for record in records
            ),
            "completion_tokens": sum(
                int(record.get("completion_tokens", 0)) for record in records
            ),
            "reasoning_tokens": sum(
                int(record.get("reasoning_tokens", 0)) for record in records
            ),
            "total_tokens": sum(int(record.get("total_tokens", 0)) for record in records),
            "cost_usd": round(sum(float(record["cost_usd"]) for record in priced), 12),
        }
        return {"currency": "USD", "summary": summary, "requests": records}

    def restore_billing(self, report: Mapping[str, Any] | None) -> None:
        """Restore accounting accumulated before a checkpoint."""

        self._billing_records = [
            dict(record) for record in (report or {}).get("requests", [])
        ]


class OpenAICompatibleChatCompletion:
    """Small stdlib client for an OpenAI-compatible chat-completions API."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
        max_tokens_field: str = "max_tokens",
        extra_headers: Mapping[str, str] | None = None,
        include_usage: bool = False,
        reasoning_effort: str | None = None,
        input_price_per_million: float | None = None,
        cached_input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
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
        self.include_usage = include_usage
        self.reasoning_effort = _optional_reasoning_effort(reasoning_effort)
        self.input_price_per_million = input_price_per_million
        self.cached_input_price_per_million = cached_input_price_per_million
        self.output_price_per_million = output_price_per_million

    def __call__(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        seed: int,
    ) -> CompletionResponse:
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
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.include_usage:
            body["usage"] = {"include": True}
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
            message = f"discussion generation request failed ({exc.code}): {detail}"
            if _is_transient_http_error(exc.code, detail):
                raise TransientCompletionError(
                    message,
                    retry_after_seconds=_retry_after_seconds(detail, exc.headers),
                ) from exc
            raise RuntimeError(message) from exc
        except urllib.error.URLError as exc:
            raise TransientCompletionError(
                f"discussion generation request failed: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise TransientCompletionError(
                "discussion generation request timed out"
            ) from exc
        except (ssl.SSLError, IncompleteRead, ConnectionResetError, BrokenPipeError) as exc:
            raise TransientCompletionError(
                f"discussion generation request failed: {exc}"
            ) from exc

        try:
            choice = result["choices"][0]
            text = str(choice["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("discussion generation response has an invalid shape") from exc
        accounting = self._accounting(result, choice)
        if choice.get("finish_reason") == "length":
            raise CompletionTokenLimitError(
                "discussion generation reached its hard token limit; refusing to archive "
                "possibly truncated text",
                text=text,
                accounting=accounting,
            )
        return CompletionResponse(text=text, accounting=accounting)

    def _accounting(
        self, result: Mapping[str, Any], choice: Mapping[str, Any]
    ) -> dict[str, Any]:
        usage = result.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        prompt_tokens = _nonnegative_int(usage.get("prompt_tokens"))
        completion_tokens = _nonnegative_int(usage.get("completion_tokens"))
        total_tokens = _nonnegative_int(
            usage.get("total_tokens"), default=prompt_tokens + completion_tokens
        )
        prompt_details = usage.get("prompt_tokens_details")
        prompt_details = prompt_details if isinstance(prompt_details, Mapping) else {}
        completion_details = usage.get("completion_tokens_details")
        completion_details = (
            completion_details if isinstance(completion_details, Mapping) else {}
        )
        cached_tokens = _nonnegative_int(prompt_details.get("cached_tokens"))
        reasoning_tokens = _nonnegative_int(completion_details.get("reasoning_tokens"))

        provider_cost = _optional_float(usage.get("cost"))
        if provider_cost is not None:
            cost = provider_cost
            cost_source = "provider"
        else:
            cost = self._estimated_cost(prompt_tokens, cached_tokens, completion_tokens)
            cost_source = "configured_prices" if cost is not None else "unavailable"

        return {
            "request_id": result.get("id"),
            "requested_model": self.model,
            "served_model": result.get("model"),
            "provider": result.get("provider"),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost,
            "cost_source": cost_source,
            "configured_pricing_usd_per_million": {
                "input": self.input_price_per_million,
                "cached_input": self.cached_input_price_per_million,
                "output": self.output_price_per_million,
            },
        }

    def _estimated_cost(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int
    ) -> float | None:
        if self.input_price_per_million is None or self.output_price_per_million is None:
            return None
        cached_rate = (
            self.cached_input_price_per_million
            if self.cached_input_price_per_million is not None
            else self.input_price_per_million
        )
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        cost = (
            uncached_tokens * self.input_price_per_million
            + cached_tokens * cached_rate
            + completion_tokens * self.output_price_per_million
        ) / 1_000_000
        return round(cost, 12)


def make_chat_completion(
    config: Mapping[str, Any] | None,
    *,
    backend: str,
    require_pricing: bool = False,
) -> OpenAICompatibleChatCompletion:
    settings = dict(config or {})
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

    prices: dict[str, float | None]
    if is_openrouter and require_pricing:
        prices = dict(_openrouter_prices(model, settings.get("pricing_csv")))
    else:
        prices = {
            "input_price_per_million": _optional_price(
                settings, "input_price_per_million", ""
            ),
            "cached_input_price_per_million": _optional_price(
                settings, "cached_input_price_per_million", ""
            ),
            "output_price_per_million": _optional_price(
                settings, "output_price_per_million", ""
            ),
        }
    return OpenAICompatibleChatCompletion(
        model=model,
        base_url=base_url,
        api_key_env=str(
            settings.get(
                "api_key_env", "OPENROUTER_API_KEY" if is_openrouter else "OPENAI_API_KEY"
            )
        ),
        temperature=float(settings.get("temperature", 0.0)),
        timeout_seconds=float(settings.get("timeout_seconds", 60.0)),
        max_tokens_field=str(
            settings.get(
                "max_tokens_field",
                "max_completion_tokens" if is_openrouter else "max_tokens",
            )
        ),
        extra_headers=extra_headers,
        include_usage=bool(settings.get("include_usage", is_openrouter and require_pricing)),
        reasoning_effort=_configured_reasoning_effort(settings, is_openrouter=is_openrouter),
        input_price_per_million=prices["input_price_per_million"],
        cached_input_price_per_million=prices["cached_input_price_per_million"],
        output_price_per_million=prices["output_price_per_million"],
    )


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
    completion = make_chat_completion(
        settings,
        backend=backend,
        require_pricing=backend == "openrouter",
    )
    return PromptedDiscussionModel(
        completion,
        limits=GenerationLimits.from_mapping(settings.get("limits")),
        seed=int(settings.get("seed", experiment_seed)),
        model_name=f"{backend}:{completion.model}",
        token_limit_retries=int(settings.get("token_limit_retries", 5)),
        retry_backoff_seconds=float(settings.get("retry_backoff_seconds", 1.0)),
    )


def _system_prompt_for(request_kind: str, limits: GenerationLimits) -> str:
    if request_kind == "choice":
        return build_choice_system_prompt()
    return build_discussion_system_prompt(
        limits, forum=request_kind in {"post", "reply"}
    )


def _agent_generation_seed(agent: Agent, fallback: int) -> int:
    raw = agent.profile.get("generation_seed")
    if raw is None:
        return int(fallback) & 0x7FFFFFFF
    return int(raw) & 0x7FFFFFFF


def _stable_seed(base_seed: int, request_kind: str, prompt: str) -> int:
    digest = hashlib.sha256(
        f"{base_seed}\0{request_kind}\0{prompt}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


DEFAULT_OPENROUTER_PRICING_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "openrouter_model_pricing.csv"
)
OPENROUTER_PRICE_COLUMNS = (
    "input_price_per_million",
    "cached_input_price_per_million",
    "output_price_per_million",
)


def _openrouter_prices(
    model: str, pricing_csv: str | os.PathLike[str] | None
) -> dict[str, float]:
    path = Path(pricing_csv) if pricing_csv else DEFAULT_OPENROUTER_PRICING_PATH
    try:
        handle = path.open(newline="", encoding="utf-8")
    except OSError as error:
        raise ValueError(f"cannot read OpenRouter pricing CSV {path}: {error}") from error

    with handle:
        reader = csv.DictReader(handle)
        required_columns = {"model", *OPENROUTER_PRICE_COLUMNS}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"OpenRouter pricing CSV {path} is missing columns: {missing}")

        prices_by_model: dict[str, dict[str, float]] = {}
        for line_number, row in enumerate(reader, start=2):
            row_model = str(row.get("model") or "").strip()
            if not row_model:
                raise ValueError(
                    f"OpenRouter pricing CSV {path} has an empty model on line {line_number}"
                )
            if row_model in prices_by_model:
                raise ValueError(
                    f"OpenRouter pricing CSV {path} repeats model {row_model!r}"
                )
            prices: dict[str, float] = {}
            for column in OPENROUTER_PRICE_COLUMNS:
                raw = str(row.get(column) or "").strip()
                try:
                    value = float(raw)
                except ValueError as error:
                    raise ValueError(
                        f"OpenRouter pricing CSV {path} has invalid {column} "
                        f"for model {row_model!r}: {raw!r}"
                    ) from error
                if value < 0:
                    raise ValueError(
                        f"OpenRouter pricing CSV {path} has negative {column} "
                        f"for model {row_model!r}"
                    )
                prices[column] = value
            prices_by_model[row_model] = prices

    if model not in prices_by_model:
        raise ValueError(
            f"no OpenRouter pricing configured for model {model!r}; "
            f"add it to {path}"
        )
    return prices_by_model[model]


def _configured_reasoning_effort(
    settings: Mapping[str, Any], *, is_openrouter: bool
) -> str | None:
    if "reasoning_effort" not in settings:
        return "none" if is_openrouter else None
    return _optional_reasoning_effort(settings.get("reasoning_effort"))


def _optional_reasoning_effort(value: Any) -> str | None:
    if value is None or value == "":
        return None
    effort = str(value).strip().lower()
    if effort not in REASONING_EFFORTS:
        allowed = ", ".join(REASONING_EFFORTS)
        raise ValueError(f"reasoning_effort must be one of: {allowed}")
    return effort


def _optional_price(
    settings: Mapping[str, Any], setting_name: str, default_env_name: str
) -> float | None:
    raw = setting_or_env(
        settings,
        setting_name,
        env_name_setting=f"{setting_name}_env",
        default_env_name=default_env_name,
    )
    if not raw:
        return None
    value = float(raw)
    if value < 0:
        raise ValueError(f"{setting_name} must not be negative")
    return value


def _nonnegative_int(value: Any, *, default: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, parsed)


def _retry_delay(backoff_seconds: float, attempt: int, error: BaseException) -> float:
    delay = backoff_seconds * (2 ** attempt)
    retry_after = getattr(error, "retry_after_seconds", None)
    if retry_after:
        delay = max(delay, float(retry_after))
    return delay + random.uniform(0, min(8.0, delay * 0.05))


def _retry_after_seconds(detail: str, headers: Mapping[str, str] | None = None) -> float | None:
    candidates: list[Any] = []
    if headers is not None:
        candidates.append(headers.get("Retry-After") or headers.get("retry-after"))
    try:
        payload = json.loads(detail)
    except json.JSONDecodeError:
        payload = None
    error = payload.get("error") if isinstance(payload, dict) else None
    metadata = error.get("metadata") if isinstance(error, dict) else None
    nested = metadata.get("headers") if isinstance(metadata, dict) else None
    if isinstance(nested, dict):
        candidates.append(nested.get("Retry-After") or nested.get("retry-after"))
    for raw in candidates:
        parsed = _optional_float(raw)
        if parsed is not None:
            return min(parsed, 180.0)
    return None


def _is_transient_http_error(code: int, detail: str) -> bool:
    if code in {408, 409, 425, 429} or code >= 500:
        return True
    if code != 402:
        return False
    try:
        payload = json.loads(detail)
    except json.JSONDecodeError:
        return "in_flight_budget_exhausted" in detail
    error = payload.get("error") if isinstance(payload, dict) else None
    metadata = error.get("metadata") if isinstance(error, dict) else None
    reason = metadata.get("reason") if isinstance(metadata, dict) else None
    return reason == "in_flight_budget_exhausted"


def _optional_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def complete_with_retries(
    completion: DiscussionCompletion,
    system: str,
    user: str,
    *,
    max_tokens: int,
    seed: int,
    retries: int = 5,
    backoff_seconds: float = 1.0,
) -> str | CompletionResponse:
    """Retry truncated JSON/API completions by raising the API budget, not shrinking the prompt."""
    if retries < 0:
        raise ValueError("retries must not be negative")
    budget = max_tokens
    for attempt in range(retries + 1):
        try:
            return completion(
                system,
                user,
                max_tokens=budget,
                seed=(seed + attempt) & 0x7FFFFFFF,
            )
        except (CompletionTokenLimitError, TransientCompletionError) as error:
            if attempt == retries:
                raise
            if isinstance(error, CompletionTokenLimitError):
                budget = min(max(budget + 256, budget * 3 // 2), max_tokens * 4)
            delay = _retry_delay(backoff_seconds, attempt, error)
            LOGGER.warning(
                "completion attempt %d failed (%s); retrying in %.1fs (api_max_tokens=%d)",
                attempt + 1,
                error,
                delay,
                budget,
            )
            if delay:
                time.sleep(delay)
    raise RuntimeError("completion retries exhausted")
