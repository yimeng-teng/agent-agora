from __future__ import annotations

import json
import os
import random
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from ..domain import PoliticalGroup
from ..environment import setting_or_env
from .acs import default_extract_path, load_adults, sample_adult
from .names import UniqueNameAssigner


AGREEABLENESS = ("warm and conciliatory", "polite but firm", "blunt")
EXPRESSIVENESS = (
    "short assertions",
    "one concrete example then the point",
    "story-first",
)
CONFLICT_STYLES = ("avoids fights", "pushes back once then lets go", "argues the point")
CERTAINTY = ("often hedges", "states a view then allows doubt", "very sure")


@dataclass(frozen=True, slots=True)
class ProfileConstraints:
    """Experiment-controlled facts that an LLM is not allowed to alter."""

    nationality: str
    ethnicity: str
    gender: str
    age: int
    income: str
    education: str
    region: str
    urbanicity: str
    occupation: str
    household: str
    agreeableness: str
    expressiveness: str
    conflict_style: str
    certainty: str
    political_group: str
    ideology: str
    display_name: str
    generation_seed: int


class ProfileGenerator(Protocol):
    def generate(self, constraints: ProfileConstraints) -> dict[str, Any]: ...


class DemographicSampler:
    """Draws one ACS PUMS adult record, then assigns a unique run-local name.

    ``correlation_strength`` reweights ACS rows toward group-typical age,
    education, ethnicity, region, and urbanicity. It does not split the
    within-row demographic joint. Communication traits are sampled independently.
    """

    def __init__(
        self,
        rng: random.Random,
        correlation_strength: float = 0.5,
        acs_path: str | None = None,
    ):
        if not 0.0 <= correlation_strength <= 1.0:
            raise ValueError("profile correlation_strength must be between 0 and 1")
        self.rng = rng
        self.strength = correlation_strength
        self.adults = load_adults(default_extract_path() if acs_path is None else acs_path)
        self.names = UniqueNameAssigner(rng)

    def sample(self, group: PoliticalGroup) -> ProfileConstraints:
        adult = sample_adult(self.rng, self.adults, group, self.strength)
        display_name = self.names.assign(adult.ethnicity, adult.gender)
        return ProfileConstraints(
            nationality="United States",
            ethnicity=adult.ethnicity,
            gender=adult.gender,
            age=adult.age,
            income=adult.income,
            education=adult.education,
            region=adult.region,
            urbanicity=adult.urbanicity,
            occupation=adult.occupation,
            household=adult.household,
            agreeableness=self.rng.choice(AGREEABLENESS),
            expressiveness=self.rng.choice(EXPRESSIVENESS),
            conflict_style=self.rng.choice(CONFLICT_STYLES),
            certainty=self.rng.choice(CERTAINTY),
            political_group=group.value,
            ideology=group.value.replace("_", " "),
            display_name=display_name,
            generation_seed=self.rng.randrange(0, 2**31),
        )


class TemplateProfileGenerator:
    """Offline generator used for tests and runs that should make no API calls."""

    def generate(self, constraints: ProfileConstraints) -> dict[str, Any]:
        display_name = constraints.display_name
        facts = asdict(constraints)
        facts.update(
            {
                "display_name": display_name,
                "background": (
                    f"{display_name} is a {constraints.age}-year-old {constraints.gender} "
                    f"and {constraints.occupation} in the {constraints.urbanicity} "
                    f"{constraints.region}; {constraints.household}, with "
                    f"{constraints.education} and household income of {constraints.income}."
                ),
                "personality": (
                    f"{constraints.agreeableness}; prefers {constraints.expressiveness}; "
                    f"{constraints.conflict_style}; {constraints.certainty}."
                ),
                "political_outlook": (
                    f"Generally identifies with a {constraints.ideology} political outlook."
                ),
            }
        )
        return facts


PROFILE_SYSTEM_PROMPT = """You create fictional participants for a controlled social-science simulation of US political discussion. The participant must be plausible and internally coherent, but must not be a real or famous person. Treat every supplied constraint as immutable. Demographic attributes can inform the life story, but avoid caricatures, slurs, and deterministic stereotypes. Political outlook should be compatible with the assigned group while allowing nuance. Return exactly one JSON object and no markdown."""


def build_profile_prompt(constraints: ProfileConstraints) -> str:
    locked = json.dumps(asdict(constraints), indent=2, sort_keys=True)
    return f"""Create one synthetic participant using these locked facts:
{locked}

Return a JSON object with exactly these additional string fields:
- background: 2-4 sentences that mention the locked occupation, household, urbanicity, and community. Do not contradict locked facts. Do not change display_name.
- personality: 1-2 sentences of forum voice from the locked communication traits only. Do not restate ideology.
- political_outlook: 2-3 sentences explaining priorities consistent with the assigned ideology, grounded in work or household when natural

Do not repeat or modify the locked fields; they will be merged into the final record by the application."""


class PromptedProfileGenerator:
    """LLM-backed generator independent of any particular API vendor."""

    REQUIRED_FIELDS = (
        "background",
        "personality",
        "political_outlook",
    )

    def __init__(self, complete: Callable[[str, str, int], str]):
        self.complete = complete

    def generate(self, constraints: ProfileConstraints) -> dict[str, Any]:
        raw = self.complete(
            PROFILE_SYSTEM_PROMPT,
            build_profile_prompt(constraints),
            constraints.generation_seed,
        )
        generated = _parse_json_object(raw)
        missing = [field for field in self.REQUIRED_FIELDS if not generated.get(field)]
        if missing:
            raise ValueError(f"profile LLM response is missing fields: {', '.join(missing)}")
        unexpected = set(generated) - set(self.REQUIRED_FIELDS)
        if unexpected:
            raise ValueError(
                "profile LLM response contains unexpected fields: "
                + ", ".join(sorted(unexpected))
            )
        if not all(isinstance(generated[field], str) for field in self.REQUIRED_FIELDS):
            raise ValueError("all generated profile fields must be strings")
        return {**asdict(constraints), **generated}


class OpenAICompatibleCompletion:
    """Small stdlib client for OpenAI-compatible chat-completions endpoints."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.8,
        timeout_seconds: float = 60.0,
        extra_headers: Mapping[str, str] | None = None,
    ):
        if not model:
            raise ValueError("profile_generation.model is required for the LLM backend")
        if not base_url:
            raise ValueError("profile_generation base URL is required for the LLM backend")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("profile_generation.temperature must be between 0 and 2")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.extra_headers = dict(extra_headers or {})

    def __call__(self, system: str, user: str, seed: int) -> str:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ValueError(
                f"environment variable {self.api_key_env} is required for profile generation"
            )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": self.temperature,
                "seed": seed,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"profile generation request failed ({exc.code}): {detail}") from exc
        return str(result["choices"][0]["message"]["content"])


def make_profile_generator(config: Mapping[str, Any] | None) -> ProfileGenerator:
    settings = dict(config or {})
    backend = str(settings.get("backend", "template"))
    if backend == "template":
        return TemplateProfileGenerator()
    if backend in {"openai_compatible", "openrouter"}:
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
        completion = OpenAICompatibleCompletion(
            model=model,
            base_url=base_url,
            api_key_env=str(
                settings.get(
                    "api_key_env",
                    "OPENROUTER_API_KEY" if is_openrouter else "OPENAI_API_KEY",
                )
            ),
            temperature=float(settings.get("temperature", 0.8)),
            timeout_seconds=float(settings.get("timeout_seconds", 60.0)),
            extra_headers=extra_headers,
        )
        return PromptedProfileGenerator(completion)
    raise ValueError(f"unsupported profile_generation backend: {backend}")


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("profile LLM response must be a JSON object")
    return parsed
