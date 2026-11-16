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


ETHNICITIES = (
    "White",
    "Black or African American",
    "Hispanic or Latino",
    "Asian American",
    "Native American",
    "Multiracial",
)
GENDERS = ("woman", "man", "non-binary")
EDUCATION_LEVELS = (
    "high school or less",
    "some college or associate degree",
    "bachelor's degree",
    "postgraduate degree",
)
INCOME_BRACKETS = (
    "under $30,000",
    "$30,000-$59,999",
    "$60,000-$99,999",
    "$100,000-$149,999",
    "$150,000 or more",
)
REGIONS = ("Northeast", "Midwest", "South", "West")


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
    political_group: str
    ideology: str
    generation_seed: int


class ProfileGenerator(Protocol):
    def generate(self, constraints: ProfileConstraints) -> dict[str, Any]: ...


class DemographicSampler:
    """Samples auditable demographics with optional ideology correlations.

    ``correlation_strength`` blends a common US-oriented baseline with a
    political-group-specific distribution. A value of 0 makes attributes
    independent of political group; 1 uses all of the configured association.
    The defaults are deliberately mild and are experimental assumptions, not a
    claim that every real person in a category behaves the same way.
    """

    def __init__(self, rng: random.Random, correlation_strength: float = 0.5):
        if not 0.0 <= correlation_strength <= 1.0:
            raise ValueError("profile correlation_strength must be between 0 and 1")
        self.rng = rng
        self.strength = correlation_strength

    def sample(self, group: PoliticalGroup) -> ProfileConstraints:
        age_band = self._sample(
            ("18-29", "30-44", "45-64", "65-84"),
            (0.20, 0.25, 0.34, 0.21),
            {
                "liberal": (0.29, 0.29, 0.28, 0.14),
                "conservative": (0.13, 0.20, 0.39, 0.28),
            }[self._side(group)],
        )
        low, high = (int(value) for value in age_band.split("-"))
        education = self._sample(
            EDUCATION_LEVELS,
            (0.34, 0.28, 0.23, 0.15),
            {
                "liberal": (0.26, 0.25, 0.29, 0.20),
                "conservative": (0.38, 0.32, 0.20, 0.10),
            }[self._side(group)],
        )
        return ProfileConstraints(
            nationality="United States",
            ethnicity=self._sample(
                ETHNICITIES,
                (0.58, 0.12, 0.19, 0.07, 0.01, 0.03),
                {
                    "liberal": (0.47, 0.16, 0.22, 0.10, 0.01, 0.04),
                    "conservative": (0.70, 0.08, 0.15, 0.04, 0.01, 0.02),
                }[self._side(group)],
            ),
            gender=self._sample(
                GENDERS,
                (0.505, 0.485, 0.01),
                {
                    "liberal": (0.56, 0.42, 0.02),
                    "conservative": (0.46, 0.535, 0.005),
                }[self._side(group)],
            ),
            age=self.rng.randint(low, high),
            income=self._sample(
                INCOME_BRACKETS,
                (0.22, 0.24, 0.23, 0.17, 0.14),
                {
                    "liberal": (0.24, 0.23, 0.21, 0.17, 0.15),
                    "conservative": (0.19, 0.24, 0.25, 0.18, 0.14),
                }[self._side(group)],
            ),
            education=education,
            region=self._sample(
                REGIONS,
                (0.17, 0.21, 0.38, 0.24),
                {
                    "liberal": (0.21, 0.19, 0.30, 0.30),
                    "conservative": (0.13, 0.24, 0.48, 0.15),
                }[self._side(group)],
            ),
            political_group=group.value,
            ideology=group.value.replace("_", " "),
            generation_seed=self.rng.randrange(0, 2**31),
        )

    def _sample(
        self,
        values: tuple[str, ...],
        baseline: tuple[float, ...],
        associated: tuple[float, ...],
    ) -> str:
        weights = [
            (1.0 - self.strength) * base + self.strength * conditional
            for base, conditional in zip(baseline, associated, strict=True)
        ]
        return self.rng.choices(values, weights=weights, k=1)[0]

    @staticmethod
    def _side(group: PoliticalGroup) -> str:
        return "liberal" if group.value.startswith("liberal") else "conservative"


class TemplateProfileGenerator:
    """Offline generator used for tests and runs that should make no API calls."""

    def generate(self, constraints: ProfileConstraints) -> dict[str, Any]:
        facts = asdict(constraints)
        facts.update(
            {
                "display_name": f"Participant {constraints.generation_seed:08x}"[-20:],
                "occupation": "not specified",
                "background": (
                    f"A {constraints.age}-year-old {constraints.gender} from the "
                    f"{constraints.region}, with {constraints.education} and an annual "
                    f"household income of {constraints.income}."
                ),
                "personality": "Thoughtful, conversational, and willing to explain disagreements.",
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
- display_name: a fictional ordinary US name
- occupation: plausible given age, education, income, and region
- background: 2-4 sentences about household, work, community, and lived experience
- personality: 1-2 sentences describing communication style and temperament
- political_outlook: 2-3 sentences explaining priorities consistent with the assigned ideology

Do not repeat or modify the locked fields; they will be merged into the final record by the application."""


class PromptedProfileGenerator:
    """LLM-backed generator independent of any particular API vendor."""

    REQUIRED_FIELDS = (
        "display_name",
        "occupation",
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
