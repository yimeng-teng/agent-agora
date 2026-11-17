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
URBANICITIES = ("urban", "suburban", "rural")
AGREEABLENESS = ("warm and conciliatory", "polite but firm", "blunt")
EXPRESSIVENESS = (
    "short assertions",
    "one concrete example then the point",
    "story-first",
)
CONFLICT_STYLES = ("avoids fights", "pushes back once then lets go", "argues the point")
CERTAINTY = ("often hedges", "states a view then allows doubt", "very sure")
# label, min/max education index, min/max income index, min/max age
OCCUPATIONS = (
    ("cashier", 0, 1, 0, 1, 18, 70),
    ("home health aide", 0, 1, 0, 1, 20, 70),
    ("warehouse worker", 0, 1, 0, 1, 18, 60),
    ("truck driver", 0, 1, 1, 2, 23, 65),
    ("office administrator", 1, 2, 1, 2, 22, 65),
    ("restaurant manager", 1, 2, 1, 3, 24, 60),
    ("retail store manager", 1, 2, 1, 2, 25, 60),
    ("electrician", 1, 2, 2, 3, 22, 65),
    ("construction supervisor", 0, 2, 2, 3, 28, 65),
    ("nurse", 1, 3, 2, 3, 23, 65),
    ("public school teacher", 2, 3, 1, 3, 23, 65),
    ("social worker", 2, 3, 1, 2, 24, 65),
    ("accountant", 2, 3, 2, 4, 24, 65),
    ("software developer", 2, 3, 3, 4, 22, 60),
    ("small-business owner", 1, 3, 2, 4, 28, 70),
    ("physician assistant", 3, 3, 3, 4, 26, 65),
    ("college student / part-time barista", 0, 2, 0, 1, 18, 29),
    ("retired postal worker", 0, 2, 1, 2, 62, 84),
)
# label, min age, max age
HOUSEHOLDS = (
    ("single renter", 18, 40),
    ("lives with roommates", 18, 34),
    ("lives with a partner, no children", 22, 55),
    ("married, no children", 25, 70),
    ("married with young children", 24, 45),
    ("married with teenage children", 35, 58),
    ("single parent", 22, 50),
    ("empty nester", 50, 84),
    ("lives with an aging parent", 30, 64),
)
_LIBERAL_HOUSEHOLDS = {
    "single renter",
    "lives with roommates",
    "lives with a partner, no children",
}
_CONSERVATIVE_HOUSEHOLDS = {
    "married, no children",
    "married with young children",
    "married with teenage children",
    "empty nester",
}
FIRST_NAMES = {
    "woman": ("Maya", "Priya", "Elena", "Keisha", "Hannah", "Sofia", "Lauren", "Mei"),
    "man": ("Owen", "Marcus", "Diego", "Nathan", "Jamal", "Wei", "Patrick", "Luis"),
    "non-binary": ("Riley", "Jordan", "Avery", "Cameron", "Quinn", "Reese"),
}
LAST_NAMES = (
    "Reed",
    "Nguyen",
    "Patel",
    "Garcia",
    "Brooks",
    "Walsh",
    "Kim",
    "Hassan",
    "Okafor",
    "Bennett",
)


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
        age = self.rng.randint(low, high)
        education = self._sample(
            EDUCATION_LEVELS,
            (0.34, 0.28, 0.23, 0.15),
            {
                "liberal": (0.26, 0.25, 0.29, 0.20),
                "conservative": (0.38, 0.32, 0.20, 0.10),
            }[self._side(group)],
        )
        income = self._sample(
            INCOME_BRACKETS,
            (0.22, 0.24, 0.23, 0.17, 0.14),
            {
                "liberal": (0.24, 0.23, 0.21, 0.17, 0.15),
                "conservative": (0.19, 0.24, 0.25, 0.18, 0.14),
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
            age=age,
            income=income,
            education=education,
            region=self._sample(
                REGIONS,
                (0.17, 0.21, 0.38, 0.24),
                {
                    "liberal": (0.21, 0.19, 0.30, 0.30),
                    "conservative": (0.13, 0.24, 0.48, 0.15),
                }[self._side(group)],
            ),
            urbanicity=self._sample(
                URBANICITIES,
                (0.31, 0.55, 0.14),
                {
                    "liberal": (0.42, 0.48, 0.10),
                    "conservative": (0.20, 0.58, 0.22),
                }[self._side(group)],
            ),
            occupation=self._sample_occupation(education, income, age),
            household=self._sample_household(group, age),
            agreeableness=self.rng.choice(AGREEABLENESS),
            expressiveness=self.rng.choice(EXPRESSIVENESS),
            conflict_style=self.rng.choice(CONFLICT_STYLES),
            certainty=self.rng.choice(CERTAINTY),
            political_group=group.value,
            ideology=group.value.replace("_", " "),
            generation_seed=self.rng.randrange(0, 2**31),
        )

    def _sample_occupation(self, education: str, income: str, age: int) -> str:
        edu = EDUCATION_LEVELS.index(education)
        inc = INCOME_BRACKETS.index(income)
        matched = [
            label
            for label, min_edu, max_edu, min_inc, max_inc, min_age, max_age in OCCUPATIONS
            if min_edu <= edu <= max_edu
            and min_inc <= inc <= max_inc
            and min_age <= age <= max_age
        ]
        if not matched:
            matched = [
                label
                for label, min_edu, max_edu, _min_inc, _max_inc, min_age, max_age in OCCUPATIONS
                if min_edu <= edu <= max_edu and min_age <= age <= max_age
            ]
        if not matched:
            matched = [
                label
                for label, _min_edu, _max_edu, _min_inc, _max_inc, min_age, max_age in OCCUPATIONS
                if min_age <= age <= max_age
            ]
        return self.rng.choice(matched)

    def _sample_household(self, group: PoliticalGroup, age: int) -> str:
        rows = [row for row in HOUSEHOLDS if row[1] <= age <= row[2]] or list(HOUSEHOLDS)
        labels = tuple(row[0] for row in rows)
        lean = (
            _LIBERAL_HOUSEHOLDS
            if self._side(group) == "liberal"
            else _CONSERVATIVE_HOUSEHOLDS
        )
        baseline = tuple(1.0 for _ in labels)
        associated = tuple(1.25 if label in lean else 0.85 for label in labels)
        return self._sample(labels, baseline, associated)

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
        rng = random.Random(constraints.generation_seed)
        first = rng.choice(FIRST_NAMES[constraints.gender])
        last = rng.choice(LAST_NAMES)
        display_name = f"{first} {last}"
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
- display_name: a fictional ordinary US name
- background: 2-4 sentences that mention the locked occupation, household, urbanicity, and community. Do not contradict locked facts.
- personality: 1-2 sentences of forum voice from the locked communication traits only. Do not restate ideology.
- political_outlook: 2-3 sentences explaining priorities consistent with the assigned ideology, grounded in work or household when natural

Do not repeat or modify the locked fields; they will be merged into the final record by the application."""


class PromptedProfileGenerator:
    """LLM-backed generator independent of any particular API vendor."""

    REQUIRED_FIELDS = (
        "display_name",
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
