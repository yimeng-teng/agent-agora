from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from ..domain import PoliticalGroup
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


def make_profile_generator(config: Mapping[str, Any] | None) -> ProfileGenerator:
    settings = dict(config or {})
    backend = str(settings.get("backend", "template"))
    if backend != "template":
        raise ValueError("profile_generation only supports backend 'template'")
    return TemplateProfileGenerator()
