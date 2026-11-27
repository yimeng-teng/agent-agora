from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from ..domain import PoliticalGroup
from .cces_sampling import (
    CcesRespondent,
    default_cces_path,
    load_pools,
    sample_respondent,
)
from .names import UniqueNameAssigner


AGREEABLENESS = ("warm and conciliatory", "polite but firm", "blunt")
EXPRESSIVENESS = (
    "short assertions",
    "states a reason from their own situation",
    "talks around the point before landing",
)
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
    certainty: str
    political_group: str
    ideology: str
    caseid: str
    ideo5: int
    display_name: str
    generation_seed: int


class ProfileGenerator(Protocol):
    def generate(self, constraints: ProfileConstraints) -> dict[str, Any]: ...


class DemographicSampler:
    """Draws one CCES complete-case respondent, then assigns a unique run-local name."""

    def __init__(
        self,
        rng: random.Random,
        *,
        cces_path: str | None = None,
    ):
        self.rng = rng
        path = Path(cces_path) if cces_path else default_cces_path()
        self.pools = {
            group: list(people) for group, people in load_pools(path).items()
        }
        self.names = UniqueNameAssigner(rng)

    def sample(self, group: PoliticalGroup) -> ProfileConstraints:
        respondent = sample_respondent(self.rng, self.pools, group)
        display_name = self.names.assign(respondent.ethnicity, respondent.gender)
        return _constraints_from_respondent(self.rng, group, respondent, display_name)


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
                    f"{constraints.certainty}."
                ),
                "political_outlook": (
                    "In general, describes own political viewpoint as "
                    f"{constraints.ideology}."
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


def _constraints_from_respondent(
    rng: random.Random,
    group: PoliticalGroup,
    respondent: CcesRespondent,
    display_name: str,
) -> ProfileConstraints:
    return ProfileConstraints(
        nationality="United States",
        ethnicity=respondent.ethnicity,
        gender=respondent.gender,
        age=respondent.age,
        income=respondent.income,
        education=respondent.education,
        region=respondent.region,
        urbanicity=respondent.urbanicity,
        occupation=respondent.occupation,
        household=respondent.household,
        agreeableness=rng.choice(AGREEABLENESS),
        expressiveness=rng.choice(EXPRESSIVENESS),
        certainty=rng.choice(CERTAINTY),
        political_group=group.value,
        ideology=respondent.ideo5_label,
        caseid=respondent.caseid,
        ideo5=respondent.ideo5,
        display_name=display_name,
        generation_seed=rng.randrange(0, 2**31),
    )


def resolve_cces_path(config: Mapping[str, Any] | None) -> str | None:
    settings = dict(config or {})
    if settings.get("acs_path"):
        raise ValueError(
            "profile_generation.acs_path is no longer supported; use cces_path "
            "(default: data/ces25_complete.csv.gz)."
        )
    raw = settings.get("cces_path")
    return str(raw).strip() or None if raw else None