from __future__ import annotations

import csv
import gzip
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..domain import PoliticalGroup
from .cces_completeness import parse_numeric

SURVEY_YEAR = 2025

GROUP_IDEO5: dict[PoliticalGroup, int] = {
    PoliticalGroup.LIBERAL_EXTREME: 1,
    PoliticalGroup.LIBERAL_MODERATE: 2,
    PoliticalGroup.CONSERVATIVE_MODERATE: 4,
    PoliticalGroup.CONSERVATIVE_EXTREME: 5,
}

IDEO5_BY_GROUP = {ideo: group for group, ideo in GROUP_IDEO5.items()}

_WEIGHT_KEYS = ("weight", "weight_vv", "censusweight", "commonweightvv", "commonweight")


@dataclass(frozen=True, slots=True)
class CcesRespondent:
    weight: float
    age: int
    gender: str
    ethnicity: str
    education: str
    income: str
    region: str
    urbanicity: str
    occupation: str
    household: str


def default_cces_path() -> Path:
    # agent-agora/data/ces25_complete.csv.gz (project root = parents[3] from this file)
    return Path(__file__).resolve().parents[3] / "data" / "ces25_complete.csv.gz"


def load_pools(path: Path | None = None) -> dict[PoliticalGroup, tuple[CcesRespondent, ...]]:
    extract = Path(path) if path is not None else default_cces_path()
    if not extract.is_file():
        raise FileNotFoundError(
            f"CCES complete subset not found: {extract}. "
            "Build it with `python scripts/analyze_cces_completeness.py "
            "--input data/CES25_Common.tab --write-complete data/ces25_complete.csv.gz` "
            "(see dev/05_ces25_processing.md)."
        )
    opener = gzip.open if str(extract).endswith(".gz") else open
    buckets: dict[PoliticalGroup, list[CcesRespondent]] = {group: [] for group in GROUP_IDEO5}
    with opener(extract, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            person = _respondent_from_row(row)
            if person is None:
                continue
            ideo = parse_numeric(row.get("ideo5"))
            if ideo is None:
                continue
            group = IDEO5_BY_GROUP.get(ideo)
            if group is None:
                continue
            buckets[group].append(person)
    pools = {group: tuple(rows) for group, rows in buckets.items()}
    empty = [group.value for group, rows in pools.items() if not rows]
    if empty:
        raise ValueError(f"CCES extract has no rows for groups: {', '.join(empty)}")
    return pools


def sample_respondent(
    rng: random.Random,
    pools: Mapping[PoliticalGroup, tuple[CcesRespondent, ...]],
    group: PoliticalGroup,
) -> CcesRespondent:
    pool = pools[group]
    weights = [max(1e-6, person.weight) for person in pool]
    return rng.choices(list(pool), weights=weights, k=1)[0]


def _respondent_from_row(row: Mapping[str, str]) -> CcesRespondent | None:
    birthyr = parse_numeric(row.get("birthyr"))
    if birthyr is None or birthyr < 1920 or birthyr > 2007:
        return None
    age = SURVEY_YEAR - birthyr
    if age < 18:
        return None
    weight = _row_weight(row)
    if weight <= 0:
        return None
    gender = _gender(parse_numeric(row.get("gender4")))
    ethnicity = _ethnicity(parse_numeric(row.get("race")))
    education = _education(parse_numeric(row.get("educ")))
    if education is None:
        return None
    income = _income(parse_numeric(row.get("faminc")))
    if income is None:
        return None
    return CcesRespondent(
        weight=weight,
        age=age,
        gender=gender,
        ethnicity=ethnicity,
        education=education,
        income=income,
        region="U.S. (CCES national sample)",
        urbanicity=_urbanicity(parse_numeric(row.get("urbancity"))),
        occupation=_occupation(parse_numeric(row.get("employ")), age),
        household=_household(
            age,
            parse_numeric(row.get("marstat")),
            parse_numeric(row.get("has_child")),
        ),
    )


def _row_weight(row: Mapping[str, str]) -> float:
    for key in _WEIGHT_KEYS:
        raw = row.get(key)
        if raw in (None, ""):
            continue
        try:
            value = float(str(raw).strip())
        except ValueError:
            continue
        if value > 0:
            return value
    return 1.0


def _gender(code: int | None) -> str:
    if code == 2:
        return "woman"
    if code in {3, 4}:
        return "non-binary"
    return "man"


def _ethnicity(race: int | None) -> str:
    return {
        1: "White",
        2: "Black or African American",
        3: "Hispanic or Latino",
        4: "Asian American",
        5: "Native American",
        6: "Multiracial",
        7: "Multiracial",
        8: "Asian American",
    }.get(race or 1, "White")


def _education(educ: int | None) -> str | None:
    if educ is None or educ <= 0:
        return None
    if educ <= 2:
        return "high school or less"
    if educ <= 4:
        return "some college or associate degree"
    if educ == 5:
        return "bachelor's degree"
    return "postgraduate degree"


def _income(faminc: int | None) -> str | None:
    if faminc is None or faminc <= 0:
        return None
    # CCES 2024/25 family income brackets (approximate dollar mapping).
    brackets = (
        (2, "under $30,000"),
        (4, "$30,000-$59,999"),
        (7, "$60,000-$99,999"),
        (10, "$100,000-$149,999"),
        (99, "$150,000 or more"),
    )
    for upper, label in brackets:
        if faminc <= upper:
            return label
    return "$150,000 or more"


def _urbanicity(code: int | None) -> str:
    if code == 1:
        return "rural"
    if code == 3:
        return "urban"
    return "suburban"


def _occupation(employ: int | None, age: int) -> str:
    return {
        1: "full-time worker",
        2: "part-time worker",
        3: "temporary worker",
        4: "unemployed",
        5: "homemaker",
        6: "student",
        7: "retired",
        8: "not in labor force",
    }.get(employ or 0, "not in labor force" if age >= 62 else "worker")


def _household(age: int, marstat: int | None, has_child: int | None) -> str:
    children = has_child == 1
    if marstat == 1:
        if children:
            return "married with children" if age <= 55 else "married with adult children"
        return "married, no children"
    if marstat in {2, 3, 4}:
        return "single parent" if children else "single renter"
    if marstat == 5:
        return "lives with a partner" + (" and children" if children else ", no children")
    if age < 30:
        return "lives with roommates"
    return "single renter"