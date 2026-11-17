from __future__ import annotations

import csv
import gzip
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..domain import PoliticalGroup


ETHNICITIES = (
    "White",
    "Black or African American",
    "Hispanic or Latino",
    "Asian American",
    "Native American",
    "Multiracial",
)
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
EXTRACT_FIELDS = (
    "pwgtp",
    "age",
    "gender",
    "ethnicity",
    "education",
    "income",
    "region",
    "urbanicity",
    "occupation",
    "household",
)

_NORTHEAST = {9, 23, 25, 33, 34, 36, 42, 44}
_MIDWEST = {17, 18, 19, 20, 26, 27, 29, 31, 38, 39, 46, 55}
_SOUTH = {1, 5, 10, 11, 12, 13, 21, 22, 24, 28, 37, 40, 45, 47, 48, 51, 54}
_WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}


@dataclass(frozen=True, slots=True)
class AcsAdult:
    pwgtp: float
    age: int
    gender: str
    ethnicity: str
    education: str
    income: str
    region: str
    urbanicity: str
    occupation: str
    household: str


def default_extract_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "acs_pums_adults.csv.gz"


def load_adults(path: Path | None = None) -> tuple[AcsAdult, ...]:
    extract = Path(path) if path is not None else default_extract_path()
    if not extract.is_file():
        raise FileNotFoundError(
            f"ACS PUMS extract not found: {extract}. "
            "Run `python scripts/prepare_acs_pums.py` after placing 2023 ACS 1-year "
            "PUMS CSV files in a local directory (Census FTP is often blocked)."
        )
    opener = gzip.open if extract.suffix == ".gz" or extract.name.endswith(".csv.gz") else open
    with opener(extract, "rt", encoding="utf-8", newline="") as handle:
        rows = tuple(_adult_from_mapping(row) for row in csv.DictReader(handle))
    if not rows:
        raise ValueError(f"ACS PUMS extract is empty: {extract}")
    return rows


def sample_adult(
    rng: random.Random,
    adults: tuple[AcsAdult, ...],
    group: PoliticalGroup,
    correlation_strength: float,
) -> AcsAdult:
    weights = [
        max(1e-6, adult.pwgtp * _mix_weight(adult, group, correlation_strength))
        for adult in adults
    ]
    return rng.choices(list(adults), weights=weights, k=1)[0]


def recode_person(person: Mapping[str, str], housing: Mapping[str, str] | None) -> AcsAdult | None:
    age = _int(person.get("AGEP"))
    if age is None or age < 18 or age > 84:
        return None
    state = _int(person.get("ST"))
    if state == 72 or state is None:
        return None
    weight = _float(person.get("PWGTP"))
    if weight is None or weight <= 0:
        return None
    education = _education(_int(person.get("SCHL")))
    if education is None:
        return None
    house = housing or {}
    income_value = _float(house.get("HINCP"))
    if income_value is None:
        income_value = _float(person.get("PINCP")) or 0.0
    return AcsAdult(
        pwgtp=weight,
        age=age,
        gender=_gender(_int(person.get("SEX"))),
        ethnicity=_ethnicity(_int(person.get("RAC1P")), _int(person.get("HISP"))),
        education=education,
        income=_income(income_value),
        region=_region(state),
        urbanicity=_urbanicity(_int(house.get("BLD"))),
        occupation=_occupation(
            age,
            _int(person.get("ESR")),
            _int(person.get("SCH")),
            _int(person.get("OCCP")),
        ),
        household=_household(
            age,
            _int(person.get("MAR")),
            _int(house.get("HHT")),
            _int(house.get("HUPAC")),
        ),
    )


def write_extract(path: Path, adults: list[AcsAdult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EXTRACT_FIELDS))
        writer.writeheader()
        for adult in adults:
            writer.writerow(
                {
                    "pwgtp": f"{adult.pwgtp:.4f}",
                    "age": adult.age,
                    "gender": adult.gender,
                    "ethnicity": adult.ethnicity,
                    "education": adult.education,
                    "income": adult.income,
                    "region": adult.region,
                    "urbanicity": adult.urbanicity,
                    "occupation": adult.occupation,
                    "household": adult.household,
                }
            )


def _adult_from_mapping(row: Mapping[str, str]) -> AcsAdult:
    return AcsAdult(
        pwgtp=float(row["pwgtp"]),
        age=int(row["age"]),
        gender=row["gender"],
        ethnicity=row["ethnicity"],
        education=row["education"],
        income=row["income"],
        region=row["region"],
        urbanicity=row["urbanicity"],
        occupation=row["occupation"],
        household=row["household"],
    )


def _mix_weight(adult: AcsAdult, group: PoliticalGroup, strength: float) -> float:
    liberal = group.value.startswith("liberal")
    score = 1.0
    if adult.age < 30:
        score *= 1.35 if liberal else 0.80
    elif adult.age >= 65:
        score *= 0.80 if liberal else 1.30
    if adult.education in {"bachelor's degree", "postgraduate degree"}:
        score *= 1.20 if liberal else 0.90
    elif adult.education == "high school or less":
        score *= 0.85 if liberal else 1.15
    if adult.ethnicity == "White":
        score *= 0.90 if liberal else 1.15
    else:
        score *= 1.15 if liberal else 0.90
    if adult.region in {"Northeast", "West"}:
        score *= 1.15 if liberal else 0.90
    elif adult.region == "South":
        score *= 0.90 if liberal else 1.15
    if adult.urbanicity == "urban":
        score *= 1.20 if liberal else 0.85
    elif adult.urbanicity == "rural":
        score *= 0.85 if liberal else 1.20
    return (1.0 - strength) + strength * score


def _gender(sex: int | None) -> str:
    return "woman" if sex == 2 else "man"


def _ethnicity(rac1p: int | None, hisp: int | None) -> str:
    if hisp not in (None, 1):
        return "Hispanic or Latino"
    return {
        1: "White",
        2: "Black or African American",
        3: "Native American",
        4: "Native American",
        5: "Native American",
        6: "Asian American",
        7: "Asian American",
        8: "Multiracial",
        9: "Multiracial",
    }.get(rac1p or 1, "White")


def _education(schl: int | None) -> str | None:
    if schl is None or schl <= 0:
        return None
    if schl <= 17:
        return "high school or less"
    if schl <= 20:
        return "some college or associate degree"
    if schl == 21:
        return "bachelor's degree"
    return "postgraduate degree"


def _income(value: float) -> str:
    if value < 30_000:
        return "under $30,000"
    if value < 60_000:
        return "$30,000-$59,999"
    if value < 100_000:
        return "$60,000-$99,999"
    if value < 150_000:
        return "$100,000-$149,999"
    return "$150,000 or more"


def _region(state: int) -> str:
    if state in _NORTHEAST:
        return "Northeast"
    if state in _MIDWEST:
        return "Midwest"
    if state in _WEST:
        return "West"
    return "South"


def _urbanicity(bld: int | None) -> str:
    if bld is None:
        return "suburban"
    if bld <= 1:
        return "rural"
    if bld == 2:
        return "suburban"
    if bld == 3:
        return "urban"
    return "urban"


def _occupation(age: int, esr: int | None, sch: int | None, occp: int | None) -> str:
    if sch in {2, 3} and age <= 24:
        return "student"
    if esr == 6 and age >= 62:
        return "retired"
    if esr == 3:
        return "unemployed"
    code = occp or 0
    if code <= 0 or code == 9920:
        return "not in labor force"
    if code <= 440:
        return "manager"
    if code <= 750:
        return "business specialist"
    if code <= 1240:
        return "software or math worker"
    if code <= 1560:
        return "engineer"
    if code <= 1980:
        return "scientist"
    if code <= 2180:
        return "legal worker"
    if code <= 2555:
        return "teacher"
    if code <= 2920:
        return "arts or media worker"
    if code <= 3550:
        return "health practitioner"
    if code <= 3655:
        return "health aide"
    if code <= 3960:
        return "protective service worker"
    if code <= 4160:
        return "food service worker"
    if code <= 4255:
        return "janitor or cleaner"
    if code <= 4655:
        return "personal care worker"
    if code <= 4965:
        return "sales worker"
    if code <= 5940:
        return "office administrator"
    if code <= 6130:
        return "farm worker"
    if code <= 6765:
        return "construction worker"
    if code <= 7640:
        return "repair worker"
    if code <= 8990:
        return "production worker"
    if code <= 9760:
        return "truck or transit worker"
    return "military service member"


def _household(age: int, mar: int | None, hht: int | None, hupac: int | None) -> str:
    children = hupac in {1, 2, 3}
    young_kids = hupac in {1, 3}
    if hht == 1:
        if young_kids:
            return "married with young children"
        if hupac == 2:
            return "married with teenage children"
        return "empty nester" if age >= 50 else "married, no children"
    if hht in {2, 3}:
        return "single parent" if children else "lives with an aging parent"
    if hht in {4, 6}:
        return "empty nester" if age >= 55 else "single renter"
    if hht in {5, 7}:
        return "lives with roommates" if age < 35 else "lives with a partner, no children"
    if mar == 1:
        return "married with young children" if 24 <= age <= 45 else "married, no children"
    if age < 35:
        return "lives with roommates"
    return "single renter"


def _int(value: str | int | None) -> int | None:
    if value is None or value == "" or value == "b":
        return None
    try:
        return int(float(str(value).strip()))
    except ValueError:
        return None


def _float(value: str | float | None) -> float | None:
    if value is None or value == "" or value == "b":
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None
