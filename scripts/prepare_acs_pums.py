#!/usr/bin/env python3
"""Build the recoded ACS PUMS adult extract used by profile sampling.

Census FTP is often blocked from datacenter IPs. Download the 2023 ACS 1-year
person/household CSVs in a browser from
https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/
then pass the unzipped folder to --from-dir.

`--fixture` writes a small stand-in extract so tests can run without PUMS files.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.personas.acs import (  # noqa: E402
    AcsAdult,
    default_extract_path,
    recode_person,
    write_extract,
)

HOUSING_PREFIXES = ("psam_h",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="directory of unzipped PUMS CSV/ZIP files")
    parser.add_argument("--output", type=Path, default=default_extract_path())
    parser.add_argument("--max-rows", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="write a small offline extract without Census files (tests only)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.fixture:
        write_extract(args.output, _fixture_adults())
        print(f"wrote fixture extract: {args.output}")
        return 0
    if args.from_dir is None:
        print("provide --from-dir PATH or --fixture", file=sys.stderr)
        return 2
    housing = _load_housing(args.from_dir)
    adults = _load_persons(args.from_dir, housing)
    if not adults:
        print(f"no recoded adults in {args.from_dir}", file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    if len(adults) > args.max_rows:
        weights = [row.pwgtp for row in adults]
        adults = rng.choices(adults, weights=weights, k=args.max_rows)
    write_extract(args.output, adults)
    print(f"wrote {len(adults)} recoded adults to {args.output}")
    return 0


def _load_housing(root: Path) -> dict[str, dict[str, str]]:
    housing: dict[str, dict[str, str]] = {}
    wanted = {"SERIALNO", "HINCP", "HHT", "BLD", "HUPAC"}
    for path in _iter_tables(root, housing=True):
        with path.open("r", encoding="utf-8", newline="", errors="replace") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                serial = row.get("SERIALNO")
                if serial:
                    housing[serial] = {key: row.get(key, "") for key in wanted}
    return housing


def _load_persons(root: Path, housing: dict[str, dict[str, str]]) -> list[AcsAdult]:
    adults: list[AcsAdult] = []
    for path in _iter_tables(root, housing=False):
        with path.open("r", encoding="utf-8", newline="", errors="replace") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                recoded = recode_person(row, housing.get(row.get("SERIALNO", "")))
                if recoded is not None:
                    adults.append(recoded)
    return adults


def _iter_tables(root: Path, *, housing: bool) -> list[Path]:
    extracted: list[Path] = []
    prefixes = HOUSING_PREFIXES if housing else ("psam_p",)
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    name = Path(info.filename).name.lower()
                    if name.endswith(".csv") and name.startswith(prefixes):
                        target = root / Path(info.filename).name
                        if not target.exists():
                            target.write_bytes(archive.read(info))
                        extracted.append(target)
        elif path.suffix.lower() == ".csv" and path.name.lower().startswith(prefixes):
            extracted.append(path)
    return extracted


def _fixture_adults() -> list[AcsAdult]:
    occupations = (
        "teacher",
        "nurse",
        "manager",
        "construction worker",
        "software or math worker",
        "truck or transit worker",
        "office administrator",
        "retired",
        "student",
        "sales worker",
    )
    households = (
        "single renter",
        "lives with roommates",
        "married, no children",
        "married with young children",
        "married with teenage children",
        "single parent",
        "empty nester",
        "lives with an aging parent",
    )
    urban = ("urban", "suburban", "rural")
    rows: list[AcsAdult] = []
    age = 18
    for ethnicity in (
        "White",
        "Black or African American",
        "Hispanic or Latino",
        "Asian American",
        "Native American",
        "Multiracial",
    ):
        for education_i, education in enumerate(
            (
                "high school or less",
                "some college or associate degree",
                "bachelor's degree",
                "postgraduate degree",
            )
        ):
            for region in ("Northeast", "Midwest", "South", "West"):
                for gender in ("woman", "man"):
                    income_i = min(education_i + (1 if age >= 40 else 0), 4)
                    rows.append(
                        AcsAdult(
                            pwgtp=float(10 + (age % 7)),
                            age=min(84, max(18, age)),
                            gender=gender,
                            ethnicity=ethnicity,
                            education=education,
                            income=(
                                "under $30,000",
                                "$30,000-$59,999",
                                "$60,000-$99,999",
                                "$100,000-$149,999",
                                "$150,000 or more",
                            )[income_i],
                            region=region,
                            urbanicity=urban[age % 3],
                            occupation=occupations[age % len(occupations)],
                            household=households[age % len(households)],
                        )
                    )
                    age = 18 + (age + 3) % 67
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
