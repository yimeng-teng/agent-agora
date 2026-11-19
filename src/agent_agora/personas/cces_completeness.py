from __future__ import annotations

import csv
import gzip
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

# 2024 Common Content (CES guide / cumulative naming). Occupation detail is absent;
# `employ` is the employment-status field used for profiles.
CCES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "birthyr",
    "gender4",
    "race",
    "educ",
    "faminc",
    "urbancity",
    "marstat",
    "has_child",
    "employ",
    "pid7",
    "ideo5",
)

# Logical field name -> acceptable column names across CES releases.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "faminc": ("faminc", "faminc_new"),
    "has_child": ("has_child", "child18"),
}

WEIGHT_COLUMN_CANDIDATES = (
    "weight",
    "weight_vv",
    "censusweight",
    "commonweightvv",
    "commonweight",
)

CASEID_COLUMN = "caseid"

# Shared refusal / skip codes. Do not put 7–9 here: pid7=7 is Strong Republican,
# employ=7 is retired, faminc=8–9 are valid income brackets.
INVALID_NUMERIC = frozenset({-9, -8, -7, 97, 98, 99})

# Complete-case validity by CES item. ideo5=6 and pid7=8 are "not sure".
REQUIRED_VALID: dict[str, frozenset[int]] = {
    "birthyr": frozenset(range(1920, 2008)),
    "gender4": frozenset({1, 2, 3, 4}),
    "race": frozenset(range(1, 9)),
    "educ": frozenset(range(1, 7)),
    "faminc": frozenset(range(1, 17)),
    "urbancity": frozenset({1, 2, 3, 4, 5}),
    "marstat": frozenset({1, 2, 3, 4, 5, 6}),
    "has_child": frozenset({1, 2}),
    "employ": frozenset(range(1, 9)),
    "pid7": frozenset({1, 2, 3, 4, 5, 6, 7}),
    "ideo5": frozenset({1, 2, 3, 4, 5}),
}


@dataclass(frozen=True, slots=True)
class FieldRule:
    key: str
    column: str
    labels: dict[str, str]


PROFILE_FIELDS: tuple[FieldRule, ...] = (
    FieldRule("gender", "gender4", {"1": "man", "2": "woman", "3": "non-binary", "4": "other"}),
    FieldRule(
        "partisanship",
        "pid7",
        {
            "1": "strong_dem",
            "2": "weak_dem",
            "3": "lean_dem",
            "4": "independent",
            "5": "lean_rep",
            "6": "weak_rep",
            "7": "strong_rep",
        },
    ),
    FieldRule(
        "ideology",
        "ideo5",
        {
            "1": "very_liberal",
            "2": "liberal",
            "3": "moderate",
            "4": "conservative",
            "5": "very_conservative",
        },
    ),
    FieldRule(
        "race",
        "race",
        {
            "1": "white",
            "2": "black",
            "3": "hispanic",
            "4": "asian",
            "5": "native",
            "6": "mixed",
            "7": "other",
            "8": "middle_eastern",
        },
    ),
)


def parse_numeric(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip().strip('"')
    if not text or text.lower() in {"na", "nan", "none", "null", "b", "__na__"}:
        return None
    if text.startswith("__") and text.endswith("__"):
        return None
    try:
        value = int(float(text))
    except ValueError:
        return None
    if value in INVALID_NUMERIC:
        return None
    return value


def normalize_caseid(raw: str | None, index: int = 0) -> str:
    text = str(raw or "").strip()
    if not text:
        return f"row_{index}"
    try:
        value = float(text)
        if value.is_integer():
            return str(int(value))
    except ValueError:
        pass
    return text


def parse_required(column: str, raw: str | None) -> int | None:
    value = parse_numeric(raw)
    if value is None:
        return None
    allowed = REQUIRED_VALID.get(column)
    if allowed is not None and value not in allowed:
        return None
    return value


def is_complete_row(
    row: Mapping[str, str],
    resolved: Mapping[str, str],
    required: tuple[str, ...] = CCES_REQUIRED_COLUMNS,
) -> bool:
    return all(
        parse_required(column, row.get(resolved[column])) is not None
        for column in required
    )


def detect_delimiter(path: Path) -> str:
    if path.suffix.lower() in {".tab", ".tsv"}:
        return "\t"
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        sample = handle.readline()
    return "\t" if sample.count("\t") > sample.count(",") else ","


def resolve_required_columns(
    headers: list[str],
    required: tuple[str, ...] = CCES_REQUIRED_COLUMNS,
) -> dict[str, str]:
    header_set = set(headers)
    resolved: dict[str, str] = {}
    for logical in required:
        candidates = COLUMN_ALIASES.get(logical, (logical,))
        match = next((name for name in candidates if name in header_set), None)
        if match is None:
            raise ValueError(
                f"CCES file is missing a column for `{logical}` "
                f"(tried {', '.join(candidates)})"
            )
        resolved[logical] = match
    return resolved


def find_weight_column(headers: list[str]) -> str | None:
    lowered = {name.lower(): name for name in headers}
    for candidate in WEIGHT_COLUMN_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]
    return None


def label_value(rule: FieldRule, row: Mapping[str, str]) -> str | None:
    value = parse_numeric(row.get(rule.column))
    if value is None:
        return None
    return rule.labels.get(str(value), f"code_{value}")


@dataclass
class Distribution:
    counts: Counter[str] = field(default_factory=Counter)
    weight_total: float = 0.0

    def add(self, label: str, weight: float = 1.0) -> None:
        self.counts[label] += 1
        self.weight_total += weight

    def pct(self, label: str) -> float:
        if self.weight_total <= 0:
            return 0.0
        return 100.0 * self.counts[label] / self.weight_total


@dataclass
class CompletenessReport:
    total_rows: int
    complete_rows: int
    missing_by_column: dict[str, int]
    weight_column: str | None
    all_distributions: dict[str, Distribution]
    complete_distributions: dict[str, Distribution]

    @property
    def complete_share(self) -> float:
        if self.total_rows == 0:
            return 0.0
        return self.complete_rows / self.total_rows


def write_complete_rows(
    source: Path,
    destination: Path,
    *,
    required: tuple[str, ...] = CCES_REQUIRED_COLUMNS,
) -> tuple[int, int]:
    """Write only complete-case rows to a CSV or `.csv.gz` file."""
    written = 0
    total = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(destination).endswith(".gz") else open
    mode = "wt" if str(destination).endswith(".gz") else "w"
    delimiter = detect_delimiter(source)
    with source.open("r", encoding="utf-8", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"no header row in {source}")
        headers = list(reader.fieldnames)
        resolved = resolve_required_columns(headers, required)
        weight_column = find_weight_column(headers)
        include_caseid = CASEID_COLUMN in headers
        out_fields = ([CASEID_COLUMN] if include_caseid else []) + list(required)
        if weight_column:
            out_fields.append("weight")
        with opener(destination, mode, encoding="utf-8", newline="") as out_handle:
            writer = csv.DictWriter(out_handle, fieldnames=out_fields, extrasaction="ignore")
            writer.writeheader()
            for index, row in enumerate(reader):
                total += 1
                if not is_complete_row(row, resolved, required):
                    continue
                payload = {
                    logical: row.get(physical, "") for logical, physical in resolved.items()
                }
                if include_caseid:
                    payload[CASEID_COLUMN] = normalize_caseid(
                        row.get(CASEID_COLUMN), index
                    )
                if weight_column:
                    payload["weight"] = row.get(weight_column, "")
                writer.writerow(payload)
                written += 1
    return total, written


def analyze_csv(
    path: Path,
    *,
    required: tuple[str, ...] = CCES_REQUIRED_COLUMNS,
) -> CompletenessReport:
    missing_by_column = dict.fromkeys(required, 0)
    total = 0
    complete = 0
    weight_column: str | None = None
    all_dists = {rule.key: Distribution() for rule in PROFILE_FIELDS}
    complete_dists = {rule.key: Distribution() for rule in PROFILE_FIELDS}

    delimiter = detect_delimiter(path)
    with path.open("r", encoding="utf-8", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"no header row in {path}")
        headers = list(reader.fieldnames)
        resolved = resolve_required_columns(headers, required)
        weight_column = find_weight_column(headers)

        for row in reader:
            total += 1
            weight = 1.0
            if weight_column:
                raw_w = row.get(weight_column, "")
                try:
                    weight = float(raw_w) if raw_w not in ("", None) else 0.0
                except ValueError:
                    weight = 0.0
            for column in required:
                if parse_required(column, row.get(resolved[column])) is None:
                    missing_by_column[column] += 1
            row_complete = is_complete_row(row, resolved, required)
            if row_complete:
                complete += 1
            target_all = all_dists
            target_complete = complete_dists if row_complete else None
            for rule in PROFILE_FIELDS:
                label = label_value(rule, row)
                if label is None:
                    continue
                target_all[rule.key].add(label, weight)
                if target_complete is not None:
                    target_complete[rule.key].add(label, weight)

    return CompletenessReport(
        total_rows=total,
        complete_rows=complete,
        missing_by_column=missing_by_column,
        weight_column=weight_column,
        all_distributions=all_dists,
        complete_distributions=complete_dists,
    )


def imbalance_summary(report: CompletenessReport) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in report.all_distributions:
        all_labels = set(report.all_distributions[key].counts) | set(
            report.complete_distributions[key].counts
        )
        max_gap = 0.0
        worst_label = ""
        for label in sorted(all_labels):
            gap = abs(
                report.all_distributions[key].pct(label)
                - report.complete_distributions[key].pct(label)
            )
            if gap > max_gap:
                max_gap = gap
                worst_label = label
        rows.append(
            {
                "field": key,
                "max_pct_point_gap": round(max_gap, 2),
                "largest_shift_at": worst_label,
            }
        )
    return rows


def format_markdown_report(report: CompletenessReport, *, source: Path) -> str:
    lines = [
        "# CCES completeness report",
        "",
        f"- Source: `{source}`",
        f"- Total rows: **{report.total_rows:,}**",
        f"- Complete rows (all required fields valid): **{report.complete_rows:,}**",
        f"- Complete share: **{report.complete_share * 100:.2f}%**",
        f"- Weight column: `{report.weight_column or 'none (using unweighted counts)'}`",
        "",
        "## Required fields",
        "",
        "| Column | Missing rows | Missing % |",
        "|---|---:|---:|",
    ]
    for column in CCES_REQUIRED_COLUMNS:
        missing = report.missing_by_column[column]
        pct = 100.0 * missing / report.total_rows if report.total_rows else 0
        lines.append(f"| `{column}` | {missing:,} | {pct:.2f}% |")

    lines.extend(["", "## Balance check (weighted %)", ""])
    lines.append(
        "If complete-case filtering drops a group, its share among complete rows "
        "will diverge from the full sample."
    )
    lines.append("")
    for rule in PROFILE_FIELDS:
        lines.append(f"### {rule.key}")
        lines.append("")
        lines.append("| Label | All sample % | Complete only % | Δ pp |")
        lines.append("|---|---:|---:|---:|")
        labels = set(report.all_distributions[rule.key].counts) | set(
            report.complete_distributions[rule.key].counts
        )
        for label in sorted(labels):
            all_pct = report.all_distributions[rule.key].pct(label)
            complete_pct = report.complete_distributions[rule.key].pct(label)
            delta = complete_pct - all_pct
            lines.append(f"| {label} | {all_pct:.2f} | {complete_pct:.2f} | {delta:+.2f} |")
        lines.append("")

    lines.append("## Imbalance summary (max absolute % point shift)")
    lines.append("")
    lines.append("| Field | Max Δ pp | Largest shift at |")
    lines.append("|---|---:|---|")
    for row in imbalance_summary(report):
        lines.append(
            f"| {row['field']} | {row['max_pct_point_gap']:.2f} | {row['largest_shift_at']} |"
        )
    lines.append("")
    return "\n".join(lines)



