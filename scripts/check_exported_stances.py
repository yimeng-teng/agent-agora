#!/usr/bin/env python3
"""Generate six-issue stance statements from exported profiles and score them with LaBSE."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.domain import TOPICS, Agent, PoliticalGroup, get_topics
from agent_agora.environment import load_env_file
from agent_agora.llm import make_discussion_model
from agent_agora.measurement import make_stance_scorer

DEFAULT_CACHE_DIR = PROJECT_ROOT / "models" / "sentence-transformers"
DEFAULT_LABSE = {
    "backend": "labse",
    "model": "sentence-transformers/LaBSE",
    "device": "cpu",
    "cache_dir": str(DEFAULT_CACHE_DIR),
    "revision": "836121a0533e5664b21c7aacc5d22951f2b8b25b",
    "local_files_only": True,
}
CSV_FIELDS = ["id", "caseid", "group", "ideo5", "issue", "labse", "statement"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="export_profiles JSON")
    parser.add_argument(
        "--issues",
        nargs="+",
        default=list(TOPICS),
        help="issue slugs (default: all six topics)",
    )
    parser.add_argument(
        "--backend",
        choices=["deterministic", "openrouter"],
        default="openrouter",
        help="statement generator (default: openrouter)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="LLM sampling temperature (default: 0.7)",
    )
    parser.add_argument("--output", type=Path, help="write scored statements JSON")
    parser.add_argument("--output-csv", type=Path, help="write scored statements CSV")
    parser.add_argument(
        "--labse-cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="sentence-transformers cache (default: models/sentence-transformers)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="allow LaBSE download if weights are missing",
    )
    parser.add_argument(
        "--require-group-median",
        action="store_true",
        help="fail if a group's median LaBSE sign disagrees with ideo5",
    )
    return parser.parse_args()


def _agent_from_entry(entry: dict) -> Agent:
    profile = dict(entry.get("profile") or {})
    raw_group = entry.get("group") or profile.get("political_group")
    return Agent(
        id=str(entry["id"]),
        username=str(entry.get("username") or entry["id"]),
        group=PoliticalGroup(str(raw_group)),
        profile=profile,
        stances={},
    )


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _write_outputs(args: argparse.Namespace, rows: list[dict], topics) -> None:
    """Atomically persist the current checkpoint after every completed stance."""
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "input": str(args.input),
                    "backend": args.backend,
                    "issues": [topic.slug for topic in topics],
                    "rows": rows,
                },
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )
        temporary.replace(args.output)
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output_csv.with_suffix(args.output_csv.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
        temporary.replace(args.output_csv)


def _load_checkpoint(path: Path | None, expected: list[tuple[str, str]]) -> list[dict]:
    """Load only the complete, correctly ordered prefix of an existing CSV."""
    if path is None or not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        loaded = list(csv.DictReader(io.StringIO(raw, newline=""), strict=True))
    except (OSError, csv.Error):
        return []
    if raw and not raw.endswith(("\n", "\r")):
        loaded = loaded[:-1]

    valid: list[dict] = []
    for index, row in enumerate(loaded):
        if index >= len(expected):
            break
        agent_id, issue = expected[index]
        try:
            score = float(row.get("labse", ""))
        except (TypeError, ValueError):
            break
        if (
            row.get("id") != agent_id
            or row.get("issue") != issue
            or not str(row.get("statement") or "").strip()
            or not math.isfinite(score)
            or not -1.0 <= score <= 1.0
        ):
            break
        row["labse"] = score
        valid.append(row)
    return valid


def main() -> int:
    args = parse_args()
    load_env_file(PROJECT_ROOT / ".env")
    topics = get_topics(list(args.issues))
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("expected a JSON array of agents")

    labse_config = {
        **DEFAULT_LABSE,
        "cache_dir": str(args.labse_cache_dir.expanduser().resolve()),
        "local_files_only": not args.allow_download,
    }
    scorer = make_stance_scorer(labse_config, topics)
    model = make_discussion_model(
        {"backend": args.backend, "seed": args.seed, "temperature": args.temperature},
        experiment_seed=args.seed,
    )

    expected = [
        (str(entry["id"]), topic.slug)
        for entry in payload
        for topic in topics
    ]
    rows = _load_checkpoint(args.output_csv, expected)
    completed = len(rows)
    if args.output_csv and args.output_csv.exists():
        print(
            f"resuming from CSV checkpoint: {completed}/{len(expected)} complete",
            flush=True,
        )
        _write_outputs(args, rows, topics)
    failures: list[str] = []
    total = len(payload) * len(topics)
    step = 0
    print(
        f"generating {total} statements ({len(payload)} agents × {len(topics)} issues)",
        flush=True,
    )

    for entry in payload:
        agent = _agent_from_entry(entry)
        caseid = str(entry.get("caseid") or agent.profile.get("caseid") or "")
        ideo5 = entry.get("ideo5", agent.profile.get("ideo5"))
        for topic in topics:
            step += 1
            label = f"[{step}/{total}] {agent.id}/{topic.slug}"
            if step <= completed:
                print(f"{label} cached", flush=True)
                continue
            print(f"{label} …", flush=True)
            statement = model.answer_stance_question(agent, topic)
            if not statement.strip():
                failures.append(f"{agent.id}/{topic.slug}: empty statement")
                print(f"{label} empty statement", flush=True)
                continue
            measured = float(scorer.score(statement, topic.slug))
            print(f"{label} LaBSE {measured:+.3f}", flush=True)
            rows.append(
                {
                    "id": agent.id,
                    "caseid": caseid,
                    "group": agent.group.value,
                    "ideo5": ideo5,
                    "issue": topic.slug,
                    "labse": measured,
                    "statement": statement,
                }
            )
            _write_outputs(args, rows, topics)
            if not math.isfinite(measured) or measured < -1.0 or measured > 1.0:
                failures.append(
                    f"{agent.id}/{topic.slug}: labse score out of range ({measured})"
                )

    if args.require_group_median:
        for group in PoliticalGroup:
            scores = [row["labse"] for row in rows if row["group"] == group.value]
            if not scores:
                continue
            median = _median(scores)
            if group.value.startswith("liberal") and median > 0.05:
                failures.append(f"{group.value}: median LaBSE {median:+.3f} (expected ≤ 0)")
            if group.value.startswith("conservative") and median < -0.05:
                failures.append(
                    f"{group.value}: median LaBSE {median:+.3f} (expected ≥ 0)"
                )

    print(f"file: {args.input.resolve()}")
    print(f"backend: {args.backend}  scorer: {scorer.name}  rows: {len(rows)}")
    print()
    print(
        f"{'id':<24} {'caseid':<12} {'group':<22} {'ideo5':>5} {'issue':<24} {'labse':>8}"
    )
    print("-" * 104)
    for row in rows:
        print(
            f"{row['id']:<24} {str(row['caseid']):<12} {row['group']:<22} "
            f"{str(row['ideo5']):>5} {row['issue']:<24} {row['labse']:>+8.3f}"
        )

    if args.output:
        print(f"\nwrote {args.output.resolve()}")
    if args.output_csv:
        print(f"wrote {args.output_csv.resolve()}")

    if failures:
        print("\nFAILED:")
        for line in failures:
            print(f"  - {line}")
        return 1

    print(
        "\nOK — scores in [-1, 1]. Compare LaBSE signs to ideo5/group by hand; "
        "this script does not use synthetic latent scores."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
