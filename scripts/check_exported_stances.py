#!/usr/bin/env python3
"""Generate stance statements from exported profiles and score them with MPNet."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.atomic import write_text_atomic
from agent_agora.domain import EXPERIMENT_ISSUES, Agent, PoliticalGroup, get_topics
from agent_agora.environment import load_env_file
from agent_agora.llm import make_discussion_model
from agent_agora.measurement import make_stance_scorer
from agent_agora.measurement.checkpoint import (
    flatten_csv_text,
    load_ordered_csv_prefix,
    write_csv_atomic,
)

DEFAULT_CACHE_DIR = PROJECT_ROOT / "models" / "sentence-transformers"
DEFAULT_ANCHOR_FILE = PROJECT_ROOT / "configs" / "ideological_anchors.json"
DEFAULT_ANCHOR_SHA256 = "41778dc231c499ceacff378a5cc339f2ad7c69b2219dfe8582c7e10b23fa8118"
DEFAULT_MPNET = {
    "backend": "mpnet",
    "model": "sentence-transformers/all-mpnet-base-v2",
    "device": "cuda",
    "cache_dir": str(DEFAULT_CACHE_DIR),
    "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "local_files_only": True,
    "anchor_file": str(DEFAULT_ANCHOR_FILE),
    "anchor_sha256": DEFAULT_ANCHOR_SHA256,
}
CSV_FIELDS = [
    "id",
    "caseid",
    "group",
    "ideo5",
    "issue",
    "mpnet_raw",
    "mpnet_direction",
    "direction",
    "intensity",
    "intensity_label",
    "mpnet",
    "statement",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="export_profiles JSON")
    parser.add_argument(
        "--issues",
        nargs="+",
        default=list(EXPERIMENT_ISSUES),
        help="issue slugs (default: experiment issues)",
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
        "--rescore-csv",
        type=Path,
        help="recompute MPNet on existing statements; does not call the LLM",
    )
    parser.add_argument(
        "--anchor-file",
        type=Path,
        default=DEFAULT_ANCHOR_FILE,
        help="frozen ideological anchor JSON",
    )
    parser.add_argument(
        "--anchor-sha256",
        default=DEFAULT_ANCHOR_SHA256,
        help="required SHA-256 of the frozen anchor JSON",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MPNET["model"],
        help="sentence-transformers model id",
    )
    parser.add_argument(
        "--revision",
        default="",
        help="HF revision pin; default MPNet pin, empty for other models",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_MPNET["device"],
        help="embedding device (default: cuda)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="sentence-transformers cache (default: models/sentence-transformers)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="allow model download if weights are missing",
    )
    parser.add_argument(
        "--require-group-median",
        action="store_true",
        help="fail if a group's median MPNet sign disagrees with ideo5",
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
        write_text_atomic(
            args.output,
            json.dumps(
                {
                    "input": str(args.input),
                    "backend": args.backend,
                    "issues": [topic.slug for topic in topics],
                    "rows": rows,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
        )
    if args.output_csv:
        write_csv_atomic(args.output_csv, CSV_FIELDS, rows)


def _accept_scored_row(row: dict, agent_id: str, issue: str) -> bool:
    try:
        raw_field = row.get("mpnet_raw")
        raw = float(raw_field if raw_field not in (None, "") else row.get("mpnet"))
    except (TypeError, ValueError):
        return False
    if (
        row.get("id") != agent_id
        or row.get("issue") != issue
        or not str(row.get("statement") or "").strip()
        or not math.isfinite(raw)
        or not -1.0 <= raw <= 1.0
    ):
        return False
    row["mpnet_raw"] = raw
    return True


def _load_checkpoint(path: Path | None, expected: list[tuple[str, str]]) -> list[dict]:
    return load_ordered_csv_prefix(path, expected, accept=_accept_scored_row)


def _apply_score_record(row: dict, record: dict) -> None:
    row["mpnet_raw"] = record["raw"]
    row["mpnet_direction"] = record["direction"]
    row["direction"] = record["direction_label"]
    row["intensity"] = record["intensity"]
    row["intensity_label"] = record["intensity_label"]
    row["mpnet"] = record["score"]


def _embedder_config(args: argparse.Namespace) -> dict:
    model = args.model
    if args.revision:
        revision = args.revision
    elif model == DEFAULT_MPNET["model"]:
        revision = DEFAULT_MPNET["revision"]
    else:
        revision = None
    return {
        **DEFAULT_MPNET,
        "model": model,
        "revision": revision,
        "device": args.device,
        "cache_dir": str(args.cache_dir.expanduser().resolve()),
        "anchor_file": str(args.anchor_file.expanduser().resolve()),
        "anchor_sha256": args.anchor_sha256,
        "local_files_only": not args.allow_download,
    }


def _rescore_csv(args: argparse.Namespace) -> int:
    import csv

    path = args.rescore_csv
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    issues = list(dict.fromkeys(row["issue"] for row in rows))
    topics = get_topics(issues)
    scorer = make_stance_scorer(_embedder_config(args), topics)
    records = scorer.score_many_records(
        [(row["statement"], row["issue"]) for row in rows]
    )
    for row, record in zip(rows, records):
        _apply_score_record(row, record)
        row["ideo5"] = row.get("ideo5", "")
    dest_csv = args.output_csv or path
    write_csv_atomic(dest_csv, CSV_FIELDS, rows)
    if args.output:
        payload = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
        if not isinstance(payload, dict):
            payload = {}
        payload["rows"] = rows
        payload["scorer"] = scorer.name
        write_text_atomic(
            args.output,
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )
        print(f"wrote {args.output.resolve()}")
    print(f"scorer: {scorer.name}  rows: {len(rows)}")
    print(f"wrote {dest_csv.resolve()}")
    return 0


def main() -> int:
    args = parse_args()
    load_env_file(PROJECT_ROOT / ".env")
    if args.rescore_csv:
        return _rescore_csv(args)
    if args.input is None:
        raise SystemExit("either --input or --rescore-csv is required")
    topics = get_topics(list(args.issues))
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("expected a JSON array of agents")

    scorer = make_stance_scorer(_embedder_config(args), topics)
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
    if rows:
        records = scorer.score_many_records(
            [(row["statement"], row["issue"]) for row in rows]
        )
        for row, record in zip(rows, records):
            _apply_score_record(row, record)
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
            statement = flatten_csv_text(model.answer_stance_question(agent, topic))
            if not statement:
                failures.append(f"{agent.id}/{topic.slug}: empty statement")
                print(f"{label} empty statement", flush=True)
                continue
            record = scorer.score_many_records([(statement, topic.slug)])[0]
            print(
                f"{label} dir {record['direction']:+.3f} ({record['direction_label']})  "
                f"int {record['intensity']:.3f} ({record['intensity_label']})  "
                f"score {record['score']:+.3f}",
                flush=True,
            )
            row = {
                "id": agent.id,
                "caseid": caseid,
                "group": agent.group.value,
                "ideo5": ideo5,
                "issue": topic.slug,
                "statement": statement,
            }
            _apply_score_record(row, record)
            rows.append(row)
            _write_outputs(args, rows, topics)
            for name, value in (("mpnet_raw", record["raw"]), ("mpnet", record["score"])):
                if not math.isfinite(value) or value < -1.0 or value > 1.0:
                    failures.append(
                        f"{agent.id}/{topic.slug}: {name} out of range ({value})"
                    )

    if args.require_group_median:
        for group in PoliticalGroup:
            scores = [row["mpnet"] for row in rows if row["group"] == group.value]
            if not scores:
                continue
            median = _median(scores)
            if group.value.startswith("liberal") and median > 0.05:
                failures.append(f"{group.value}: median MPNet {median:+.3f} (expected ≤ 0)")
            if group.value.startswith("conservative") and median < -0.05:
                failures.append(
                    f"{group.value}: median MPNet {median:+.3f} (expected ≥ 0)"
                )

    print(f"file: {args.input.resolve()}")
    print(f"backend: {args.backend}  scorer: {scorer.name}  rows: {len(rows)}")
    print()
    print(
        f"{'id':<24} {'caseid':<12} {'group':<22} {'ideo5':>5} {'issue':<24} "
        f"{'raw':>8} {'mpnet':>8}"
    )
    print("-" * 114)
    for row in rows:
        print(
            f"{row['id']:<24} {str(row['caseid']):<12} {row['group']:<22} "
            f"{str(row['ideo5']):>5} {row['issue']:<24} "
            f"{row['mpnet_raw']:>+8.3f} {row['mpnet']:>+8.3f}"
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
        "\nOK — raw and calibrated scores in [-1, 1]. Compare calibrated MPNet "
        "signs to ideo5/group by hand; this script does not use synthetic latent scores."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
