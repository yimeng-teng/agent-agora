#!/usr/bin/env python3
"""Sanity-check latent stances in an export_profiles JSON against LaBSE scores."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.domain import Agent, PoliticalGroup, get_topic
from agent_agora.llm.fake import DeterministicLanguageModel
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="export_profiles JSON")
    parser.add_argument("--issue", default="immigration", help="issue slug (default: immigration)")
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
    return parser.parse_args()


def _resolve_group(entry: dict) -> PoliticalGroup:
    raw = entry.get("group") or entry.get("political_group") or entry["profile"].get(
        "political_group"
    )
    return PoliticalGroup(str(raw))


def _resolve_stance(entry: dict, issue: str) -> float:
    if "stances" in entry and issue in entry["stances"]:
        return float(entry["stances"][issue])
    key = f"{issue}_stance"
    if key in entry:
        return float(entry[key])
    profile = entry.get("profile") or {}
    if "stances" in profile and issue in profile["stances"]:
        return float(profile["stances"][issue])
    raise KeyError(f"no latent stance for issue {issue!r} in {entry.get('id')}")


def _agent_from_entry(entry: dict, issue: str) -> Agent:
    group = _resolve_group(entry)
    stance = _resolve_stance(entry, issue)
    profile = dict(entry.get("profile") or {})
    return Agent(
        id=str(entry["id"]),
        username=str(entry.get("username") or entry["id"]),
        group=group,
        profile=profile,
        stances={issue: stance},
    )


def _sign_agreement(latent: float, measured: float) -> bool:
    if abs(latent) < 0.05 or abs(measured) < 0.05:
        return True
    return (latent > 0) == (measured > 0)


def main() -> int:
    args = parse_args()
    topic = get_topic(args.issue)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("expected a JSON array of agents")

    labse_config = {
        **DEFAULT_LABSE,
        "cache_dir": str(args.labse_cache_dir.expanduser().resolve()),
        "local_files_only": not args.allow_download,
    }
    scorer = make_stance_scorer(labse_config, [topic])
    model = DeterministicLanguageModel()

    rows: list[dict] = []
    failures: list[str] = []

    for entry in payload:
        agent = _agent_from_entry(entry, topic.slug)
        latent = float(agent.stances[topic.slug])
        statement = model.answer_stance_question(agent, topic)
        measured = float(scorer.score(statement, topic.slug))
        rows.append(
            {
                "id": agent.id,
                "group": agent.group.value,
                "latent": latent,
                "labse": measured,
                "statement_preview": statement[:72].replace("\n", " ") + "…",
            }
        )
        if not math.isfinite(measured) or measured < -1.0 or measured > 1.0:
            failures.append(f"{agent.id}: labse score out of range ({measured})")
        if not _sign_agreement(latent, measured):
            failures.append(
                f"{agent.id}: sign mismatch latent={latent:+.3f} labse={measured:+.3f}"
            )

    for group in PoliticalGroup:
        members = [row for row in rows if row["group"] == group.value]
        if not members:
            continue
        median = sorted(row["labse"] for row in members)[len(members) // 2]
        if group.value.startswith("liberal") and median > 0.05:
            failures.append(f"{group.value}: median LaBSE {median:+.3f} (expected ≤ 0)")
        if group.value.startswith("conservative") and median < -0.05:
            failures.append(f"{group.value}: median LaBSE {median:+.3f} (expected ≥ 0)")

    print(f"file: {args.input.resolve()}")
    print(f"issue: {topic.slug}  scorer: {scorer.name}  agents: {len(rows)}")
    print()
    print(f"{'id':<28} {'group':<22} {'latent':>8} {'labse':>8}")
    print("-" * 72)
    for row in rows:
        print(
            f"{row['id']:<28} {row['group']:<22} {row['latent']:>+8.3f} {row['labse']:>+8.3f}"
        )

    if failures:
        print("\nFAILED:")
        for line in failures:
            print(f"  - {line}")
        return 1

    print("\nOK — latent stances and LaBSE scores agree on direction; scores in [-1, 1].")
    print(
        "\nNote: statements here use the deterministic stance-question template "
        "(no OpenRouter). Full pilot pre-tests use LLM answers with the same scorer."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())