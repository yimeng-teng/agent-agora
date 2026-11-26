#!/usr/bin/env python3
"""Export synthetic agent profiles (step 1 only) to JSON."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.personas import PopulationFactory, make_profile_generator, resolve_cces_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="experiment JSON with population + profile_generation")
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--issues", nargs="+", default=["immigration"])
    parser.add_argument(
        "--cces-path",
        type=Path,
        help="CCES complete-case CSV (.csv.gz), default data/ces25_complete.csv.gz",
    )
    parser.add_argument(
        "--backend",
        default="template",
        choices=["template"],
        help="profile_generation backend (only template is supported)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        population = config["population"]
        profile_generation = dict(config.get("profile_generation", {}))
        seed = int(config.get("seed", args.seed))
        issues = list(config.get("issues", args.issues))
    else:
        population = {
            "liberal_moderate": 2,
            "liberal_extreme": 2,
            "conservative_moderate": 2,
            "conservative_extreme": 2,
        }
        profile_generation = {}
        seed = args.seed
        issues = list(args.issues)

    profile_generation.setdefault("backend", args.backend)
    profile_generation.setdefault("seed", seed)
    profile_generation.setdefault("correlation_strength", 0.5)

    correlation = float(profile_generation.get("correlation_strength", 0.5))
    profile_seed = int(profile_generation.get("seed", seed))
    cces_path = (
        str(args.cces_path)
        if args.cces_path
        else resolve_cces_path(profile_generation)
    )

    agents = PopulationFactory(
        random.Random(seed),
        profile_rng=random.Random(profile_seed),
        profile_generator=make_profile_generator(profile_generation),
        correlation_strength=correlation,
        cces_path=cces_path,
        generation_seed_base=seed,
    ).create(population, issues)

    payload = [
        {
            "id": agent.id,
            "caseid": agent.profile.get("caseid"),
            "group": agent.group.value,
            "ideo5": agent.profile.get("ideo5"),
            "profile": agent.profile,
        }
        for agent in agents
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output.resolve()} ({len(agents)} agents)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())