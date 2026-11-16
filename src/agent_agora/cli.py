from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments.runner import ExperimentRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an Agent Agora experiment")
    parser.add_argument("--config", required=True, type=Path, help="JSON experiment configuration")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = ExperimentRunner.from_config(config).run()
    output = Path(config.get("output", "outputs/run.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"completed {result['experiment']['name']}: {len(result['agents'])} agents")
    print(f"result: {output}")
    return 0

