from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

from .environment import load_env_file
from .experiments.archive import (
    ArchiveManager,
    output_root_from_config,
    resolve_checkpoint,
)
from .experiments.runner import ExperimentRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an Agent Agora experiment")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON experiment configuration")
    source.add_argument("--resume", type=Path, help="paused archive directory or checkpoint.json")
    parser.add_argument("--output-root", type=Path, help="override the archive root")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="environment file to load without overriding exported variables (default: .env)",
    )
    parser.add_argument(
        "--pause-after-rounds",
        type=int,
        help="pause after N additional completed threads (useful for scheduled runs and tests)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_env_file(args.env_file)
    checkpoint_state = None
    resumed_from = None
    if args.resume:
        checkpoint_path = resolve_checkpoint(args.resume)
        wrapper = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        checkpoint_state = wrapper["state"]
        config_path = checkpoint_path.with_name("config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        simulation_id = wrapper["archive"]["simulation_id"]
        resumed_from = str(checkpoint_path)
        archived_output_root = Path(
            wrapper["archive"].get("output_root", checkpoint_path.parents[2])
        )
    else:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        simulation_id = ArchiveManager.new_simulation_id()
        archived_output_root = output_root_from_config(config)

    output_root = args.output_root or archived_output_root
    archive = ArchiveManager(output_root)
    runner = ExperimentRunner.from_config(config)
    runner.output_root = output_root
    pause_requested = False

    def request_pause(_signum, _frame) -> None:
        nonlocal pause_requested
        if not pause_requested:
            pause_requested = True
            print("\npause requested; finishing the current thread before checkpointing...")

    signal.signal(signal.SIGINT, request_pause)
    execution = runner.run(
        checkpoint=checkpoint_state,
        should_pause=lambda: pause_requested,
        pause_after_rounds=args.pause_after_rounds,
    )
    if execution.get("status") == "paused":
        directory = archive.save_paused(
            config, execution, simulation_id, resumed_from=resumed_from
        )
        progress = execution["progress"]
        print(
            f"paused after {progress['completed_rounds']}/{progress['total_rounds']} threads"
        )
        print(f"checkpoint: {directory}")
        print(f"resume: PYTHONPATH=src python -m agent_agora --resume {directory}")
        return 0

    directory = archive.save_completed(
        config, execution, simulation_id, resumed_from=resumed_from
    )
    print(f"completed {execution['experiment']['name']}: {len(execution['agents'])} agents")
    billing = execution["billing"]["summary"]
    print(
        f"usage: {billing['total_tokens']} tokens across "
        f"{billing['request_count']} requests; ${billing['cost_usd']:.6f} USD"
    )
    print(f"archive: {directory}")
    return 0

