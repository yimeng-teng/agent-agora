#!/usr/bin/env python3
"""Batch F3 runs over hardcoded (LM, LE, CM, CE) compositions.

For each composition and seed 1000–1004: export profiles, generate pretest
stances, write ideological-score validation plots, then run the discussion.
Failures are logged and the next seed/composition continues.
"""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
SEEDS = [1000, 1001, 1002, 1003, 1004]
BATCH_ROOT = PROJECT_ROOT / "outputs" / "formal_f3_compositions"
FAILED_LOG = BATCH_ROOT / "failed_runs.md"

# Edit this list. Each tuple is (lm, le, cm, ce). Already-finished 16-person
# cells: (4, 4, 4, 4) and (2, 2, 6, 6).
COMPOSITIONS: list[tuple[int, int, int, int]] = [
    (0, 0, 8, 8),
    (6, 6, 2, 2),
    (8, 8, 0, 0),
    (2, 6, 2, 6),
    (0, 8, 0, 8),
    (8, 0, 8, 0)
]

ISSUES = ["government_assistance", "abortion_rights", "immigration"]
ANCHOR_SHA256 = "41778dc231c499ceacff378a5cc339f2ad7c69b2219dfe8582c7e10b23fa8118"


def slug(lm: int, le: int, cm: int, ce: int) -> str:
    return f"lm{lm}_le{le}_cm{cm}_ce{ce}"


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def append_failure(composition: str, seed: int, stage: str, detail: str) -> None:
    FAILED_LOG.parent.mkdir(parents=True, exist_ok=True)
    if not FAILED_LOG.exists():
        FAILED_LOG.write_text(
            "# Failed F3 composition runs\n\n"
            "| time | composition | seed | stage | detail |\n"
            "|---|---|---:|---|---|\n",
            encoding="utf-8",
        )
    line = f"| {now()} | `{composition}` | {seed} | {stage} | {detail.replace('|', '/')} |\n"
    with FAILED_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(f"FAILED {composition} seed={seed} [{stage}] {detail}", file=sys.stderr)


def run_cmd(argv: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = None
    if env_extra:
        import os

        env = os.environ.copy()
        env.update(env_extra)
    print("+ " + " ".join(argv), file=sys.stderr)
    return subprocess.run(
        argv,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        check=False,
    )


def write_run_config(
    path: Path,
    *,
    name: str,
    seed: int,
    lm: int,
    le: int,
    cm: int,
    ce: int,
    agents_file: Path,
    before_file: Path,
    output_root: Path,
) -> None:
    payload = {
        "name": name,
        "seed": seed,
        "population": {
            "liberal_moderate": lm,
            "liberal_extreme": le,
            "conservative_moderate": cm,
            "conservative_extreme": ce,
        },
        "profile_generation": {
            "backend": "template",
            "seed": seed,
            "cces_path": "data/ces25_complete.csv.gz",
            "agents_file": rel(agents_file),
        },
        "discussion_generation": {
            "backend": "openrouter",
            "temperature": 0.2,
            "seed": seed,
            "reasoning_effort": "none",
            "limits": {
                "post_target_tokens": 140,
                "post_max_tokens": 180,
                "reply_target_tokens": 90,
                "reply_max_tokens": 120,
                "reflection_target_tokens": 140,
                "reflection_max_tokens": 180,
            },
        },
        "stance_measurement": {
            "backend": "mpnet",
            "model": "sentence-transformers/all-mpnet-base-v2",
            "anchor_file": "configs/ideological_anchors.json",
            "anchor_sha256": ANCHOR_SHA256,
            "device": "cuda",
            "cache_dir": "models/sentence-transformers",
            "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
            "local_files_only": True,
            "before_file": rel(before_file),
        },
        "issues": ISSUES,
        "rounds_per_issue": 2,
        "replies_per_round": 8,
        "max_posts": 3,
        "total_writes": 216,
        "parallelism": 12,
        "reflection_threshold": 4,
        "output_root": rel(output_root),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def completed_dirs(output_root: Path, seed: int) -> list[Path]:
    completed = output_root / "completed"
    if not completed.is_dir():
        return []
    suffix = f"_seed{seed}"
    return [p for p in completed.iterdir() if p.is_dir() and p.name.endswith(suffix)]


def export_profiles(cond_dir: Path, seed: int, lm: int, le: int, cm: int, ce: int) -> Path | None:
    name = slug(lm, le, cm, ce)
    profile_path = cond_dir / "formal_profiles" / f"seed{seed}.json"
    export_cfg = cond_dir / "configs" / "export.json"
    export_cfg.parent.mkdir(parents=True, exist_ok=True)
    export_cfg.write_text(
        json.dumps(
            {
                "name": f"formal_f3_{name}",
                "population": {
                    "liberal_moderate": lm,
                    "liberal_extreme": le,
                    "conservative_moderate": cm,
                    "conservative_extreme": ce,
                },
                "profile_generation": {
                    "backend": "template",
                    "cces_path": "data/ces25_complete.csv.gz",
                },
                "issues": ISSUES,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    proc = run_cmd(
        [
            PYTHON,
            "scripts/export_profiles.py",
            "--config",
            rel(export_cfg),
            "--seed",
            str(seed),
            "--output",
            rel(profile_path),
        ]
    )
    if proc.returncode != 0 or not profile_path.exists():
        append_failure(name, seed, "profile", f"exit={proc.returncode}")
        return None
    return profile_path


def generate_stances(cond_dir: Path, seed: int, name: str, profile_path: Path) -> Path | None:
    stance_json = cond_dir / "formal_stances" / f"seed{seed}.json"
    stance_csv = cond_dir / "formal_stances" / f"seed{seed}.csv"
    proc = run_cmd(
        [
            PYTHON,
            "scripts/check_exported_stances.py",
            "--input",
            rel(profile_path),
            "--backend",
            "openrouter",
            "--output",
            rel(stance_json),
            "--output-csv",
            rel(stance_csv),
        ]
    )
    if proc.returncode != 0 or not stance_csv.exists():
        append_failure(name, seed, "stance", f"exit={proc.returncode}")
        return None
    return stance_csv


def validate_stances(cond_dir: Path, seed: int, name: str, stance_csv: Path) -> None:
    out_dir = cond_dir / "formal_stances" / f"seed{seed}_validation"
    proc = run_cmd(
        [
            PYTHON,
            "scripts/validate_ideological_scores.py",
            rel(stance_csv),
            "--output-dir",
            rel(out_dir),
        ]
    )
    if proc.returncode != 0:
        append_failure(name, seed, "validate", f"exit={proc.returncode}")


def run_experiment(cond_dir: Path, seed: int, lm: int, le: int, cm: int, ce: int) -> None:
    name = slug(lm, le, cm, ce)
    agents_file = cond_dir / "formal_profiles" / f"seed{seed}.json"
    before_file = cond_dir / "formal_stances" / f"seed{seed}.csv"
    output_root = cond_dir / "formal_run"
    config_path = cond_dir / "configs" / f"seed{seed}.json"
    write_run_config(
        config_path,
        name=f"formal_f3_{name}",
        seed=seed,
        lm=lm,
        le=le,
        cm=cm,
        ce=ce,
        agents_file=agents_file,
        before_file=before_file,
        output_root=output_root,
    )
    before = {p.resolve() for p in completed_dirs(output_root, seed)}
    proc = run_cmd(
        [PYTHON, "-m", "agent_agora", "--config", rel(config_path)],
        env_extra={"PYTHONPATH": str(PROJECT_ROOT / "src")},
    )
    after = completed_dirs(output_root, seed)
    new_completed = [p for p in after if p.resolve() not in before]
    if proc.returncode != 0:
        append_failure(name, seed, "experiment", f"exit={proc.returncode}")
        return
    if not new_completed:
        append_failure(
            name,
            seed,
            "experiment",
            "no new completed archive (paused or crashed after exit 0)",
        )


def run_seed(lm: int, le: int, cm: int, ce: int, seed: int) -> None:
    name = slug(lm, le, cm, ce)
    cond_dir = BATCH_ROOT / name
    output_root = cond_dir / "formal_run"
    if completed_dirs(output_root, seed):
        print(f"skip completed {name} seed={seed}", file=sys.stderr)
        return
    print(f"\n== {name} seed={seed} ==", file=sys.stderr)
    try:
        profile_path = cond_dir / "formal_profiles" / f"seed{seed}.json"
        if profile_path.exists():
            print(f"reuse profile {rel(profile_path)}", file=sys.stderr)
        else:
            profile_path = export_profiles(cond_dir, seed, lm, le, cm, ce)
            if profile_path is None:
                return
        stance_csv = cond_dir / "formal_stances" / f"seed{seed}.csv"
        if stance_csv.exists():
            print(f"reuse stance {rel(stance_csv)}", file=sys.stderr)
        else:
            stance_csv = generate_stances(cond_dir, seed, name, profile_path)
            if stance_csv is None:
                return
        validate_stances(cond_dir, seed, name, stance_csv)
        run_experiment(cond_dir, seed, lm, le, cm, ce)
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        append_failure(name, seed, "exception", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()


def main() -> int:
    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    if not FAILED_LOG.exists():
        FAILED_LOG.write_text(
            "# Failed F3 composition runs\n\n"
            "| time | composition | seed | stage | detail |\n"
            "|---|---|---:|---|---|\n",
            encoding="utf-8",
        )
    for lm, le, cm, ce in COMPOSITIONS:
        for seed in SEEDS:
            run_seed(lm, le, cm, ce, seed)
    print(f"\ndone. failures: {FAILED_LOG}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        raise SystemExit(130)
