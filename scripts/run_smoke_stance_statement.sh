#!/usr/bin/env bash
# Small OpenRouter + MPNet run to check discussion stance statements.
# 8 agents (two per group), immigration only, 1 post + 25 replies.
#
#   bash scripts/run_smoke_stance_statement.sh
#   bash scripts/run_smoke_stance_statement.sh --check-only
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=configs/smoke_stance_statement.json
OUTPUT_ROOT=outputs/smoke_stance_statement
CHECK_ONLY=0
if [[ "${1:-}" == "--check-only" ]]; then
  CHECK_ONLY=1
elif [[ -n "${1:-}" ]]; then
  echo "usage: $0 [--check-only]" >&2
  exit 2
fi

if ((CHECK_ONLY == 0)); then
  export PYTHONPATH=src
  echo "+ PYTHONPATH=src python -m agent_agora --config ${CONFIG}" >&2
  python -m agent_agora --config "$CONFIG"
fi

python - "$OUTPUT_ROOT" <<'PY'
import json
import re
from collections import defaultdict
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "completed"
if not root.is_dir():
    print(f"no completed runs under {sys.argv[1]}", file=sys.stderr)
    raise SystemExit(1)
runs = sorted(root.iterdir(), key=lambda p: p.name)
result_path = runs[-1] / "result.json"
data = json.loads(result_path.read_text(encoding="utf-8"))
print(f"archive: {result_path.parent}")

tag = re.compile(r"\[stance=(-?\d+(?:\.\d+)?)\]")
reflections = [m for m in data.get("memories", []) if m.get("kind") == "reflection"]
tagged = sum(1 for m in reflections if tag.search(m.get("text") or ""))
print(f"reflections: {len(reflections)}")
print(f"notes still containing [stance=]: {tagged}")

traj = defaultdict(list)
for rec in reflections:
    prior = rec.get("metadata", {}).get("prior")
    stance = rec.get("stance")
    traj[(rec["agent_id"], rec["issue"])].append((prior, stance, rec.get("text", "")))

sign_flips = 0
big = 0
print("\nstance trajectories (prior -> embedded note score):")
for (aid, issue), steps in sorted(traj.items()):
    bits = []
    for i, (prior, stance, text) in enumerate(steps, 1):
        if prior is not None and stance is not None:
            if prior * stance < 0 and abs(stance - prior) >= 0.5:
                sign_flips += 1
            if abs(stance - prior) >= 0.8:
                big += 1
            bits.append(f"{prior:+.2f}->{stance:+.2f}")
        snippet = re.sub(r"\s+", " ", text).strip()[:80]
        print(f"  {aid} {issue} step{i}: {bits[-1] if bits else '?'}  {snippet}")

print(f"\nsign flips |d|>=0.5: {sign_flips}")
print(f"jumps |d|>=0.8: {big}")
agents = data.get("agents", [])
missing = [
    a["id"]
    for a in agents
    if not (a.get("stance_statements") or {})
]
print(f"agents missing stance_statements: {len(missing)}")
if tagged:
    raise SystemExit(2)
PY
