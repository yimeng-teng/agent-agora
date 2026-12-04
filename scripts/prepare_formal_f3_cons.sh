#!/usr/bin/env bash
# Sample F3 conservative-majority profiles (LM:LE:CM:CE = 2:2:6:6) and generate
# pretest stances for seeds 1000-1004. After this succeeds, run discussion with:
#   PYTHONPATH=src python -m agent_agora --config configs/openrouter_formal_f3_seed${s}.json
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(1000 1001 1002 1003 1004)
PROFILE_DIR=outputs/formal_run_tmp/formal_profiles
STANCE_DIR=outputs/formal_run_tmp/formal_stances
mkdir -p "$PROFILE_DIR" "$STANCE_DIR"

write_discussion_config() {
  local s="$1"
  python - "$s" <<'PY'
import json, sys
from pathlib import Path
seed = int(sys.argv[1])
payload = {
  "name": "formal_f3_conservative",
  "seed": seed,
  "population": {
    "liberal_moderate": 2,
    "liberal_extreme": 2,
    "conservative_moderate": 6,
    "conservative_extreme": 6,
  },
  "profile_generation": {
    "backend": "template",
    "seed": seed,
    "cces_path": "data/ces25_complete.csv.gz",
    "agents_file": f"outputs/formal_run_tmp/formal_profiles/f3_cons_seed{seed}.json",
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
    "anchor_sha256": "41778dc231c499ceacff378a5cc339f2ad7c69b2219dfe8582c7e10b23fa8118",
    "device": "cuda",
    "cache_dir": "models/sentence-transformers",
    "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "local_files_only": True,
    "before_file": f"outputs/formal_run_tmp/formal_stances/f3_cons_seed{seed}.csv",
  },
  "issues": ["government_assistance", "abortion_rights", "immigration"],
  "rounds_per_issue": 2,
  "replies_per_round": 8,
  "max_posts": 3,
  "total_writes": 216,
  "parallelism": 12,
  "reflection_threshold": 4,
  "output_root": "outputs/03_formal_run",
}
path = Path(f"configs/openrouter_formal_f3_seed{seed}.json")
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"wrote {path}")
PY
}

echo "== discussion configs =="
for s in "${SEEDS[@]}"; do
  write_discussion_config "$s"
done

echo "== export profiles =="
for s in "${SEEDS[@]}"; do
  python scripts/export_profiles.py --config configs/formal_f3_cons.json --seed "$s" \
    --output "${PROFILE_DIR}/f3_cons_seed${s}.json"
done

echo "== pretest stances =="
for s in "${SEEDS[@]}"; do
  python scripts/check_exported_stances.py \
    --input "${PROFILE_DIR}/f3_cons_seed${s}.json" \
    --backend openrouter \
    --output "${STANCE_DIR}/f3_cons_seed${s}.json" \
    --output-csv "${STANCE_DIR}/f3_cons_seed${s}.csv"
done

echo "== validate scores =="
for s in "${SEEDS[@]}"; do
  python scripts/validate_ideological_scores.py "${STANCE_DIR}/f3_cons_seed${s}.csv"
done

echo "ready: configs/openrouter_formal_f3_seed{1000..1004}.json"
