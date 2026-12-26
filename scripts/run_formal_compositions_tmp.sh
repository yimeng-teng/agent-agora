#!/usr/bin/env bash
# Temporary F3 subset: seeds 1000-1003, skip all-liberal / all-conservative.
# Writes to outputs/formal_f3_compositions_1226_afternoon.
# Re-running is safe: completed archives are skipped; pretest CSV and
# running/ checkpoints resume from the last finished item.
#   bash scripts/run_formal_compositions_tmp.sh
#   bash scripts/run_formal_compositions_tmp.sh --dry-run
#   bash scripts/run_formal_compositions_tmp.sh --resume-only
#
# Two subprocesses share a fifo: prepare (profile + pretest stance) stays
# serial, discussion (OpenRouter) stays serial, and the next seed's stance
# can run while the previous seed is still in discussion.
# One MPNet process stays on GPU; both workers encode through AGENT_AGORA_MPNET_URL.
# GPU is exclusive. If both wait: discussion after-score (priority 1) before
# pretest stance (priority 0). A running batch is never preempted.
set -uo pipefail
cd "$(dirname "$0")/.."

SEEDS=(1000 1001 1002 1003)
BATCH_ROOT=outputs/formal_f3_compositions_1226_afternoon
FAILED_LOG="${BATCH_ROOT}/failed_runs.md"
ANCHOR_SHA256=609c4ca318b62585fa5e0a710c87e6fd0b852e513f8b7079c15216efd457aefc
N_ISSUES=3

COMPOSITIONS=(
  # balanced
  "4 4 4 4"

  # conservative (skip 0 0 8 8)
  "2 2 6 6"

  # liberal (skip 8 8 0 0)
  "6 6 2 2"

  # extreme
  "2 6 2 6"
  "0 8 0 8"
)

DRY_RUN=0
RESUME_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --resume-only) RESUME_ONLY=1 ;;
    *)
      echo "unknown argument: $arg" >&2
      echo "usage: $0 [--dry-run] [--resume-only]" >&2
      exit 2
      ;;
  esac
done

slug() { echo "lm${1}_le${2}_cm${3}_ce${4}"; }

now() { date +"%Y-%m-%d %H:%M:%S %z"; }

cmd_rc() {
  local rc
  echo "+ $*" >&2
  "$@"
  rc=$?
  return "$rc"
}

ensure_fail_log() {
  mkdir -p "$BATCH_ROOT"
  if [[ ! -f "$FAILED_LOG" ]]; then
    cat >"$FAILED_LOG" <<'EOF'
# Failed F3 composition runs

| time | composition | seed | stage | detail |
|---|---|---:|---|---|
EOF
  fi
}

append_failure() {
  local composition="$1" seed="$2" stage="$3" detail="$4"
  ensure_fail_log
  detail="${detail//|/\/}"
  echo "| $(now) | \`${composition}\` | ${seed} | ${stage} | ${detail} |" >>"$FAILED_LOG"
  echo "FAILED ${composition} seed=${seed} [${stage}] ${detail}" >&2
}

completed_dirs() {
  local output_root="$1" seed="$2"
  local completed="${output_root}/completed"
  [[ -d "$completed" ]] || return 0
  find "$completed" -mindepth 1 -maxdepth 1 -type d -name "*_seed${seed}"
}

checkpoint_dirs_named() {
  local parent="$1" seed="$2"
  [[ -d "$parent" ]] || return 0
  find "$parent" -mindepth 1 -maxdepth 1 -type d -name "*_seed${seed}" | sort
}

running_dir() {
  local output_root="$1" seed="$2"
  local matches=()
  local p
  while IFS= read -r p; do
    [[ -n "$p" ]] && matches+=("$p")
  done < <(checkpoint_dirs_named "${output_root}/running" "$seed")
  if ((${#matches[@]} == 0)); then
    while IFS= read -r p; do
      [[ -n "$p" ]] && matches+=("$p")
    done < <(checkpoint_dirs_named "${output_root}/paused" "$seed")
  fi
  if ((${#matches[@]} == 1)); then
    echo "${matches[0]}"
    return 0
  fi
  if ((${#matches[@]} > 1)); then
    echo "multiple live checkpoints for seed ${seed}: ${matches[*]}" >&2
    return 2
  fi
  return 1
}

checkpoint_writes() {
  local dir="$1"
  python - "$dir/checkpoint.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    print(0)
    raise SystemExit
progress = json.loads(p.read_text(encoding="utf-8"))["state"]["progress"]
print(int(progress.get("completed_writes", progress.get("completed_rounds", 0))))
PY
}

scored_stance_rows() {
  local csv_path="$1"
  python - "$csv_path" <<'PY'
import csv, math, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    print(0)
    raise SystemExit
n = 0
with p.open(newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        if not str(row.get("statement") or "").strip():
            break
        try:
            raw = float(row.get("mpnet_raw") or "nan")
        except ValueError:
            break
        if not math.isfinite(raw) or not -1.0 <= raw <= 1.0:
            break
        n += 1
print(n)
PY
}

write_export_config() {
  local path="$1" name="$2" lm="$3" le="$4" cm="$5" ce="$6"
  mkdir -p "$(dirname "$path")"
  python - "$path" "$name" "$lm" "$le" "$cm" "$ce" <<'PY'
import json, sys
from pathlib import Path
path, name, lm, le, cm, ce = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
Path(path).write_text(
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
            "issues": ["government_assistance", "abortion_rights", "immigration"],
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY
}

write_run_config() {
  local path="$1" name="$2" seed="$3" lm="$4" le="$5" cm="$6" ce="$7"
  local agents_file="$8" before_file="$9" output_root="${10}"
  mkdir -p "$(dirname "$path")"
  python - "$path" "$name" "$seed" "$lm" "$le" "$cm" "$ce" \
    "$agents_file" "$before_file" "$output_root" "$ANCHOR_SHA256" <<'PY'
import json, sys
from pathlib import Path
(
    path, name, seed, lm, le, cm, ce,
    agents_file, before_file, output_root, anchor,
) = sys.argv[1:]
seed, lm, le, cm, ce = map(int, (seed, lm, le, cm, ce))
payload = {
    "name": f"formal_f3_{name}",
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
        "agents_file": agents_file,
    },
    "discussion_generation": {
        "backend": "openrouter",
        "temperature": 0.7,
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
        "anchor_sha256": anchor,
        "device": "cuda",
        "cache_dir": "models/sentence-transformers",
        "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
        "local_files_only": True,
        "before_file": before_file,
    },
    "issues": ["government_assistance", "abortion_rights", "immigration"],
    "rounds_per_issue": 2,
    "replies_per_round": 8,
    "max_posts": 3,
    "total_writes": 216,
    "parallelism": 8,
    "reflection_threshold": 4,
    "output_root": output_root,
}
Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
}

export_profiles() {
  local cond_dir="$1" seed="$2" name="$3" lm="$4" le="$5" cm="$6" ce="$7"
  local profile_path="${cond_dir}/formal_profiles/seed${seed}.json"
  local export_cfg="${cond_dir}/configs/export.json"
  local rc
  write_export_config "$export_cfg" "$name" "$lm" "$le" "$cm" "$ce"
  cmd_rc python scripts/export_profiles.py --config "$export_cfg" --seed "$seed" --output "$profile_path"
  rc=$?
  if ((rc != 0)) || [[ ! -f "$profile_path" ]]; then
    append_failure "$name" "$seed" "profile" "exit=${rc}"
    return 1
  fi
}

generate_stances() {
  local cond_dir="$1" seed="$2" name="$3" profile_path="$4"
  local stance_json="${cond_dir}/formal_stances/seed${seed}.json"
  local stance_csv="${cond_dir}/formal_stances/seed${seed}.csv"
  local rc
  cmd_rc python scripts/check_exported_stances.py \
    --input "$profile_path" \
    --backend openrouter \
    --output "$stance_json" \
    --output-csv "$stance_csv"
  rc=$?
  if ((rc != 0)) || [[ ! -f "$stance_csv" ]]; then
    append_failure "$name" "$seed" "stance" "exit=${rc}"
    return 1
  fi
}

validate_stances() {
  local cond_dir="$1" seed="$2" name="$3" stance_csv="$4"
  local out_dir="${cond_dir}/formal_stances/seed${seed}_validation"
  local rc
  cmd_rc python scripts/validate_ideological_scores.py "$stance_csv" --output-dir "$out_dir"
  rc=$?
  if ((rc != 0)); then
    append_failure "$name" "$seed" "validate" "exit=${rc}"
  fi
}

run_experiment() {
  local cond_dir="$1" seed="$2" name="$3" lm="$4" le="$5" cm="$6" ce="$7"
  local resume_from="${8:-}"
  local agents_file="${cond_dir}/formal_profiles/seed${seed}.json"
  local before_file="${cond_dir}/formal_stances/seed${seed}.csv"
  local output_root="${cond_dir}/formal_run"
  local config_path="${cond_dir}/configs/seed${seed}.json"
  local before after rc
  before="$(completed_dirs "$output_root" "$seed" | sort)"
  if [[ -n "$resume_from" ]]; then
    cmd_rc env PYTHONPATH=src python -m agent_agora --resume "$resume_from"
    rc=$?
  else
    write_run_config "$config_path" "$name" "$seed" "$lm" "$le" "$cm" "$ce" \
      "$agents_file" "$before_file" "$output_root"
    cmd_rc env PYTHONPATH=src python -m agent_agora --config "$config_path"
    rc=$?
  fi
  if ((rc != 0)); then
    append_failure "$name" "$seed" "experiment" "exit=${rc}"
    return 1
  fi
  after="$(completed_dirs "$output_root" "$seed" | sort)"
  if [[ "$after" == "$before" ]]; then
    append_failure "$name" "$seed" "experiment" "no new completed archive (paused or crashed after exit 0)"
    return 1
  fi
}

# Set by prepare_seed on success: empty, or a running/paused checkpoint path.
PREPARE_RESUME=""

prepare_seed() {
  local lm="$1" le="$2" cm="$3" ce="$4" seed="$5"
  local name cond_dir output_root profile_path stance_csv expected live writes scored
  name="$(slug "$lm" "$le" "$cm" "$ce")"
  cond_dir="${BATCH_ROOT}/${name}"
  output_root="${cond_dir}/formal_run"
  expected=$(( (lm + le + cm + ce) * N_ISSUES ))
  profile_path="${cond_dir}/formal_profiles/seed${seed}.json"
  stance_csv="${cond_dir}/formal_stances/seed${seed}.csv"
  PREPARE_RESUME=""

  if [[ -n "$(completed_dirs "$output_root" "$seed")" ]]; then
    echo "skip completed ${name} seed=${seed}" >&2
    return 1
  fi

  live=""
  if live="$(running_dir "$output_root" "$seed")"; then
    writes="$(checkpoint_writes "$live")"
    echo "== ${name} seed=${seed}  resume discussion ${writes}/216 from ${live} ==" >&2
    if ((DRY_RUN)); then
      return 1
    fi
    PREPARE_RESUME="$live"
    return 0
  elif (($? == 2)); then
    append_failure "$name" "$seed" "experiment" "multiple running checkpoints"
    return 1
  fi

  if ((RESUME_ONLY)); then
    echo "skip not-started ${name} seed=${seed}" >&2
    return 1
  fi

  scored="$(scored_stance_rows "$stance_csv")"
  echo "== ${name} seed=${seed}  pretest ${scored}/${expected} ==" >&2
  if ((DRY_RUN)); then
    if [[ -f "$profile_path" ]]; then
      echo "  would reuse profile ${profile_path}" >&2
    else
      echo "  would export profile" >&2
    fi
    if ((scored >= expected)); then
      echo "  would reuse complete pretest ${stance_csv}" >&2
    else
      echo "  would resume pretest from ${scored}/${expected}" >&2
    fi
    echo "  would start discussion from 0/216" >&2
    return 1
  fi

  mkdir -p "${cond_dir}/formal_profiles" "${cond_dir}/formal_stances" "${cond_dir}/configs"
  if [[ -f "$profile_path" ]]; then
    echo "reuse profile ${profile_path}" >&2
  else
    export_profiles "$cond_dir" "$seed" "$name" "$lm" "$le" "$cm" "$ce" || return 1
  fi
  if ((scored >= expected)); then
    echo "reuse stance ${stance_csv} (${scored}/${expected})" >&2
  else
    echo "resume stance ${scored}/${expected}" >&2
    generate_stances "$cond_dir" "$seed" "$name" "$profile_path" || return 1
  fi
  validate_stances "$cond_dir" "$seed" "$name" "$stance_csv"
  echo "queue discussion ${name} seed=${seed}" >&2
  return 0
}

enqueue_job() {
  printf '%s|%s|%s|%s|%s|%s\n' "$1" "$2" "$3" "$4" "$5" "$6" >&3
}

prepare_worker() {
  local row lm le cm ce seed
  export AGENT_AGORA_GPU_PRIORITY=0
  echo "prepare worker pid=$$ gpu_priority=0" >&2
  for row in "${COMPOSITIONS[@]}"; do
    read -r lm le cm ce <<<"$row"
    for seed in "${SEEDS[@]}"; do
      if prepare_seed "$lm" "$le" "$cm" "$ce" "$seed"; then
        enqueue_job "$lm" "$le" "$cm" "$ce" "$seed" "$PREPARE_RESUME"
      fi
    done
  done
  echo "prepare worker done" >&2
}

run_queued_job() {
  local lm="$1" le="$2" cm="$3" ce="$4" seed="$5" resume_from="${6:-}"
  local name cond_dir
  name="$(slug "$lm" "$le" "$cm" "$ce")"
  cond_dir="${BATCH_ROOT}/${name}"
  echo "== ${name} seed=${seed}  discussion ==" >&2
  run_experiment "$cond_dir" "$seed" "$name" "$lm" "$le" "$cm" "$ce" "$resume_from" || true
}

run_worker() {
  local lm le cm ce seed resume_from
  export AGENT_AGORA_GPU_PRIORITY=1
  echo "discussion worker pid=$$ gpu_priority=1" >&2
  while IFS='|' read -r lm le cm ce seed resume_from; do
    run_queued_job "$lm" "$le" "$cm" "$ce" "$seed" "$resume_from"
  done
  echo "discussion worker done" >&2
}

PIPE=""
PREPARE_PID=""
RUN_PID=""
MPNET_PID=""
MPNET_OWNED=0
MPNET_PORT="${MPNET_PORT:-8766}"

wait_mpnet_server() {
  python - "$AGENT_AGORA_MPNET_URL" "${MPNET_PID:-}" <<'PY'
import json, os, sys, time, urllib.request
url = sys.argv[1].rstrip("/") + "/health"
pid = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else ""
for _ in range(180):
    if pid:
        try:
            os.kill(int(pid), 0)
        except OSError:
            print("mpnet server process exited", file=sys.stderr)
            raise SystemExit(1)
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("ok"):
            print(f"mpnet server ready: {payload}", file=sys.stderr)
            raise SystemExit(0)
    except Exception:
        time.sleep(1)
print("mpnet server did not become ready", file=sys.stderr)
raise SystemExit(1)
PY
}

start_mpnet_server() {
  if [[ -n "${AGENT_AGORA_MPNET_URL:-}" ]]; then
    echo "reuse AGENT_AGORA_MPNET_URL=${AGENT_AGORA_MPNET_URL}" >&2
    MPNET_OWNED=0
    wait_mpnet_server
    return
  fi
  export AGENT_AGORA_MPNET_URL="http://127.0.0.1:${MPNET_PORT}"
  echo "+ PYTHONPATH=src python -m agent_agora.measurement.embed_server --port ${MPNET_PORT}" >&2
  env PYTHONPATH=src python -m agent_agora.measurement.embed_server \
    --port "$MPNET_PORT" \
    --model sentence-transformers/all-mpnet-base-v2 \
    --revision e8c3b32edf5434bc2275fc9bab85f82640a19130 \
    --device cuda \
    --cache-dir models/sentence-transformers &
  MPNET_PID=$!
  MPNET_OWNED=1
  wait_mpnet_server
}

cleanup_pipeline() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$PREPARE_PID" ]]; then
    kill "$PREPARE_PID" 2>/dev/null || true
  fi
  if [[ -n "$RUN_PID" ]]; then
    kill "$RUN_PID" 2>/dev/null || true
  fi
  if ((MPNET_OWNED)) && [[ -n "$MPNET_PID" ]]; then
    kill "$MPNET_PID" 2>/dev/null || true
  fi
  [[ -n "$PREPARE_PID" ]] && wait "$PREPARE_PID" 2>/dev/null || true
  [[ -n "$RUN_PID" ]] && wait "$RUN_PID" 2>/dev/null || true
  ((MPNET_OWNED)) && [[ -n "$MPNET_PID" ]] && wait "$MPNET_PID" 2>/dev/null || true
  [[ -n "$PIPE" ]] && rm -f "$PIPE"
  exit "$rc"
}

run_pipeline() {
  PIPE="${BATCH_ROOT}/.ready.fifo"
  rm -f "$PIPE"
  mkfifo "$PIPE"
  trap cleanup_pipeline EXIT INT TERM
  start_mpnet_server || exit 1
  prepare_worker 3>"$PIPE" &
  PREPARE_PID=$!
  run_worker <"$PIPE" &
  RUN_PID=$!
  wait "$PREPARE_PID"
  wait "$RUN_PID"
  trap - EXIT INT TERM
  if ((MPNET_OWNED)) && [[ -n "$MPNET_PID" ]]; then
    kill "$MPNET_PID" 2>/dev/null || true
    wait "$MPNET_PID" 2>/dev/null || true
  fi
  rm -f "$PIPE"
}

ensure_fail_log
if ((DRY_RUN)); then
  for row in "${COMPOSITIONS[@]}"; do
    read -r lm le cm ce <<<"$row"
    for seed in "${SEEDS[@]}"; do
      prepare_seed "$lm" "$le" "$cm" "$ce" "$seed" || true
    done
  done
else
  run_pipeline
fi
echo >&2
if ((DRY_RUN)); then
  echo "dry-run only. failures log: ${FAILED_LOG}" >&2
else
  echo "done. failures: ${FAILED_LOG}" >&2
fi
