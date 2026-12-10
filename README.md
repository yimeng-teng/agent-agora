# Agent Agora

**This is a research project for the course "ENG2001: English for Academic Purposes".**

Python 3.10+. Working directory: `agent-agora/`.

## Install

```bash
pip install -e .
```

Optional sentence-embedding dependency (MPNet):

```bash
pip install -e '.[mpnet]'
```

Weights: `python scripts/download_mpnet.py` (run before `local_files_only: true`).

## One run, in order

A single `python -m agent_agora --config …` executes every stage; there is no separate profile CLI.

| Step | What runs | Controlled by |
|------|-----------|----------------|
| 1 | Synthetic US agents (demographics + political group) | `population`, `profile_generation` |
| 2 | Pre-discussion stance answers + scores | `issues`, `stance_measurement`, `discussion_generation` (for answer text when not using placeholder) |
| 3 | Discussion (posts, replies, memory, reflection) | `issues`, `rounds_per_issue`, `replies_per_round`, `discussion_generation`, top-level `seed` |
| 4 | Post-discussion stance answers + scores | same as step 2 |
| 5 | Outcome labels + `result.json` | derived from steps 2–4 |

```text
population + profile_generation
  → agents
  → pre-test (stance)
  → discussion rounds (per issue)
  → post-test (stance)
  → JSON under outputs/
```

Fresh run: step 1 uses `profile_generation` (and `population`). **Resume** skips step 1 and reloads agents from the checkpoint.

## Synthetic profiles (step 1)

1. Set exact headcounts in `population` (four political groups; values are counts, not weights).

2. Profiles are always **local templates** (`profile_generation.backend` must be `template`): one **CCES complete-case respondent** per agent (weighted by survey `weight`, **without replacement**, `ideo5` matched to the political group, `caseid` retained). Names and `personality` are filled locally. Step 1 does **not** assign numeric issue stances; those come from later LLM answers + MPNet.

Default pool: `data/ces25_complete.csv.gz` (see `dev/05_ces25_processing.md`). Build or refresh:

```bash
PYTHONPATH=src python scripts/analyze_cces_completeness.py \
  --input data/CES25_Common.tab \
  --output ../dev/cces25_completeness_report.md \
  --write-complete data/ces25_complete.csv.gz
```

3. Optional tuning:
   - `profile_generation.cces_path`: override the complete-case file (default `data/ces25_complete.csv.gz`).
   - `profile_generation.seed`: defaults to experiment `seed`; change it to reshuffle demographics without changing discussion scheduling.

4. Run the experiment; profiles are embedded in the archive (`result.json` / checkpoint). To export agents only:

```bash
python scripts/export_profiles.py --config configs/pilot_p00.json --output path/to/profiles.json
```

Minimal profile block:

```json
"population": {
  "liberal_moderate": 3,
  "liberal_extreme": 2,
  "conservative_moderate": 3,
  "conservative_extreme": 2
},
"profile_generation": {
  "backend": "template",
  "cces_path": "data/ces25_complete.csv.gz"
}
```

## Run

Fully local discussion + placeholder stance (fast smoke test): copy settings from `configs/example.json` but set `discussion_generation.backend` to `placeholder` and `stance_measurement.backend` to `placeholder` if you want zero OpenRouter/MPNet.

Default command shape:

```bash
PYTHONPATH=src python -m agent_agora --config configs/example.json
```

`configs/example.json` — template profiles, OpenRouter discussion, MPNet stance, three issues.

`configs/openrouter_pilot.json` — template profiles, OpenRouter discussion only, one issue, smaller population:

```bash
PYTHONPATH=src python -m agent_agora --config configs/openrouter_pilot.json
```

Completed runs: `outputs/completed/MMdd_HHmmss_name_seedN/result.json`.

## OpenRouter

Required when `discussion_generation.backend` is `openrouter`.

Copy `.env.example` → `.env`:

```dotenv
OPENROUTER_API_KEY=your-key-here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openai/gpt-4.1-mini
OPENROUTER_SITE_URL=
OPENROUTER_APP_NAME=Agent Agora
```

CLI loads `.env` (shell exports win). `--env-file PATH` for another file. No API keys in JSON.

OpenRouter prices are versioned in `configs/openrouter_model_pricing.csv`. Each model must have input, cached-input, and output prices in USD per million tokens. Selecting an unlisted model, or loading a malformed pricing table, fails before any API request. Add a CSV row before using a new model.

Discussion block (merge into config):

```json
"discussion_generation": {
  "backend": "openrouter",
  "temperature": 0.2,
  "seed": 42,
  "limits": {
    "post_target_tokens": 140,
    "post_max_tokens": 180,
    "reply_target_tokens": 90,
    "reply_max_tokens": 120,
    "reflection_target_tokens": 140,
    "reflection_max_tokens": 180
  }
}
```

`discussion_generation.seed` is tied to the experiment `seed` for scheduling; profile sampling uses `profile_generation.seed` when set.

## Stance (steps 2 and 4)

The frozen scale is one canonical liberal/conservative pair per issue, taken from
`topics.py` (the same sentences used in stance prompts). Do not regenerate the older
10-pair LLM file unless you are intentionally creating a new measurement version.

The scorer rejects partial files and uses the pair difference for each issue as the
axis. Each issue is then centered and scaled so the liberal-anchor projection is `-1`
and the conservative-anchor projection is `+1`. `check_exported_stances.py` writes
both the raw cosine (`mpnet_raw`) and this calibrated score (`mpnet`). Existing
statements can be rescored without calling the LLM:

```bash
python scripts/check_exported_stances.py \
  --rescore-csv path/to/stances.csv \
  --output path/to/stances.json
```

```json
"stance_measurement": {
  "backend": "mpnet",
  "model": "sentence-transformers/all-mpnet-base-v2",
  "anchor_file": "configs/ideological_anchors.json",
  "anchor_sha256": "41778dc231c499ceacff378a5cc339f2ad7c69b2219dfe8582c7e10b23fa8118",
  "device": "cuda",
  "cache_dir": "models/sentence-transformers",
  "revision": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
  "local_files_only": true
}
```

Keeping this digest in experiment configs makes a changed anchor file fail fast instead
of silently changing the measurement scale. Regenerate or edit the anchors only as a
new measurement version, then review them and update the pinned digest deliberately.

Tests / offline discussion: `"backend": "placeholder"`. Reference: [Chen et al. (2024)](https://doi.org/10.3389/fdata.2024.1330392).

## Pause and resume

`Ctrl+C` — pause after the current thread.

```bash
PYTHONPATH=src python -m agent_agora --config configs/example.json --pause-after-rounds 2
PYTHONPATH=src python -m agent_agora --resume outputs/paused/1116_143025_balanced_pilot_seed42
```

`--resume` takes the paused directory or `checkpoint.json`. Continues from step 3; agents from step 1 are frozen.

## Archive viewer

```bash
PYTHONPATH=src python -m agent_agora.web --output-root outputs --port 8000
```

http://127.0.0.1:8000

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
