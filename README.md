# Agent Agora

Python 3.10+. Working directory: `agent-agora/`.

## Install

```bash
pip install -e .
```

Optional LaBSE dependency:

```bash
pip install -e '.[labse]'
```

Weights: [docs/labse_download.md](docs/labse_download.md) (run download before `local_files_only: true`).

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

2. Choose `profile_generation.backend`:
   - **`template`** — local sampler only; background/voice from templates; no network.
   - **`openrouter`** — same locked facts, then one LLM call per agent for background, voice, and outlook; needs `.env`. Names stay locked.

Demographics are drawn as **one recoded ACS PUMS adult** (age, education, income, occupation, household, region, urbanicity, ethnicity stay on the same row). Communication traits are independent. Display names are fictional, matched to ethnicity, and unique **inside one run**.

Build or refresh the extract:

```bash
# After unzipping 2023 ACS 1-year person/household CSVs locally:
python scripts/prepare_acs_pums.py --from-dir /path/to/pums_csv
# Tests/offline stand-in only:
python scripts/prepare_acs_pums.py --fixture
```

3. Optional tuning:
   - `correlation_strength` (default `0.5`): reweight ACS rows toward group-typical margins (`0` = ACS weights only).
   - `profile_generation.seed`: defaults to experiment `seed`; change it to reshuffle demographics without changing discussion scheduling.
   - `profile_generation.acs_path`: override the packaged extract.

4. Run the experiment; profiles are embedded in the archive (`result.json` / checkpoint), not written as a standalone file first.

Minimal offline profile block:

```json
"population": {
  "liberal_moderate": 3,
  "liberal_extreme": 2,
  "conservative_moderate": 3,
  "conservative_extreme": 2
},
"profile_generation": {
  "backend": "template",
  "correlation_strength": 0.5
}
```

### CCES complete-case screening (optional)

After downloading CCES Common Content locally (for example `CCES24_Common_OUTPUT_vv_topost_final.csv` under `data/cces/`, gitignored):

```bash
python scripts/analyze_cces_completeness.py \
  --input data/cces/CCES24_Common_OUTPUT_vv_topost_final.csv \
  --output ../dev/cces_completeness_report.md \
  --write-complete data/cces/cces24_complete.csv.gz
```

The report lists the complete-row share, missing counts per required column, and weighted balance checks for gender, partisanship (`pid7`), ideology (`ideo5`), and race (full sample vs complete cases). Rows with refusal/skip codes (7–9, etc.) count as missing.

LLM-enriched profiles (add `.env`, then):

```json
"profile_generation": {
  "backend": "openrouter",
  "temperature": 0.8,
  "seed": 42001,
  "correlation_strength": 0.5
}
```

## Run

Fully local discussion + placeholder stance (fast smoke test): copy settings from `configs/example.json` but set `discussion_generation.backend` to `placeholder` and `stance_measurement.backend` to `placeholder` if you want zero OpenRouter/LaBSE.

Default command shape:

```bash
PYTHONPATH=src python -m agent_agora --config configs/example.json
```

`configs/example.json` — template profiles, OpenRouter discussion, LaBSE stance, six issues.

`configs/openrouter_pilot.json` — template profiles, OpenRouter discussion only, one issue, smaller population:

```bash
PYTHONPATH=src python -m agent_agora --config configs/openrouter_pilot.json
```

Completed runs: `outputs/completed/MMdd_HHmmss_name_seedN/result.json`.

## OpenRouter

Required when `profile_generation.backend` or `discussion_generation.backend` is `openrouter`.

Copy `.env.example` → `.env`:

```dotenv
OPENROUTER_API_KEY=your-key-here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openai/gpt-4.1-mini
OPENROUTER_INPUT_PRICE_PER_MILLION=0.40
OPENROUTER_CACHED_INPUT_PRICE_PER_MILLION=0.10
OPENROUTER_OUTPUT_PRICE_PER_MILLION=1.60
OPENROUTER_SITE_URL=
OPENROUTER_APP_NAME=Agent Agora
```

CLI loads `.env` (shell exports win). `--env-file PATH` for another file. No API keys in JSON.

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

```json
"stance_measurement": {
  "backend": "labse",
  "model": "sentence-transformers/LaBSE",
  "device": "cpu",
  "cache_dir": "models/sentence-transformers",
  "revision": "836121a0533e5664b21c7aacc5d22951f2b8b25b",
  "local_files_only": true
}
```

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