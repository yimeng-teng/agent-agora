# Agent Agora

Agent Agora studies how population composition affects political opinion
dynamics in simulated online discussions.

## Requirements

- Python 3.10+
- No external dependency or API key is required for the offline profile backend.
- The proposal's LaBSE stance measurement uses the optional `labse` dependency
  and downloads the `sentence-transformers/LaBSE` weights on its first scoring
  run. Install the dependency only when you are ready for that model download:

```bash
pip install -e '.[labse]'
```

See [Downloading LaBSE for Agent Agora](docs/labse_download.md) for the pinned
revision, storage estimate, explicit download command, and offline check.

## Run

From `agent-agora/`:

```bash
PYTHONPATH=src python -m agent_agora --config configs/example.json
```

The example simulates four political groups across six issues and writes
a timestamped archive under `outputs/completed/`. Edit `configs/example.json`
to change population sizes, issues, rounds, or the random seed.

## Synthetic US Profiles

Profiles are generated for each run instead of being loaded from SynthPAI. The
four values in `population` are exact counts, so they directly control the
liberal/conservative and moderate/extreme proportions. Every participant has
US nationality plus ethnicity, gender, age, household-income bracket,
education, region, and an assigned political group.

The local sampler defaults to the experiment seed. It uses a separate random
stream from discussion scheduling, so changing profile fields cannot change
who replies to whom. Set `profile_generation.seed` to generate a different
population without changing the discussion seed. `correlation_strength`
blends common demographic distributions with political-group-conditional
distributions: `0` removes those associations and `1` applies the full
configured association. The default `0.5` is intentionally moderate. These
weights are transparent assumptions in `personas/profiles.py`, not claims
about individual voters.

The default `template` backend makes no network calls:

```json
"profile_generation": {
  "backend": "template",
  "correlation_strength": 0.5
}
```

To let an LLM add a fictional name, occupation, background, personality, and
political rationale while preserving the sampled facts, use OpenRouter:

```json
"profile_generation": {
  "backend": "openrouter",
  "temperature": 0.8,
  "seed": 42001,
  "correlation_strength": 0.5
}
```

Copy `.env.example` to `.env` and fill in the OpenRouter values:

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

The CLI loads `.env` automatically without overriding variables already
exported by the shell. Use `--env-file PATH` for another file. Never put an API
key in JSON config. Each profile receives a deterministic generation seed.
Provider support for exact seeded generation varies, so
reproducibility-critical facts are sampled locally and the final profile is
archived. A resumed run restores profiles from its checkpoint rather than
calling the profile LLM again.

The ready-to-edit `configs/openrouter_pilot.json` keeps profile generation
offline and uses OpenRouter only for two posts and six replies:

```bash
PYTHONPATH=src python -m agent_agora --config configs/openrouter_pilot.json
```

## Pause and Resume

Press `Ctrl+C` to request a safe pause. The current thread finishes before the
checkpoint is written. A scheduled run can pause after a fixed number of
additional threads:

```bash
PYTHONPATH=src python -m agent_agora --config configs/example.json --pause-after-rounds 2
```

Resume with the paused directory or its `checkpoint.json`:

```bash
PYTHONPATH=src python -m agent_agora --resume outputs/paused/1116_143025_balanced_pilot_seed42
```

Archives use `MMdd_HHmmss` timestamps:

```text
outputs/
├── paused/MMdd_HHmmss_name_seedN/
│   ├── checkpoint.json
│   ├── config.json
│   └── manifest.json
└── completed/MMdd_HHmmss_name_seedN/
    ├── config.json
    ├── manifest.json
    └── result.json
```

Paused archives remain immutable after a resume, so the checkpoint and its
completed descendant can be audited through their shared `simulation_id`.

## Browse Posts and Replies

Start the local read-only archive viewer:

```bash
PYTHONPATH=src python -m agent_agora.web --output-root outputs --port 8000
```

Open `http://127.0.0.1:8000`. The viewer lists completed and paused runs,
filters threads by discussion topic, reconstructs nested replies, and shows
agent groups and stance values. It never modifies an archive.

## Test

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Pipeline

```text
population → pre-test → discussion → memory/reflection → opinion update
           → post-test → outcome classification → JSON
```

Outcomes are `assimilation`, `no_change`, and `contrast`.

## LaBSE Ideological Scores

Enable the proposal's [Chen et al. (2024)](https://doi.org/10.3389/fdata.2024.1330392)
measurement method with:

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

For each issue, Agent Agora embeds its paired liberal and conservative policy
anchors and constructs the axis as the mean of
`conservative_embedding - liberal_embedding`. It embeds all agents' answers in
batches and reports cosine similarity with the corresponding axis. Scores are
bounded by -1 and +1; negative values point toward the liberal anchor and
positive values toward the conservative anchor. The raw cosine endpoints are
mathematical bounds, so an anchor statement is not forced to score exactly -1
or +1. Axis embeddings are cached for the duration of the run.

When LaBSE measurement is enabled, the configured discussion model answers the
same standardized issue question before discussion and after all runs end.
Those answers and their scores are both archived. The default
`placeholder` backend remains available for fast, dependency-free regression
tests; it reads the deterministic test double's `[stance=...]` marker and must
not be used for research results.

## Discussion Topics

The topic catalog defines the six proposal issues in one place. Each entry
contains a neutral discussion prompt, a pre/post stance question, liberal and
conservative embedding anchors, and its Pew source question ID. The same topic
object drives stance statements, posts, and replies. Results store both the
initial and final stance statements.

## Code Layout

```text
src/agent_agora/
├── adapters/      # upstream repository boundaries
├── discussion/    # posts, replies, and opinion updates
├── domain/        # core data models
├── experiments/   # experiment runner
├── llm/           # model interface
├── measurement/   # stance and outcome measurement
├── memory/        # retrieval and reflection
└── personas/      # population construction
```

Agent Agora now owns synthetic profile generation; no SynthPAI profile data is
loaded by the experiment. SynthPAI remains only as a reference for the
Reddit-style interaction design. Generative Agents supplies the memory and
reflection design. Both upstream source trees remain unmodified.

The opinion updater remains a deterministic placeholder. Stance measurement is
configurable: the dependency-free placeholder supports tests, while the LaBSE
backend implements the proposal's embedding projection method.

The discussion backend defaults to the deterministic test double. To generate
posts and replies through OpenRouter using the same `.env`, add:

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

The adapter sends the persona, topic, relevant memories, and parent comment
through the shared prompt builders. Agents are instructed to finish near the
soft target, while the matching hard limit is also sent to the provider. A
response whose provider `finish_reason` is `length` is rejected instead of
archiving possibly truncated text. The archive viewer displays stored text
verbatim. Reflection text remains a deterministic placeholder. With LaBSE
measurement enabled, stance answers are generated through the configured model
and embedded locally.
OpenRouter uses `max_completion_tokens` by default. Its optional `HTTP-Referer`
and `X-Title` headers come from `OPENROUTER_SITE_URL` and
`OPENROUTER_APP_NAME`. To use different variables, set `model_env`,
`base_url_env`, or `api_key_env` in the relevant generation block; the resolved
base URL and key are never copied into the experiment config or archive. The
resolved model name is recorded in results so a run remains auditable.

OpenRouter requests ask the provider to return usage accounting. Completed
results and paused checkpoints store a top-level `billing` object with a
per-request ledger and totals for prompt, cached prompt, completion, reasoning,
and total tokens. `usage.cost` from OpenRouter is authoritative. If the provider
omits cost, Agent Agora estimates it from the three
`OPENROUTER_*_PRICE_PER_MILLION` variables and labels the record's
`cost_source` as `configured_prices`. These variables are a pricing snapshot;
update them before a run if OpenRouter changes its listed rates. The CLI prints
the final token and USD totals, and a resumed run carries forward all accounting
from its checkpoint.

