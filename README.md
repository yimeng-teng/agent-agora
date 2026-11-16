# Agent Agora

Agent Agora studies how population composition affects political opinion
dynamics in simulated online discussions.

## Requirements

- Python 3.10+
- No external dependency or API key is required for the offline profile backend.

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
political rationale while preserving the sampled facts, use any
OpenAI-compatible chat-completions endpoint:

```json
"profile_generation": {
  "backend": "openai_compatible",
  "model": "YOUR_MODEL_NAME",
  "base_url": "https://api.openai.com/v1",
  "api_key_env": "OPENAI_API_KEY",
  "temperature": 0.8,
  "seed": 42001,
  "correlation_strength": 0.5
}
```

Set the named environment variable before running. Do not put an API key in
the config. Each profile receives a deterministic generation seed. Provider
support for exact seeded generation varies, so reproducibility-critical facts
are sampled locally and the final profile is archived. A resumed run restores
profiles from its checkpoint rather than calling the profile LLM again.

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

The current LLM, stance scorer, and opinion updater are deterministic
placeholders. They can be replaced through their interfaces without changing
the experiment runner.

Discussion prompt builders define strict semantic output budgets: new posts
must fit within 180 tokens, replies within 120 tokens, and private reflections
within 180 tokens. Agents are told to select one main point and complete it
inside the budget. The archive viewer displays the stored text verbatim and
does not silently truncate it. A future real-model adapter should also pass the
matching value as its provider-side output-token cap, as a backstop rather than
as the primary shortening mechanism.

