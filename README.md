# Agent Agora

Agent Agora studies how population composition affects political opinion
dynamics in simulated online discussions.

## Requirements

- Python 3.10+
- No external dependency or API key is required for the current skeleton.

## Run

From `agent-agora/`:

```bash
PYTHONPATH=src python -m agent_agora --config configs/example.json
```

The example simulates four political groups across six issues and writes
a timestamped archive under `outputs/completed/`. Edit `configs/example.json`
to change population sizes, issues, rounds, or the random seed.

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

SynthPAI supplies profile data and the Reddit-style interaction design.
Generative Agents supplies the memory and reflection design. Agent Agora owns
the orchestration, interfaces, measurement, and result schema; both upstream
source trees remain unmodified.

The current LLM, stance scorer, and opinion updater are deterministic
placeholders. They can be replaced through their interfaces without changing
the experiment runner.

