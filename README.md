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
`outputs/example_run.json`. Edit `configs/example.json` to change population
sizes, issues, rounds, or the random seed.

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

