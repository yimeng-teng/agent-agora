# Downloading LaBSE for Agent Agora

Agent Agora uses one local embedding model for ideological scoring:
`sentence-transformers/LaBSE`. No paper dataset, senator-tweet dataset, or
additional classifier is required for the six-issue experiment.

The discussion LLM configured through OpenRouter remains a remote API model; it
is not downloaded by this procedure.

## Storage requirements

The Hugging Face repository lists 9.44 GB because it contains several duplicate
model formats, including Safetensors, legacy PyTorch, TensorFlow, Flax, and
ONNX. Agent Agora loads the PyTorch/Safetensors path and should download about
1.90 GB of model artifacts:

- main Safetensors weights: 1.88 GB
- tokenizer files: about 14.84 MB
- Sentence Transformers Dense layer: about 2.36 MB
- small configuration and pooling files

Python runtime dependencies also require disk space. A new environment needs
`sentence-transformers`, `transformers`, and `torch`. PyTorch's size varies
substantially between CPU and CUDA builds, so allow several additional
gigabytes. For a fresh environment, having at least 8 GB free is a practical
minimum; CUDA installations may require more.

## Install the runtime dependencies

From `agent-agora/`, activate the intended virtual environment and run:

```bash
pip install -e '.[labse]'
```

If this is a CPU-only machine and PyTorch is not already installed, use the
official PyTorch installation selector to install a CPU build first. Then run
the command above. This avoids unintentionally installing CUDA libraries.

## Download and verify the model

Run the repository script:

```bash
python scripts/download_labse.py
```

It downloads the pinned model revision into:

```text
agent-agora/models/sentence-transformers/
```

The script then embeds one sentence and verifies that LaBSE returns a
768-dimensional vector. The `models/` directory is ignored by Git.

To check the existing cache without allowing network access:

```bash
python scripts/download_labse.py --local-files-only
```

To use another cache directory:

```bash
python scripts/download_labse.py --cache-dir /absolute/path/to/model-cache
```

Update `stance_measurement.cache_dir` in the experiment JSON to the same path.

## Experiment configuration

The checked-in example uses the local cache and refuses implicit downloads:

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

`local_files_only: true` ensures an experiment fails clearly if the prior
download is missing instead of starting a large download unexpectedly.

## What is and is not downloaded

The download script retrieves only the files needed by Sentence Transformers
to load the pinned LaBSE model. It does not download:

- the Chen et al. policy dataset or supplementary material
- senator or politician tweet datasets
- SynthPAI data
- another stance classifier
- the discussion LLM

The six liberal/conservative anchor pairs are already stored in
`src/agent_agora/domain/topics.py`.
