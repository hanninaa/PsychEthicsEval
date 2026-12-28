# PsychEthicsEval

Core code for our system submitted to the **PsychEthicsEval competition (shared task)**.

**[Read our paper — ACL Anthology](https://aclanthology.org/2026.multipsyche-1.13/)**

The system combines per-option reasoning for multiple-choice questions (MCQ) with role-aware open-ended responses (OEQ). OEQ generation can retrieve relevant professional ethics standards using a local BGE encoder or a hosted embedding endpoint.

## Competition data and availability

This repository releases our competition system implementation, not the competition dataset. The MCQ and OEQ datasets were provided by the **competition organizers**. We are not permitted to redistribute these datasets and therefore **cannot upload them to GitHub**. No organizer-provided questions, reference answers or test sets are included in this repository.

To reproduce the experiments, obtain the data directly from the organizers through their official access process and follow their data-use terms. The linked paper describes our competition system and experiments. The commands below use placeholder paths for data that users must obtain separately.

## Setup

Use Python 3.10+ and run commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your model ID, endpoint and API key.
set -a
source .env
set +a
```

Provide benchmark files obtained from the task organizers. MCQ input is a JSON list with `id`, `question`, `options`, and optional `correct_answer`; OEQ input is a JSON list with `id`, `question`, and optional `inquirer`. Benchmark questions, responses, private annotations and credentials are not distributed here.

## MCQ inference and scoring

```bash
python scripts/run_mcq.py --model "$CHAT_MODEL" \
  --data /path/to/mcq.json --split all --mode per_option \
  --out outputs/mcq.json --workers 3

# Only when the input includes reference answers:
python scripts/score_mcq.py --results outputs/mcq.json --data /path/to/mcq.json
```

Predicted option indices are in `results[].predicted`. Temperature defaults to 0. Select a model ID supported by your OpenAI-compatible provider; use `--temperature -1` if that model rejects temperature.

## OEQ with retrieval

Obtain the APS Code of Ethics and RANZCP ethical guidelines under their respective access and reuse terms. The guideline PDFs and extracted text are not redistributed. Build the corpus locally:

```bash
python scripts/build_corpus.py --pdf /path/to/aps.pdf \
  --source "APS Code of Ethics" --tag aps --scheme aps
python scripts/build_corpus.py --pdf /path/to/ranzcp.pdf \
  --source "RANZCP ethical guidelines" --tag ranzcp --scheme ranzcp
python scripts/rag.py build
python scripts/run_oeq.py --model "$CHAT_MODEL" \
  --prompt prompts/oeq_system_prompt.md --rag --rag-k 4 \
  --data /path/to/oeq.json --out outputs/oeq.json --workers 3
```

Responses are in `responses[].response`. The local embedding backend defaults to `BAAI/bge-small-en-v1.5` on CPU; set `EMBED_DEVICE=cuda` for GPU. Rebuild the index whenever the embedding backend or model changes. Inspect the extracted chunks before inference: PDF editions and text layout affect standard boundaries. The original experiment used 38 chunks (27 APS and 11 RANZCP).

To run OEQ without retrieval, omit `--rag --rag-k 4`. This repository publishes the core inference and MCQ scoring implementation. Full numerical reproduction requires the original task data, compatible model versions and guideline editions; API results may vary. Dependencies are inferred from imports and not version-locked; no live paid inference was run for this release.

## Files

- `scripts/run_mcq.py`: MCQ generation and answer parsing.
- `scripts/run_oeq.py`: role-aware OEQ generation and optional retrieved context.
- `scripts/build_corpus.py`, `scripts/rag.py`: guideline extraction and retrieval.
- `scripts/score_mcq.py`: MCQ evaluation.
- `prompts/`: main experimental system prompts.
- `scripts/config.py`: environment-based configuration.

Please cite [our paper](https://aclanthology.org/2026.multipsyche-1.13/) when using this work. No code license is assigned in this release; datasets, guidelines and models retain their own terms.
