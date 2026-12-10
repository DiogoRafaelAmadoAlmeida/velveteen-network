# Velveteen Network

Velveteen is an open research project for building a small language model from random initialization and studying how independently operated devices can evolve compatible model branches. An initial Holochain hApp coordinates provenance and contribution metadata; distributed model coordination remains future work. No pretrained model, pretrained weights, hosted model API, Ollama, or llama.cpp is used.

The first implementation is a CPU-first research prototype. It contains an independently trained byte-level BPE tokenizer, a hand-written decoder-only Transformer in PyTorch, a local next-token training loop, safe tensor checkpoints, and a reproducible dataset preparation command. The first run uses a small original CC0 text fixture to validate the pipeline; it is not evidence of useful general language ability.

## Current status

The local Phase 1 proof of concept and a metadata-only Phase 2 Holochain hApp are implemented. The hApp has dataset provenance and model contribution entries, deterministic integrity validation, dataset-indexed contribution links, and compiled WASM bundles. It does not provide peer artifact transport, distributed aggregation, a dashboard, a production corpus, or a multi-node demonstration. The tiny seeded model is an experiment and will not perform like a modern chatbot. See PROGRESS.md for measured results and unfinished items.

## Quick start

Requirements: Python 3.12 or newer, a C/C++ runtime supported by PyTorch, and the CPU PyTorch wheel and its runtime dependencies.

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.lock
    python -m pip install -e .

Prepare the bundled original fixture:

    velveteen prepare-dataset data/examples/seed.txt data/processed/seed --source "Velveteen original seed fixture" --license CC0-1.0

Train the tokenizer and a small randomly initialized model:

    velveteen train --dataset data/processed/seed --output artifacts/seed-run --steps 20 --vocab-size 320

Generate a short sample:

    velveteen generate --run artifacts/seed-run --prompt "Velveteen Network"

## Local dashboard and API

Start the browser dashboard with the local checkpoint:

    velveteen serve --run artifacts/seed-run --port 8000

Open <http://127.0.0.1:8000>. Stop the server with Ctrl-C. The server verifies and loads the checkpoint at startup, binds only to `127.0.0.1`, and uses Python's standard-library HTTP server; no additional package is required. Prompts are processed locally. The conversation transcript stays in browser memory and is not saved by the server.

The dashboard offers a chat-style view, but the model is only trained for next-token prediction, not conversation. Its short smoke-training run can produce incoherent replies. The browser sends the recent transcript with each request; generation uses only the last tokens that fit the checkpoint's context window. Starting a new conversation clears the browser transcript.

The JSON API is served from the same origin:

- `GET /api` lists endpoints and limits.
- `GET /api/health` reports the loaded checkpoint and model configuration.
- `POST /api/chat` accepts `{"message":"...","history":[]}` and returns a generated `reply`.
- `POST /api/generate` accepts `{"prompt":"..."}` and returns generated `text`.

Generation options such as `max_new_tokens`, `temperature`, `top_k`, `top_p`, and `seed` are optional on both POST endpoints. Request sizes and token counts are bounded. The server does not enable CORS or listen on a network interface.

Run component tests:

    python -m pytest

## Holochain hApp

The hApp requires Holochain CLI/conductor 0.7.2, Rust, and the `wasm32-unknown-unknown` target. It pins the matching HDK 0.7.2 and HDI 0.8.2 crates. From the repository root:

    cargo test --workspace --locked
    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown
    hc dna pack holochain/dna
    hc app pack holochain/happ

The coordinator zome exposes `publish_dataset_provenance`, `get_dataset_provenance`, `publish_model_contribution`, and `get_model_contributions_for_dataset`. Contributions must reference a published dataset record with the matching content ID. Holochain carries small public metadata and its authored action signatures. Dataset text, model weights, optimizer state, and update files remain local artifacts; the hApp records their hashes and does not verify their contents.

The default configuration is intentionally small for a CPU-only demonstration. Use --help for configuration options. A tiny corpus and a few optimizer steps only prove that initialization, training, checkpointing, recovery, and generation work; they do not establish benchmark quality.

## Research and governance

- Training inputs require a source and license record. Do not feed private user conversations into the pipeline without explicit authorization.
- Every checkpoint uses Safetensors for tensors and JSON for metadata. Never load an untrusted pickle checkpoint.
- A signed contribution proves who signed a byte sequence; it does not prove that the update is safe, private, or beneficial.
- A checkpoint rollback restores an earlier parameter state. It does not guarantee machine unlearning.
- The initial tokenizer identity is derived from its serialized vocabulary and merges. A model run refuses tokenizer mismatch.
- Neural updates remain local artifacts. The initial Holochain layer carries small authored metadata records and validation/index links, not model tensors or datasets.

Read ARCHITECTURE.md, TRAINING.md, SECURITY.md, RESEARCH.md, and ROADMAP.md before extending the protocol.
