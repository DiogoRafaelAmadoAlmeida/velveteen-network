# Agent notes

## Project intent

Velveteen is a from-scratch, CPU-first decentralized language-model research project. Preserve the requirements in the root brief: initialize weights randomly, use no imported model weights, avoid hosted model APIs and llama.cpp/Ollama, track dataset provenance, keep neural computation outside Holochain, and do not claim global consensus or machine unlearning from rollback.

## Working rules

- Read PROGRESS.md and ARCHITECTURE.md before continuing implementation.
- Implement the smallest functional milestone and record measured outcomes in PROGRESS.md.
- Use only source material whose license and provenance have been recorded. Never use private conversations without explicit authorization.
- Keep model and optimizer artifacts in Safetensors; metadata belongs in JSON. Do not deserialize remote pickle files or execute remote code.
- Check every incoming update for architecture/tokenizer compatibility, hashes, signatures, finite values, size, and resource limits. Integrity is not a safety guarantee.
- Preserve branches and immutable checkpoint identifiers; never silently replace a published checkpoint.
- Treat Holochain as agent-centric authored data and validation, not a global model-state consensus service.
- Mark experimental and planned capabilities accurately. Do not invent metrics, tests, or training history.
- Run the requested tests and record exact results. Avoid unrelated file edits.
- Update PROGRESS.md at each meaningful milestone with status, decisions, actual metrics, issues, and next actions.

## Current boundary

Phase 1 is complete as a local proof of concept. Phase 2 now includes a compiled and packaged Holochain metadata hApp with integrity and coordinator zomes. An initial loopback-only local API/dashboard and a local signed-delta contribution/aggregation workflow are implemented. Contributions are exchanged manually; automatic peer transport/discovery, Holochain identity binding, a production corpus, and a multi-node conductor demonstration remain future work. Keep neural computation and large artifacts outside Holochain.
