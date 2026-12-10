# Training

## Data policy and preparation

Do not train on private user conversations without explicit authorization. Use a corpus with a recorded license and source. The bundled fixture is original project text released under CC0-1.0 and exists only to smoke-test the pipeline.

Preparation normalizes Unicode to NFC, removes disallowed control characters, trims empty documents, exact-deduplicates text, deterministically splits documents, and emits train/validation text plus a JSON manifest with SHA-256 digests. Near-duplicate removal, language identification, content filtering, and scale-out streaming are not yet implemented.

## Tokenizer

The tokenizer starts from all 256 byte values, so every UTF-8 string remains representable. It learns byte-pair merges from the training split only, uses stable frequency and byte-order tie breaking, and never modifies a saved vocabulary. The serialized tokenizer hash is its immutable lineage ID; changing merges creates a new ID and requires a separately compatible model.

## Model

The initial model is a decoder-only Transformer implemented from PyTorch layers and tensor operations. Its embedding size, number of layers, attention heads, context length, vocabulary size, dropout, and feed-forward multiplier are configurable. The default CPU smoke configuration is small and should be increased only after profiling.

## Run behavior

Training is seeded and CPU-first. It uses shifted next-token prediction, cross-entropy, AdamW, gradient accumulation, clipping, warmup followed by cosine decay, validation loss, perplexity, and tokens/second. Training windows are sampled from the train token stream. A run stores configuration, manifest/tokenizer IDs, step and metrics, safe model and optimizer tensors, batch-sampling state, and PyTorch's global CPU RNG state.

Checkpoint save is atomic within the output directory. Resume validates model and tokenizer compatibility before restoring model and optimizer state. Deterministic behavior depends on PyTorch/kernel/runtime versions and is not guaranteed bit-for-bit across machines.

## Interpreting early runs

The included fixture is small, repetitive and not representative. A declining fixture loss means only that the pipeline can learn that fixture. Do not report its generation as general language competence or compare it against commercial models. Meaningful evaluation requires an openly licensed corpus, held-out split, documented compute budget, and repeated baselines.
