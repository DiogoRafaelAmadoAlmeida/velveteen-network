# Architecture

## Design goals

Velveteen starts as a local-first model trained from random initialization. The first machine is CPU-only, so the first configuration is small and makes no performance claims. The dimensions are configuration data, not baked into the implementation.

## Phase 1 data path

1. A local dataset preparation step removes invalid controls, normalizes Unicode to NFC, exact-deduplicates documents, and makes deterministic document-level train/validation splits.
2. A manifest records the input hash, source, license expression, split hashes, counts, and preparation settings.
3. Byte-level BPE is trained deterministically on the training partition only. Base symbols are the 256 byte values; each learned merge is an append-only vocabulary item.
4. The model embeds token IDs, applies rotary positions and causal multi-head self-attention, then a GELU MLP with pre-normalization and residual paths. Input/output token embeddings are tied.
5. Training minimizes shifted next-token cross entropy. AdamW, warmup/cosine decay, gradient accumulation, clipping, validation loss, perplexity, and throughput metrics are local.
6. Safetensors hold model weights and optimizer tensors. A JSON manifest holds model configuration, tokenizer lineage ID, optimizer progress, random generator state reference, data-manifest hash, and parent checkpoint IDs.
7. Generation uses temperature, top-k, and top-p sampling and truncates context to the configured window.

The implementation uses PyTorch for tensor math and autograd, but model layers, data handling, tokenization, training, sampling, and checkpoint structure are written specifically for this project.

## Local dashboard and API

`velveteen serve` loads and verifies one local Safetensors checkpoint, then serves a same-origin browser dashboard and JSON API from Python's standard-library HTTP server. The server binds to `127.0.0.1` only. It exposes health metadata, raw-prompt generation, and chat-style generation over a caller-supplied recent transcript. It does not persist prompts or transcript state, enable cross-origin access, or call a hosted model service. The browser keeps transcript state in memory and sends it only to the loopback API. Optional local Holochain settings enable a dashboard action that creates a mode-600 Ed25519 signing key when needed, binds it to the local conductor agent, and publishes its public profile to the shared endpoint. A second opt-in action starts a bounded local training job after explicit consent. Dataset paths, app tokens, and signing keys remain in local files and are never submitted by the browser. The dashboard's node count comes from a local status file written by `velveteen peer run`; it includes the local node and trusted peers in closed mode, or discovered peers in open mode, that pass an authenticated HTTPS status check and share the peer's base checkpoint. It reports peer-service reachability, not active optimizer steps.

The dashboard is an interface for experimenting with text generation, not evidence that the model can hold a conversation. The prototype model is trained for next-token prediction on a tiny fixture and is not instruction tuned. Its replies may be incoherent; the recent transcript can also exceed the model's short context and be truncated by generation.

## Model lineage

A checkpoint is identified by the digest of its canonical JSON metadata and tensor files. A contribution should name parent checkpoint IDs, architecture version, tokenizer lineage, data provenance, training settings, and evaluation results. Branches remain distinct until an evaluation policy explicitly adopts a candidate. Rollback selects a previous immutable checkpoint; it does not erase knowledge from other copies.

## Planned network shape

The Holochain 0.7 hApp stores authored dataset-provenance, peer-profile, and model-contribution records. Integrity validation enforces schema versions, SHA-256 identifier syntax, bounded provenance fields, nonempty splits/training metadata, immutable entries, and that each contribution references a valid published dataset record with the same content ID. Parent-checkpoint, dataset, and peer-profile indexes support lookup. Peer profiles name an HTTPS endpoint and TLS fingerprint, and an Ed25519 proof signs the profile together with the Holochain agent key. Peer clients verify the Ed25519 proof and require the Holochain action author to match that signed key before using the profile. The zomes store hashes and small public metadata only; they do not receive model weights, optimizer state, or datasets. Neural computations run outside zome execution. Holochain's agent-centric validation does not create universal consensus, so participants may keep divergent branches.

## Initial decentralized protocol hypothesis

The initial local collaboration workflow implements synchronous local training from a common parent, signed Ed25519 delta bundles, and a deterministic uniform mean over an explicitly allowlisted set of contributions. Each contribution records its parent checkpoint, model configuration, tokenizer lineage, dataset provenance hashes, local training settings, and delta hash. The aggregator verifies signatures and compatibility, enforces artifact and update-norm limits, rejects non-finite or malformed tensors, and compares the candidate to its parent on a prepared validation split. Accepted output is a new checkpoint branch; the parent is not overwritten.

The peer service discovers contribution records through Holochain and transfers bundle files over HTTPS. Requests use Ed25519 signatures, timestamps, replay-protected nonces, and the certificate fingerprint in the Holochain-authored profile. Closed mode additionally requires an explicit allowlist. In the pilot's shared-endpoint arrangement, a participant can publish a profile that points to the common peer hub and upload without exposing an inbound listener on their own machine. `POST /v1/contributions/<id>` accepts a bounded envelope with manifest length, signed manifest, and Safetensors update; it verifies the request signature, bundle signature/hash/content ID, contributor identity, and parent checkpoint before storing the content-addressed files. Uploads are limited to two in flight and share the server's signed-agent request quota. The hub is a storage/availability service, not a model authority or Holochain consensus node. Experimental open mode accepts any peer with a currently valid, discoverable profile in the same Holochain DHT; it downloads at most ten bundles per sync cycle and caps the incoming directory at 2,000 bundles/512 MiB. A `/v1/status` request uses the same authentication and certificate pinning to confirm that a peer service is online on the same base checkpoint. The peer node writes its live connected-node count to a local status file for the dashboard. A received bundle is checked against its Holochain author and metadata, signed manifest, hashes, parent checkpoint, model configuration, tensor bounds, and update norm before it is saved. Downloading never adopts the update: local aggregation still decides which agent IDs to include and whether to accept the resulting branch. A valid signature and passing one validation split do not prove that an update is safe or broadly beneficial. Update artifacts may reveal training information. A same-host two-conductor smoke round completed; cross-machine discovery and transfer still need validation.

The new public onboarding page and `velveteen peer join` command provide a documented join path, but not a one-click install. Participants still need to set up a Holochain conductor, install the matching hApp, use the same Holochain network/bootstrap/relay services, obtain the common base checkpoint, create a local dataset and signing identity, and configure their dashboard to connect to the local app API. In the shared-endpoint mode they do not have to run an inbound peer server. A same-host smoke round completed with two temporary conductors; cross-machine discovery and transfer still need validation. A packaged installer and production Holochain infrastructure are still outstanding.

## Established ideas and project hypotheses

Established: decoder Transformers, rotary embeddings, causal attention, byte-level subword merging, local SGD, federated averaging, decentralized gossip optimization, content-addressed storage, public-key signatures, and branching version history.

Research hypotheses to test: whether small synchronous rounds and explicit branch comparison are a useful way to evolve a randomly initialized LM on heterogeneous volunteer hardware; which validation and retention tests can reject harmful updates at low cost; and whether contribution provenance improves auditability without central ownership. These are hypotheses, not established novel algorithms.
