# Progress

Updated: 2026-12-10

## Completed

- Inspected the development host: AlmaLinux 10.3, Python 3.12.16, Intel Core i7-7500U with 2 cores / 4 threads, 15 GiB visible RAM, and no dedicated GPU exposed to this session.
- Confirmed Rust 1.100.1, Cargo 1.100.1, Node 22.23.4, Git 2.52.0, and Holochain CLI/conductor 0.7.2 are available; the wasm32-unknown-unknown target is installed. PyTorch, Safetensors, FastAPI, and Hugging Face tokenizers were not installed before project setup.
- Created this independent Git repository and established Phase 1 boundaries.
- Reviewed current PyTorch/Python install guidance, Safetensors serialization docs, Holochain 0.7 compatibility/validation docs, and primary research on FedAvg, gossip SGD, D-PSGD, DiLoCo-based decentralized training, collaborative inference, model merging, continual learning, and unlearning. See RESEARCH.md.
- Completed a Holochain hApp with immutable dataset, peer-profile, and contribution entries; dataset, peer, and parent-checkpoint lookup; WASM zomes; and packed DNA/hApp bundles.
- Added an initial local dashboard and JSON API. The Python standard-library server verifies a local checkpoint, binds to loopback, serves the dashboard, and exposes health, chat-style generation, and raw-prompt generation endpoints without adding dependencies or persisting prompts.
- Added local multi-agent contribution and aggregation plus automatic peer discovery/transport: Ed25519-signed content-addressed deltas, Holochain-authored peer profiles with a signed Ed25519-to-Holochain identity proof, HTTPS certificate pinning, replay-protected requests, explicit trust allowlists, bounded downloads, metadata/hash/tensor checks, deterministic uniform averaging, and a shared validation-loss regression gate. A same-host smoke round has now passed with two separate Holochain conductors and two contributor identities.
- Added a live connected-node count to the dashboard and `/api/health`. It includes the local peer node and (depending on mode) trusted or discovered peers that answer an authenticated, certificate-pinned status request while advertising the same base checkpoint. It measures peer reachability, not active optimizer steps; a stopped or expired peer service reports zero.
- Added an experimental open-membership peer mode: `peer run --open-network` and `peer sync --open-network` accept signed requests from valid peer profiles found in the shared Holochain DHT without hand-exchanged IDs. Open sync validates every bundle, downloads at most 10 per cycle, and limits the incoming directory to 2,000 bundles/512 MiB. It does not automatically aggregate or adopt updates. The verified two-conductor round used the closed allowlist mode; public open joining across separate machines remains unverified.
- Configured the pilot peer with a tailnet-only Tailscale Serve raw-TCP endpoint at `localhost-0.tail023305.ts.net:8443`. The Velveteen service listens on loopback and Serve forwards port 8443 within the tailnet; public Funnel is disabled. The conductor and peer service are currently running, and the dashboard status reports one connected node (the local node). A second-machine connection still needs to be tested.

## Current implementation status

Phase 1 proof of concept is implemented and exercised locally.

- Tokenizer: deterministic byte-level BPE, Unicode round trips, serialization, and immutable SHA-256 lineage ID.
- Model: configurable four-layer decoder Transformer with 1,288,640 parameters in the seed configuration.
- Dataset: CC0 original smoke fixture, deterministic 6/2 document split, source/license manifest, and split integrity checks.
- Training: 20 AdamW optimizer steps from random weights on CPU; cross-entropy, cosine schedule, gradient clipping, validation loss/perplexity, throughput and resource metrics.
- Checkpoint recovery: model, optimizer and RNG stored in Safetensors; JSON manifests are hashed; CLI resume path and test verified.
- Text generation: prompt generation with temperature, top-k and top-p sampling; output controls are sanitized for terminal display.
- Tests: 9 tests pass, including Unicode/BPE, dataset size caps and tamper detection, causal attention, generation, checkpoint recovery/resume, RNG restoration, checkpoint artifact tampering, and closed-peer self-authentication/remote allowlist enforcement.
- Holochain: the coordinator publishes and reads provenance, peer profiles, and contribution records by dataset or parent checkpoint. Peer clients verify both the Holochain author and Ed25519 profile proof before using discovered endpoints.
- Peer transport: `velveteen peer run` advertises a peer profile, serves HTTPS bundles, and polls for trusted contributions; `velveteen peer publish` publishes bundle metadata and stages its files; `velveteen peer sync` performs a one-time pull. A same-host smoke test with two independent Holochain 0.7.2 conductors completed profile publication, signed upload, DHT discovery, HTTPS download, and local aggregation. Separate-machine connectivity and production Holochain infrastructure remain unverified; Iroh relay/gossip timeouts appeared intermittently during the local run.
- Open joining: Added `velveteen peer join`, which publishes a Holochain-bound local signing identity at the shared HTTPS endpoint. The peer hub accepts bounded signed update uploads, stores content-addressed bundles, and serves them to discovered agents. The pilot onboarding page documents a local conductor setup. This is not a one-click installer; a real external participant joining across separate machines has not been demonstrated.
- Dashboard/API: added a local **Create identity & connect** action that creates a mode-600 Ed25519 key when needed, binds it to the local Holochain agent, and publishes the profile to the shared endpoint. Added an opt-in **Train Velveteen now** flow. When configured with a local dataset and conductor app token/URLs, the button trains on the user's machine and uploads the signed delta plus public provenance after explicit consent. The browser never receives the private key or app token; prompts and raw dataset text remain local. The model remains a small next-token prototype and is not chat fine-tuned.
- Dashboard pilot contribution (2026-12-10): two 10-step signed updates were produced from the bundled CC0 seed fixture and published from the local agent to the shared HTTPS peer endpoint, with dataset and contribution records authored to Holochain. The first upload attempt hit a stale peer process that predated the POST upload handler; restarting the peer from the current checkout and resuming the saved bundle completed publication. Both new bundles share the same agent ID and parent checkpoint, so they cannot form an aggregation round together. The two older distinct-agent DHT records do not currently have downloadable bundles locally; their published endpoint `https://127.0.0.1.nip.io:18443` has no listener on this host.
- Public pilot: added a GitHub Pages onboarding site and prepared the base checkpoint and hApp as direct release assets so participants can start from compatible artifacts.
- Onboarding data preparation (2026-12-11): clarified that `my-data.txt` is a user-created UTF-8 text file saved in the repository root, added a terminal creation example, explained that text may cover any topic, blank-line-separated documents, the minimum two unique examples, and the processed output directory.
- Collaboration: contributions use an explicit local Ed25519 identity key and are exported as Safetensors plus a signed JSON manifest. Aggregation requires at least two unique allowlisted agents sharing the same parent checkpoint and writes a new branch directory. The local smoke round used two separately keyed agents and passed the default validation-loss regression gate; this tiny fixture result is pipeline evidence, not a model-quality claim.

The host differs slightly from the original machine description: the observed CPU is Intel Core i7-7500U, and the OS reports AlmaLinux 10.3 (not i7-7600U / AlmaLinux 10.2). The installed runtime is Python 3.12.16 with glibc 2.39. The selected CPU PyTorch wheel reports CUDA unavailable.

## Decisions

- Use byte-level BPE with all 256 bytes as base tokens and versioned special tokens. This guarantees Unicode round trips without an unknown byte.
- Use a compact pre-norm decoder Transformer with rotary positions, causal multi-head self-attention, GELU feed-forward layers, and tied token/output embeddings.
- Keep all model dimensions configurable. The smoke configuration is intended to fit modest CPU memory.
- Use a fully original CC0 fixture for the first training smoke run. This is a pipeline fixture, not a meaningful foundation corpus.
- Keep tensor weights in Safetensors and checkpoint/training metadata in JSON.
- Use the installed Holochain 0.7.2 conductor/CLI with HDK 0.7.2 and HDI 0.8.2. The 0.7.1/0.8.1 combination exposed duplicate transitive Wasmer error types; matching the installed 0.7.2 crate family resolved the build and compiles against the current host toolchain.
- Keep peer artifacts outside Holochain. Peer profiles and contribution metadata are public DHT records; HTTPS downloaders pin the advertised certificate fingerprint. Closed mode additionally requires an explicit Ed25519 agent allowlist.
- Open peer mode verifies a Holochain-authored Ed25519 profile and signed requests but does not establish a person’s identity, prevent Sybil membership, or imply that a contribution is trustworthy. Downloaded deltas remain quarantined for local review; the service has basic concurrency and signed-agent quotas, but no distributed denial-of-service mitigation.
- Shared-endpoint storage simplifies volunteer joining but creates one availability point; Holochain metadata remains agent-authored and does not provide global model consensus. Profile discovery can lag up to one peer polling interval.
- Same-host local round: two isolated Holochain conductors and Ed25519 contributor identities completed a dashboard-driven contribution, signed HTTPS upload, DHT discovery, peer download, a second contribution, and manual aggregation. The candidate passed the default validation-loss gate on the original CC0 smoke fixture. This does not validate cross-machine connectivity, public hosting, or useful model quality.

## Actual metrics

Seed smoke run: 20 steps, batch size 4, context length 64, 5,120 input tokens by the configured token-count estimate, 1,288,640 parameters, PyTorch 2.15.0+cpu, two CPU threads.

- At step 10: training loss 4.9095, validation loss 5.1153, validation perplexity 166.55.
- At step 20: training loss 4.6936, validation loss 5.0150, validation perplexity 150.65.
- Throughput over the final 10-step interval: 3,692.7 tokens/second (project counter uses batch × context × steps).
- Process RSS at step 20: about 362.9 MiB; observed system RAM use was 47.9% of 15.26 GiB.
- Safetensors checkpoint ID: sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1.
- A generated sample is visibly nonsensical, as expected from 20 steps on a tiny fixture. These values are pipeline smoke metrics, not model benchmarks or evidence of useful language ability.
- Tests: 9 passed with pytest 9.2.0. `pip check` reports no broken requirements.
- The CLI resume command reopened the step-20 checkpoint and returned the same checkpoint ID and metrics without taking an additional optimizer step.
- The run now retains a copy of the exact dataset manifest alongside checkpoint metadata so the referenced provenance record remains available.
- Holochain validation: 2 Rust unit tests passed for valid records and malformed hash/split/count rejection.
- Holochain WASM build: `RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown --offline` passed.
- Holochain packaging: `hc dna pack holochain/dna` and `hc app pack holochain/happ` both passed. The bundles are `holochain/dna/velveteen.dna` and `holochain/happ/velveteen_network.happ`.
- Updated peer-enabled bundle IDs: DNA hash `uhC0kZSPtYH00viAcGdikuz7qu8aAWEVwfUNtLnFFXZJFQ5k9Ibxh`; DNA SHA-256 `085049e45dab7db377acb33a95fd2771d53a12820f6953a53ab40b530a034535`; hApp SHA-256 `d0435655b3c5cd214fa69c99aaa659e8a2453279bddac6a71a41b12cadf9d80b`.
- Runtime sandbox attempt failed with `Failed to bind iroh endpoint` / `Operation not permitted`; the limitation is the execution environment's socket permission, not a reported manifest or WASM validation error. `cargo fmt --all -- --check` was unavailable because `rustfmt` is not installed.
- Two-conductor smoke round: the coordinator downloaded the second contributor's signed bundle from the loopback HTTPS hub after discovering its Holochain metadata. Both contributions shared parent checkpoint `sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1`; aggregation produced candidate checkpoint `sha256:41b2c9877aa9249507fec942cfa768231b3580f65faccd87dc22b6aefdbf0bed`. On the tiny held-out fixture, parent validation loss was 5.013420 and candidate loss was 4.946033 (−1.344%); the configured maximum permitted regression is +2%. Iroh relay/gossip timeouts occurred intermittently, so repeatability across different hosts still needs validation.
- Dashboard pilot updates: on `data/processed/seed` (CC0-1.0, 6 training documents and 2 validation documents), each local run used 10 steps and reported training loss 4.461675, validation loss 4.788451, and perplexity 120.115. Both signed contribution IDs, `sha256:4a6d7a2a662655d37bf79c555c98d7a41e5d32e40537e14770b23b8b80b38e40` and `sha256:fcdba1573bf5f1316d418a0bf3fc67e3882f15e52aa6d5b89998b1e0f7f7b187`, target parent checkpoint `sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1` and come from the same agent. They have not been aggregated.

## Known issues

- The included fixture is not a broad training corpus; no larger openly licensed corpus has been prepared.
- The completed two-conductor demonstration ran on one host with temporary conductors and a loopback HTTPS hub. Inter-host Holochain discovery, public endpoint operation, and repeatability remain unverified; a production corpus and conversation-tuned model also remain future work.
- The latest dashboard updates are from one agent; the aggregator requires at least two unique agent IDs per round. Two older DHT contributions have distinct authors, but their published endpoint is not listening and their signed update files are absent from the local incoming directory. A new multi-agent aggregation round needs a reachable bundle from another agent.
- Checkpoints include optimizer state and CPU RNG states; the generated sample quality is very low and not benchmarked.
- Package versions are pinned for the initial CPU setup; accelerator variants for future GPU participants need separate lock profiles.

## Next steps

1. Prepare a larger openly licensed corpus with deterministic manifests and held-out evaluation data.
2. Repeat the two-conductor flow from separate machines on reachable Holochain bootstrap/relay infrastructure and measure reliability.
3. Package and document the clean-machine onboarding needed for an external participant to join the shared endpoint.
4. Specify and evaluate contribution compatibility, privacy, poisoning resistance, and aggregation policy.
5. Exercise the local dashboard with later checkpoints and refine the conversation prompt format as model quality improves.
6. Run larger signed multi-agent rounds and compare them against the local-only baseline on a fixed licensed holdout.
7. Stand up production Holochain bootstrap/relay infrastructure, package the local conductor/hApp setup, review public endpoint protections, then demonstrate an unaffiliated participant joining and contributing from a clean machine.
8. Retrieve a compatible signed update from a second distinct agent, aggregate it with one local contribution into a new candidate branch, and evaluate it before considering any base-checkpoint promotion.
