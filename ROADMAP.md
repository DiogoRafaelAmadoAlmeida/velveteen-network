# Roadmap

## Phase 1 — Birth of Velveteen

- [x] Inspect host and create an independent repository.
- [x] Implement byte-level tokenizer and immutable lineage identifier.
- [x] Prepare and manifest a small legally clear initial fixture.
- [x] Implement configurable decoder Transformer and generation.
- [x] Implement deterministic CPU training and safe checkpoint recovery.
- [x] Run tests and train a randomly initialized seed checkpoint.
- [x] Record measured training metrics and model limitations.

## Phase 2 — Birth of Velveteen Network

- [x] Select a supported stable Holochain release and Rust crate set from the compatibility table.
- [x] Create integrity and coordinator zomes for authored dataset and model contribution metadata.
- [x] Validate identifier formats, provenance fields, immutable entries, published-dataset references, and index links.
- [x] Add metadata references to content-addressed artifacts without putting their bytes on the DHT.
- [x] Bind Ed25519 contribution identities to Holochain profile authors with a proof signed by both key identities.
- [x] Add Holochain peer discovery and certificate-pinned HTTPS artifact transport outside the DHT.
- [x] Add an experimental open-membership peer mode based on valid Holochain-discovered identity profiles, with bounded downloads and manual update adoption.
- [x] Add a local `peer join` flow that binds a participant's signing key to their Holochain agent and shared HTTPS endpoint.
- [x] Add bounded signed contribution uploads to the shared peer hub, so each volunteer does not need to expose an inbound server.
- [x] Add an opt-in dashboard action that trains locally and uploads a signed update with public provenance metadata.
- [ ] Demonstrate two independent local conductors.

## Phase 3 — Decentralized training

- [x] Specify deterministic signed delta bundles and uniform-mean aggregation.
- [x] Add compatibility, signature, non-finite, size, update-norm, and shared-evaluation checks.
- [x] Implement local training contributions and synchronous multi-agent aggregation as a local workflow.
- [ ] Compare against a local-only baseline on a fixed, licensed data split.
- [ ] Add branch conflict handling and asynchronous experiments.

## Phase 4 — Versioned neural evolution

- [ ] Add immutable lineage manifests, branching, import/export, and rollback.
- [ ] Add independent candidate evaluation and contribution quarantine.
- [ ] Investigate model merging only for compatible architectures and common lineage.
- [ ] Evaluate adapters as optional contribution artifacts, never as a replacement for foundation training.

## Phase 5 — Controlled continuous learning

- [ ] Add evaluation suites, retention checks, regression alerts, and resource-aware scheduling.
- [ ] Compare continual-learning methods and data-replay baselines.
- [ ] Establish opt-in data governance and reproducible contribution approval policies.
- [ ] Investigate privacy-preserving updates and their communication/utility trade-offs.
- [ ] Explore collaborative inference and heterogeneous hardware allocation.

## Phase 6 — Public release

- [x] Add an initial loopback-only dashboard and local JSON API.
- [x] Expose the experimental pilot peer service through Tailscale Funnel while keeping the Velveteen listener on loopback.
- [x] Publish a static public onboarding page and seed-checkpoint release assets.
- [ ] Operate shared public Holochain bootstrap and relay infrastructure.
- [ ] Complete a public peer endpoint review, including abuse controls beyond the current per-agent and concurrency limits.
- [ ] Add a one-click desktop installer and local conductor onboarding.
- [ ] Demonstrate multi-node join, peer discovery, signed transfer, and locally reviewed aggregation.
- [ ] Publish technical documentation and a research report.
- [ ] Consider artifact publication only after explicit authorization.

## Research gates

- No claim of useful general language ability from the seed fixture.
- No claim of safe/beneficial updates from signatures or hashes.
- No claim that rollback is machine unlearning.
- No claim that Holochain gives global consensus.
- No external model, dataset, or checkpoint is published without licensing and authorization review.
