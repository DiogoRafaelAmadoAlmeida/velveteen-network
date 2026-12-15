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
- [x] Add Holochain peer discovery, identity binding, and public contribution metadata.
- [x] Implement bounded Holochain remote-call transfer of signed update chunks between online conductors; keep model files on local disks.
- [x] Add an experimental open-membership peer mode based on valid Holochain-discovered identity profiles, with bounded transfers and manual update adoption.
- [x] Add a local `peer join` flow that binds a participant's signing key to their Holochain agent.
- [x] Add an opt-in dashboard action that trains locally and publishes signed update metadata; `peer run` responds to peer transfer requests.
- [ ] Verify Holochain-only transfer between two independent machines and exercise relay fallback.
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
- [x] Keep the browser dashboard/API on loopback; model update transfer uses Holochain remote calls between conductors.
- [x] Publish a static public onboarding page and seed-checkpoint release assets.
- [ ] Operate shared public Holochain bootstrap and relay infrastructure.
- [ ] Review open-network abuse controls beyond current chunk, concurrency, and storage limits.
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

## Resilient checkpoint synchronization

- [x] Verify lineage and synchronize complete checkpoints through the opt-in Holochain hApp.
- [x] Validate independent Linux and Apple Silicon recovery with non-voting observers on native CI.
- [ ] Enroll the participant-owned Linux and Mac pair in parallel and verify recovery after a physical restart.
- Follow up with signed policy rotation, broader provider discovery, recovery drills and measurements under sustained peer churn.
