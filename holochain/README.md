# Holochain metadata hApp

This hApp records public dataset provenance, signed peer identity profiles, and model contribution metadata. It carries content hashes and Holochain authored action signatures. It does not store dataset bytes, model weights, optimizer state, or training deltas, and it cannot establish that reported metrics or training claims are true.

## Build

Use the Holochain CLI/conductor 0.7.2, Rust, and the `wasm32-unknown-unknown` target. HDK 0.7.2 and HDI 0.8.2 are pinned to the same Holochain crate family used by the installed conductor.

From the repository root:

    cargo test --workspace --locked
    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown
    hc dna pack holochain/dna
    hc app pack holochain/happ

`velveteen.dna` and `velveteen_network.happ` are built bundles. Rebuild them after changing zome code.

Current DNA hash: `uhC0kZSPtYH00viAcGdikuz7qu8aAWEVwfUNtLnFFXZJFQ5k9Ibxh`.
Current DNA SHA-256: `085049e45dab7db377acb33a95fd2771d53a12820f6953a53ab40b530a034535`.
Current hApp SHA-256: `d0435655b3c5cd214fa69c99aaa659e8a2453279bddac6a71a41b12cadf9d80b`.

## Zome calls

The `velveteen_coordinator` zome exposes:

- `publish_dataset_provenance(DatasetProvenance) -> ActionHash`
- `get_dataset_provenance(dataset_id) -> Vec<Record>`
- `publish_model_contribution(ModelContribution) -> ActionHash`
- `get_model_contributions_for_dataset(dataset_id) -> Vec<Record>`
- `get_model_contributions_for_parent(parent_checkpoint_id) -> Vec<ContributionRecord>`
- `publish_agent_peer_profile(AgentPeerProfile) -> ActionHash`
- `get_peer_profiles(agent_id) -> Vec<PeerProfileRecord>`
- `get_all_peer_profiles() -> Vec<PeerProfileRecord>`

`DatasetProvenance` includes a SHA-256 dataset ID and manifest hash, license and source reference, and train/validation example counts. `ModelContribution` includes the signing agent ID, parent/checkpoint/update hashes, architecture and tokenizer IDs, the dataset ID and its published action hash, training step/token counts, and loss values stored as millionths. `AgentPeerProfile` publishes an HTTPS endpoint, TLS certificate fingerprint, 24-hour expiry, Ed25519 public key, and an Ed25519 proof that binds the signing key to the profile's Holochain author. Peer clients verify this proof and require the record author to match the Holochain key named in the signed profile.

Integrity validation rejects malformed identifiers, oversized or empty provenance text, empty data splits, incomplete training metadata, unsupported schema versions, entry updates/deletes, and index link edits/deletes. It verifies contribution references using `must_get_valid_record` and requires the referenced dataset ID to match. Holochain validates author signatures on authored actions. Peer clients additionally verify the Ed25519 profile proof before accepting a profile; the zome only checks that the proof field and declared keys are well formed. Neither layer proves that referenced artifact bytes exist or that reported computation and metrics are truthful.

## Peer transport

The Python `velveteen peer` commands use the Node bridge in `client/bridge.mjs` and the pinned `@holochain/client` package. Install dependencies with `npm ci --prefix holochain/client`. Each participant needs the same packed hApp installed on a running conductor and an app WebSocket token generated through the conductor's local admin interface. All participants must be configured with the same Holochain bootstrap and relay services to discover one another. The bridge creates a limited zome-call signing capability on first use and saves its credentials in a private `*.signing.token` file beside the app token. `velveteen peer join` publishes a profile for a local signing key and can use the shared HTTPS hub as its endpoint; participants need not run an inbound peer server. The hub accepts signed content-addressed uploads and serves bundles to peers discovered through Holochain. Holochain carries discovery metadata, not tensor files. `velveteen peer run` serves bundles and verifies downloads. By default it accepts explicitly allowlisted peers; experimental `--open-network` accepts any valid, discovered peer profile. Neither mode automatically adopts updates. The open mode has basic connection, upload, and signed-agent request limits, but lacks protection against distributed denial-of-service and Sybil abuse. A same-host, closed-mode smoke round completed with two independent conductors; operation across separate machines and public open joining remain unverified.

## Runtime status

The repository includes compiled WASM zomes and packed DNA/hApp artifacts. A local same-host smoke round completed Holochain profile publication, a signed update upload, DHT discovery, HTTPS download, and aggregation between two temporary Holochain 0.7.2 conductors. Iroh relay/gossip timeouts appeared intermittently. Repeatability across separate machines, public open joining, and operation with production bootstrap/relay infrastructure remain to be verified.
