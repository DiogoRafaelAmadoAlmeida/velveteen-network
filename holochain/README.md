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

Current DNA hash: `uhC0kohSPtk-rFYKianpqLAyQHPKhEOvPhtRDp2sRZeF6Hwps5JOB`.
Current DNA SHA-256: `95e73f39749d38e319e6d83322751c32d1dff8a7c0a4e4ce33f107d2f6396ba1`.
Current hApp SHA-256: `09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c`.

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

`DatasetProvenance` includes a SHA-256 dataset ID and manifest hash, license and source reference, and train/validation example counts. `ModelContribution` includes the signing agent ID, parent/checkpoint/update hashes, architecture and tokenizer IDs, the dataset ID and its published action hash, training step/token counts, and loss values stored as millionths. `AgentPeerProfile` has schema version 2 and binds a 24-hour Ed25519 signing identity to a Holochain author with an Ed25519 proof. Peer clients verify this proof and require the record author to match the Holochain key named in the signed profile. All participants must install the same current hApp/DNA; old schema-1 HTTPS peer profiles are not accepted by this transfer implementation.

Integrity validation rejects malformed identifiers, oversized or empty provenance text, empty data splits, incomplete training metadata, unsupported schema versions, entry updates/deletes, and index link edits/deletes. It verifies contribution references using `must_get_valid_record` and requires the referenced dataset ID to match. Holochain validates author signatures on authored actions. Peer clients additionally verify the Ed25519 profile proof before accepting a profile; the zome only checks that the proof field and declared keys are well formed. Neither layer proves that referenced artifact bytes exist or that reported computation and metrics are truthful.

## Peer transport

The Python `velveteen peer` commands use the Node bridge in `client/bridge.mjs` and the pinned `@holochain/client` package. Install dependencies with `npm ci --prefix holochain/client`. Each participant needs the same packed hApp installed on a running conductor and an app WebSocket token generated through the conductor's local admin interface. All participants must use compatible Holochain bootstrap and relay settings. The bridge creates a limited local zome-call signing capability on first use and saves its credentials in a private `*.signing.token` file beside the app token. `velveteen peer join` publishes a signed binding between the local Ed25519 key and Holochain agent. `velveteen peer run` listens for requests and app signals, requests compatible contributions, assembles and verifies incoming chunks on local disk, and serves validated local bundles. Files are transferred using Holochain remote zome calls; there is no shared HTTPS file service, Tailscale dependency, or router port-forwarding step. Holochain relay services may transiently forward encrypted peer traffic if a direct route is unavailable, but they are not Velveteen file storage. By default, the service accepts explicitly allowlisted peers; experimental `--open-network` accepts valid, discoverable peer profiles. Neither mode automatically adopts updates. Open mode lacks protection against Sybil abuse and distributed denial-of-service. The earlier same-host smoke round used the HTTPS implementation; this Holochain-only transfer path and cross-machine open joining remain unverified.

## Runtime status

The repository includes compiled WASM zomes and packed DNA/hApp artifacts. A prior local same-host smoke round completed Holochain profile publication, DHT discovery, HTTPS bundle transfer, and aggregation between two temporary Holochain 0.7.2 conductors. That result does not verify the new remote-call chunk-transfer path. Cross-machine transfer, public open joining, and operation with production bootstrap/relay infrastructure remain to be verified.
