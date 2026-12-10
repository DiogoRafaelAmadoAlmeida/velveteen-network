# Holochain metadata hApp

This hApp records public dataset provenance and model contribution metadata. It carries content hashes and Holochain authored action signatures. It does not store or validate dataset bytes, model weights, optimizer state, training deltas, or the truth of reported metrics.

## Build

Use the Holochain CLI/conductor 0.7.2, Rust, and the `wasm32-unknown-unknown` target. HDK 0.7.2 and HDI 0.8.2 are pinned to the same Holochain crate family used by the installed conductor.

From the repository root:

    cargo test --workspace --locked
    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown
    hc dna pack holochain/dna
    hc app pack holochain/happ

`velveteen.dna` and `velveteen_network.happ` are built bundles. Rebuild them after changing zome code.

Current DNA hash: `uhC0k6VKQrHkaBEgOWVR5odshK343MeQwESECq3rhA0FDiyJM8jUo`.

## Zome calls

The `velveteen_coordinator` zome exposes:

- `publish_dataset_provenance(DatasetProvenance) -> ActionHash`
- `get_dataset_provenance(dataset_id) -> Vec<Record>`
- `publish_model_contribution(ModelContribution) -> ActionHash`
- `get_model_contributions_for_dataset(dataset_id) -> Vec<Record>`

`DatasetProvenance` includes a SHA-256 dataset ID and manifest hash, license and source reference, and train/validation example counts. `ModelContribution` includes parent/checkpoint/update hashes, architecture and tokenizer IDs, the dataset ID and its published action hash, training step/token counts, and loss values stored as millionths.

Integrity validation rejects malformed identifiers, oversized or empty provenance text, empty data splits, incomplete training metadata, unsupported schema versions, entry updates/deletes, and index link edits/deletes. It verifies contribution references using `must_get_valid_record` and requires the referenced dataset ID to match. Holochain validates author signatures on authored actions. These checks do not prove that the referenced artifact bytes exist or that the reported computation or metrics are truthful.

## Runtime status

The project tests the Rust integrity rules, compiles both zomes to WASM, and packages the DNA and hApp. A local sandbox install was attempted, but Holochain 0.7.2 could not bind its Iroh socket under the current execution restrictions. No running-conductor zome call or two-node network test has been completed.
