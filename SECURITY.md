# Security and trust

This project exchanges learned parameters and future peer metadata. Treat both as untrusted input.

## Current safeguards

- No remote code execution or arbitrary model architecture loading.
- Tensor checkpoints use Safetensors; metadata is parsed as JSON.
- Checkpoint hashes bind the metadata and tensor files.
- Model configuration is validated before allocation.
- Model and optimizer tensors are checked for expected names, shapes, dtypes, and finite values on load.
- Dataset inputs require explicit source and license metadata.
- Local paths and resource settings are explicit; no automatic ingestion of home-directory data.
- The dashboard and API bind to loopback only. Holochain app tokens and Ed25519 private keys stay in mode-600 local files; the browser can request a local join or training action but cannot read those credentials.
- Local update bundles use Ed25519 signatures over a JSON manifest that includes the delta hash, parent checkpoint, model configuration, tokenizer, and dataset provenance hashes.
- The aggregator requires agent IDs to be explicitly allowlisted, rejects duplicate agents, caps bundle sizes and update norms, checks Safetensors names/shapes/dtypes/finiteness, and evaluates the mean update against a shared validation split before writing a separate branch.
- Holochain DHT entries are public, authored metadata. Integrity validation checks their declared structure and identifiers; it cannot prove the referenced bytes, license, training process, or reported loss values.
- Contributions reference a valid published dataset record, and dataset/contribution index links are checked against valid targets and matching content IDs. The link does not prove that the underlying update improves a model.
- Peer profiles include an Ed25519 proof over the advertised endpoint, TLS certificate fingerprint, expiry, public signing key, and Holochain agent key. Peer clients verify the proof and match the Holochain record author before using a profile. Bundle requests use signed timestamps and nonces; HTTPS downloaders pin the profile's certificate fingerprint.
- The shared peer hub accepts uploads only from a discovered Holochain profile with a valid Ed25519 request signature and signed contribution manifest. Uploads are size-bounded, limited to two concurrent transfers, checked against the authenticated author and hub base checkpoint, and stored under their content ID.
- Closed-mode peer downloads require an explicit `--trusted-agent` allowlist. Experimental `--open-network` mode accepts any valid, discoverable Holochain peer profile, caps each sync at ten downloads and the incoming directory at 2,000 bundles/512 MiB, and validates bundle signatures, hashes, metadata, lineage, and update norm before saving.
- The peer HTTPS server caps active connections at 64, limits uploads to two in flight, times out idle sockets after 30 seconds, and limits each signed peer identity to 120 requests per minute.
- Downloaded updates remain local review artifacts. They are never automatically included in an aggregate; the operator still supplies the contributor IDs and runs the validation gate.

## Planned threat coverage

| Threat | Planned controls | Limitation |
| --- | --- | --- |
| Malicious parameter updates/backdoors | Quarantine, update norm bounds, independent multi-domain evaluation, branch isolation | A finite update with a valid signature may still be malicious |
| Data poisoning | Dataset manifest, held-out tests, canary/backdoor probes, contributor review | Provenance does not prove the source corpus is benign |
| Sybil/reputation manipulation | Per-agent history, rate limits, diverse independent reviewers, governance policy | Open mode admits any participant who can install the public hApp and create a Holochain agent; public-key identity alone has no one-human-one-agent property |
| False evaluation reports | Reproducible evaluation runs and signed result manifests | Signatures only establish who reported a result |
| Corrupt artifact | Content hashes, bounded HTTPS downloads, certificate pinning, tensor schema validation | Hash integrity does not imply quality |
| Private data leakage | Opt-in data, local evaluation, no raw dataset publishing, privacy research | Gradients and model updates can leak information |
| Resource exhaustion | Maximum sizes, bounded request and upload concurrency, idle socket timeout, signed-agent request quota, open sync cycle and disk caps | No per-IP reputation or distributed denial-of-service mitigation; do not treat the experimental service as production-hosted |
| Malicious serialization | Safetensors plus strict JSON parsing; reject unknown keys and shapes | Parsing libraries and numeric kernels still need updates |

## Contribution validation policy

The local aggregator verifies signatures, immutable artifact hashes, parent lineage, architecture/configuration, tokenizer ID, tensor schema, numeric finiteness, declared resource bounds, and an explicit agent allowlist before evaluation. It uses a uniform mean and a held-out validation-loss regression gate. A rejected candidate is not written as an output branch; the parent checkpoint remains unchanged.

A signed manifest is not proof that the signer trained the update, that the data claim is true, or that the update is harmless. A peer profile proves control of its Ed25519 signing key and the Holochain agent key named in the profile; it does not establish a real-world identity or one-person-one-agent membership. A passing validation gate does not prove broad quality or safety. Update artifacts may reveal information about training data; share them only with trusted participants and only when dataset governance permits.

The current zomes reject updates and deletes to provenance/contribution entries so those records remain immutable. Holochain discovery does not bypass NAT or establish a real-world identity. In the shared-endpoint pilot, volunteer profiles point to a central HTTPS hub that stores signed update files; this avoids inbound hosting on each volunteer machine but makes the hub a single availability point. Open mode makes peer profile and contribution metadata publicly discoverable to participants and may expose update files to any participant with a valid profile. The peer service has basic connection, upload, and signed-agent quotas, but no per-IP reputation or distributed denial-of-service mitigation. Keep it experimental and share updates only when their training-data disclosure risk is acceptable. A same-host smoke round completed with two temporary conductors, signed upload/download, and local aggregation. Separate-machine connectivity and public open joining remain unverified; Iroh relay/gossip timeouts appeared intermittently during the local run.

## Reversibility and deletion

Checkpoint rollback selects a prior artifact. It does not retract copies held by peers and does not guarantee machine unlearning. Future deletion workflows need to name affected datasets and descendant branches, report retained copies, and distinguish retraining from approximate parameter editing.
