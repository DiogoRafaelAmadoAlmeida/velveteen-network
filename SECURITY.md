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
- Peer profiles contain an Ed25519 proof over the profile expiry, public signing key, and Holochain agent key. Peer clients verify the proof and match the Holochain record author before using a profile.
- Holochain remote zome calls carry bounded transfer manifests and chunks to the receiving conductor. The receiving zome checks chunk sizes and identifiers; the local peer service authenticates the sending Holochain agent against the signed peer profile, assembles the file, and checks its Ed25519 signature, content hashes, DHT metadata, checkpoint lineage, model configuration, tensor bounds, and update norm before saving it.
- Closed-mode peer transfers require an explicit `--trusted-agent` allowlist. Experimental `--open-network` mode accepts any valid, discoverable Holochain peer profile, caps each sync at ten requests, limits active transfers and incoming storage, and verifies bundles before caching them. Holochain remote calls use its authenticated encrypted peer transport; relay infrastructure may forward encrypted packets when direct connections fail.
- Downloaded updates remain local review artifacts. They are never automatically included in an aggregate; the operator still supplies the contributor IDs and runs the validation gate.

## Planned threat coverage

| Threat | Planned controls | Limitation |
| --- | --- | --- |
| Malicious parameter updates/backdoors | Quarantine, update norm bounds, independent multi-domain evaluation, branch isolation | A finite update with a valid signature may still be malicious |
| Data poisoning | Dataset manifest, held-out tests, canary/backdoor probes, contributor review | Provenance does not prove the source corpus is benign |
| Sybil/reputation manipulation | Per-agent history, rate limits, diverse independent reviewers, governance policy | Open mode admits any participant who can install the public hApp and create a Holochain agent; public-key identity alone has no one-human-one-agent property |
| False evaluation reports | Reproducible evaluation runs and signed result manifests | Signatures only establish who reported a result |
| Corrupt artifact | Content hashes, bounded Holochain transfer chunks, signed manifests, tensor schema validation | Hash integrity does not imply quality |
| Private data leakage | Opt-in data, local evaluation, no raw dataset publishing, privacy research | Gradients and model updates can leak information |
| Resource exhaustion | Maximum sizes, bounded request and upload concurrency, idle socket timeout, signed-agent request quota, open sync cycle and disk caps | No per-IP reputation or distributed denial-of-service mitigation; do not treat the experimental service as production-hosted |
| Malicious serialization | Safetensors plus strict JSON parsing; reject unknown keys and shapes | Parsing libraries and numeric kernels still need updates |

## Contribution validation policy

The local aggregator verifies signatures, immutable artifact hashes, parent lineage, architecture/configuration, tokenizer ID, tensor schema, numeric finiteness, declared resource bounds, and an explicit agent allowlist before evaluation. It uses a uniform mean and a held-out validation-loss regression gate. A rejected candidate is not written as an output branch; the parent checkpoint remains unchanged.

A signed manifest is not proof that the signer trained the update, that the data claim is true, or that the update is harmless. A peer profile proves control of its Ed25519 signing key and the Holochain agent key named in the profile; it does not establish a real-world identity or one-person-one-agent membership. A passing validation gate does not prove broad quality or safety. Update artifacts may reveal information about training data; share them only with trusted participants and only when dataset governance permits.

The current zomes reject updates and deletes to provenance/contribution entries so those records remain immutable. Holochain discovery does not guarantee every pair of peers can connect and does not establish a real-world identity. The Holochain-only transfer path requires compatible bootstrap/relay infrastructure and both the source and receiving peer service to be online, unless another online peer already has a verified local copy. Open mode makes peer profile and contribution metadata publicly discoverable and may expose update files to any participant with a valid profile. The service bounds calls, chunks, active transfers, and local storage, but has no one-human-one-agent protection or distributed denial-of-service mitigation. Keep it experimental and share updates only when their training-data disclosure risk is acceptable. The earlier same-host smoke round used HTTPS transfer; the current Holochain remote-call transfer path and cross-machine joining remain unverified.

## Reversibility and deletion

Checkpoint rollback selects a prior artifact. It does not retract copies held by peers and does not guarantee machine unlearning. Future deletion workflows need to name affected datasets and descendant branches, report retained copies, and distinguish retraining from approximate parameter editing.

## Local two-validator generation prototype

Enable the registry only with two explicitly trusted signing IDs. Both signatures must cover the same canonical model and parent, contribution IDs, and evaluation policy. The local evaluator rebuilds the aggregate from signed contributions and checks its weights. Its data-ID check helps catch reuse of the training dataset but cannot prove that two corpora contain no overlapping text. Use independent held-out and historical regression data. The registry trusts the local filesystem and signing keys. Copying a key to another registry can bypass local vote locking, and one unavailable validator blocks acceptance. The prototype provides neither Byzantine fault tolerance nor Sybil resistance. Signed model updates can reveal information about training data.

## Autonomous learning pilot

Run the learning hApp in its own sandbox and configure the same two trusted Ed25519 signing IDs and evaluation policy on each machine. Holochain transports signed updates and indexes approval envelopes by parent model. Each learner verifies the Holochain author binding and the Ed25519 signature, independently rebuilds the candidate, and requires both members to approve the same canonical weights and lineage. One unavailable validator can block a round. A signed conflicting candidate blocks local activation when observed. This policy does not provide Byzantine fault tolerance or Sybil resistance.

Keep independent evaluation and historical regression data on each validator. Signed model updates can reveal information about their training data. The learning mode publishes signed deltas and public provenance, so only opt in with data you are authorized to train on and share updates from. Preserve the signed deltas and the registry if you need to reconstruct generations. Corrupt or mismatched artifacts require operator review.

## Synchronization preview trust and limits

Pin the public policy through a trusted channel before network discovery. It defines the seed identity, exactly two validator IDs, and the evaluation dataset IDs. Holochain presence and provider inventories advertise availability. Only the pinned Ed25519 validators can approve canonical weights. The consumer verifies the approval chain independently, including loss gates, and compares downloaded architecture, tokenizer and canonical weights to that evidence. Provider file hashes protect transfer integrity. Locally serialized optimizer and runtime metadata can differ across providers and are not validator-approved training evidence. The synchronizer bounds payloads, download storage, rate and concurrency.

A partition, stale DHT view or unavailable provider can delay discovery or make a certified model unavailable. A participant with no previously verified lineage cannot prove freshness when network evidence is withheld. A unanimous policy stops progress if either validator is offline. The preview has no Byzantine availability guarantee, automated validator rotation, Sybil resistance or protection against poisoning by both trusted validators. Signed model updates and checkpoints can leak information about the underlying training data. Keep the Holochain identity and Ed25519 key backed up separately from model files. If either identity is lost, coordinate a fresh enrollment and explicitly verify the replacement trust policy.
