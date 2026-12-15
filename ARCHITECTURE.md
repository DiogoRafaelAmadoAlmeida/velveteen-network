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

`velveteen serve` loads and verifies one local Safetensors checkpoint, then serves a same-origin browser dashboard and JSON API from Python's standard-library HTTP server. The server binds to `127.0.0.1` only. It exposes health metadata, raw-prompt generation, and chat-style generation over a caller-supplied recent transcript. It does not persist prompts or transcript state, enable cross-origin access, or call a hosted model service. The browser keeps transcript state in memory and sends it only to the loopback API. Optional local Holochain settings enable a dashboard action that creates a mode-600 Ed25519 signing key when needed, binds it to the local conductor agent, and publishes its signed public profile to the Holochain DHT. A second opt-in action starts a local session of bounded training rounds after explicit consent. Each completed round is published through the existing signed contribution flow, then the session waits before training again. Stopping cancels an unfinished round and prevents the next round from starting. Dataset paths, app tokens, and signing keys remain in local files and are never submitted by the browser. The dashboard's node count comes from a local status file written by `velveteen peer run`; it includes the local peer service and trusted peers in closed mode, or discovered peers in open mode, that answer a direct Holochain presence call. It reports peer-service reachability, not active optimizer steps or base-checkpoint compatibility.

The dashboard is an interface for experimenting with text generation, not evidence that the model can hold a conversation. The prototype model is trained for next-token prediction on a tiny fixture and is not instruction tuned. Its replies may be incoherent; the recent transcript can also exceed the model's short context and be truncated by generation.

## Model lineage

A checkpoint is identified by the digest of its canonical JSON metadata and tensor files. A contribution should name parent checkpoint IDs, architecture version, tokenizer lineage, data provenance, training settings, and evaluation results. Branches remain distinct until an evaluation policy explicitly adopts a candidate. Rollback selects a previous immutable checkpoint; it does not erase knowledge from other copies.

## Planned network shape

The Holochain 0.7 hApp stores authored dataset-provenance, peer-profile, and model-contribution records. Integrity validation enforces schema versions, SHA-256 identifier syntax, bounded provenance fields, nonempty splits/training metadata, immutable entries, and that each contribution references a valid published dataset record with the same content ID. Parent-checkpoint, dataset, and peer-profile indexes support lookup. Peer profiles bind an Ed25519 signing identity to a Holochain agent key, with an Ed25519 proof over the binding. Peer clients verify the proof and require the Holochain action author to match the signed key. The zomes store hashes and small public metadata only; they do not receive model weights, optimizer state, or datasets. Neural computations run outside zome execution. Holochain's agent-centric validation does not create universal consensus, so participants may keep divergent branches.

## Initial decentralized protocol hypothesis

The initial local collaboration workflow implements synchronous local training from a common parent, signed Ed25519 delta bundles, and a deterministic uniform mean over an explicitly allowlisted set of contributions. Each contribution records its parent checkpoint, model configuration, tokenizer lineage, dataset provenance hashes, local training settings, and delta hash. The aggregator verifies signatures and compatibility, enforces artifact and update-norm limits, rejects non-finite or malformed tensors, and compares the candidate to its parent on a prepared validation split. Accepted output is a new checkpoint branch; the parent is not overwritten.

The peer service discovers contribution records through Holochain and transfers bundle bytes with Holochain remote zome calls between agents in the same DNA. A remote call reaches the recipient zome through Holochain's authenticated peer channel; the receiving zome validates chunk bounds and emits a local app signal. The recipient's `velveteen peer run` process listens to that signal, stages chunks on disk, assembles the signed manifest and Safetensors file, then verifies them against the Holochain author and contribution metadata, hashes, parent checkpoint, model configuration, tensor bounds, and update norm. No model artifact is written to the DHT or sent to an HTTPS/Tailscale file service. The contributor's bundle stays on its disk; the receiver can serve a validated local copy to another peer. Each node must run the peer service to receive requests or serve its own files. Holochain bootstrap and relay infrastructure still provide discovery and network connectivity; this code does not add a shared file relay. A request can be retried if the recipient remains online and a source or cache peer is available. The current bounded protocol limits each update to 128 MiB, chunks to 256 KiB, and the manifest to 1 MiB. Open mode accepts any currently valid, discoverable peer profile; it is experimental and has no Sybil or distributed denial-of-service protection. Downloading never adopts an update: local aggregation still decides which agent IDs to include and whether to accept the resulting branch. A valid signature and passing one validation split do not prove that an update is safe or broadly beneficial. Update artifacts may reveal training information. Independent hosted Linux and Apple Silicon conductors exchanged signed contributions over this Holochain path.

The public onboarding page and `velveteen peer join` command provide a documented join path, but not a one-click install. Participants need to set up a Holochain conductor, install the same current hApp/DNA, use compatible Holochain bootstrap and relay services, obtain the common base checkpoint, prepare a local dataset and signing identity, and connect the dashboard to the local app API. They also need to leave `velveteen peer run` active while receiving or serving updates. A packaged installer and production Holochain infrastructure are still outstanding.

## Established ideas and project hypotheses

Established: decoder Transformers, rotary embeddings, causal attention, byte-level subword merging, local SGD, federated averaging, decentralized gossip optimization, content-addressed storage, public-key signatures, and branching version history.

Research hypotheses to test: whether small synchronous rounds and explicit branch comparison are a useful way to evolve a randomly initialized LM on heterogeneous volunteer hardware; which validation and retention tests can reject harmful updates at low cost; and whether contribution provenance improves auditability without central ownership. These are hypotheses, not established novel algorithms.

## Model generation registry prototype

The opt-in local registry distinguishes a checkpoint artifact ID from a network model ID. Version 1 hashes sorted tensor names, shapes, dtypes and little-endian bytes, together with the architecture, tokenizer and parent network model. It validates existing Safetensors checkpoints before hashing. Timestamps, optimizer state and random state remain part of local checkpoint integrity.

The two-member policy binds each Ed25519 approval to the same candidate and evaluation policy. Local evaluation rebuilds the candidate from both signed updates and checks the exact network model ID. The primary independent dataset must improve and any configured additional regression dataset must match or improve its parent loss. Local vote records prevent the same registry from signing conflicting children. Split votes or an unavailable validator can block the round. The registry uses a process lock and atomic, durable file replacement. A dashboard started with the registry reloads the selected model for inference and selects that model for new training jobs. Rollback changes the local selection.

The standalone registry supports explicit local activation. With the opt-in learning and synchronization services described below, a peer can activate an approved generation automatically and use it as its next contribution base.

## Holochain learning pilot

The learning hApp has a separate DNA and app bundle. It indexes bounded generation approval envelopes by parent network model ID. Validators verify the signature, contributor IDs, exact candidate weights, evaluation evidence and the Holochain author binding in Python. Large artifacts stay in the existing signed contribution transfer path. Learners independently reconstruct candidates and require both approvals for one canonical hash. There is no alternate weight source if reconstruction differs. The parent network ID indexes autonomous contributions while checkpoint artifacts keep their local parent ID for integrity and rollback.

## Checkpoint synchronization preview

The synchronizer walks Holochain's parent-indexed vote records from a pinned seed identity. It checks every canonical model ID, the parent and generation sequence, architecture, tokenizer, contribution references, membership and evaluation evidence. Both configured Ed25519 validators must sign the same generation. Local certificates prevent a DHT omission from rolling back an accepted lineage. Conflicting unanimous certificates halt advancement. A consumer can keep certification metadata for intermediate generations and install only the latest approved artifact.

A reachable provider answers addressed inventory queries with bounded file sizes and chunk hashes. The receiver pulls one chunk at a time through authenticated Holochain remote calls and retains verified bytes across restarts. The transfer cache stays on disk. Complete Safetensors, metadata and tokenizer are checked against the approved canonical identity before installation. Local artifact IDs can differ across providers. Registry replacement and checkpoint publication use separate atomic operations, allowing the synchronizer to reuse a verified installed directory after an interruption. Active and previous models are protected from cache collection.

## Registered-contributor rounds (trust policy schema 2)

The seed, two Ed25519 voting IDs, ordered holdout IDs, update norm, improvement threshold, collection period, age and capacity are pinned together. Holochain peer profiles bind a signing identity to a conductor. Registration allows submission, while voting authority comes from the pinned policy. The checkpoint replica role works without either training or voting.

Each validator downloads bounded Safetensors bundles, checks the bound DHT author and signed provenance, and evaluates each change against the active parent on all pinned holdouts. It records individual loss measurements and exclusion reasons in the parent directory. After two updates pass, the collection interval and bounded grace for pending transfers elapse before each validator signs one capacity-limited inventory.

New schema 2 policies pin `reconcile_partial: true`. Any difference between the two initial inventories triggers a separate, domain-separated reconciliation ballot. Existing policies without the field retain the original rule of reconciling only when fewer than two IDs overlap. Reconciliation admits only IDs from the original inventories, excludes conflicting IDs and rechecks delayed files, age and independent holdout evidence. An unavailable file cannot extend the wait indefinitely once two updates qualify. Only the final intersection can proceed, with the same two-update minimum. Both validators apply the same uniformly weighted deltas in stable signing-ID order, evaluate the combined result, and independently rebuild it before voting. Every final signature covers the same manifest plus the signer's individual and aggregate evidence. An inventory alone cannot activate weights.

A key-adjacent signing journal binds each validator to one inventory and one candidate per parent, even if its model cache or registry is rebuilt. The one-shot and autonomous submission paths share this journal to avoid issuing different updates after restarts. A lost acknowledgement can be retried with the original signed bundle. The complete signed history remains verifiable when intermediate weight files age out. Signed lineage discovery uses bounded pages of Holochain reads. Any continuation hint from the bridge has to pass full Python signature, parent and conflict checks. A newly enrolled participant needs a reachable replica for the latest approved weights. Learning waits for an activated checkpoint and checks for a newer certificate again before publishing.

The protocol provides two-party approval on this pinned lineage. It permits delayed inclusion or an unavailable round if validator inventories diverge. Registration does not prevent Sybil identities or certify the origin of text. The held-out loss gate is limited to the configured datasets and cannot rule out targeted behavioral regressions.

A synchronized peer reuses a local authenticated app socket for checkpoint messages and read-only metadata calls. The socket is replaced on token rotation, timeout or transport failure. A separate listener handles incoming signals. Long transfers and presence probes run independently, with at most 16 calls per probe batch. The peer discards invalid assemblies and can retry from a validator replica. Recent validator decisions are shown alongside the signed history as local observations. They are never used as approval signatures.
