# Velveteen Network project instructions

## Permanent Holochain communication boundary

Holochain is the exclusive application-level communication and coordination technology between Velveteen Network participants. Use it for enrollment, authorization, membership management, peer discovery, educational assignments, learning contributions, validation committees, hierarchical aggregation, checkpoint distribution, model synchronization, governance and any permitted peer sharing of educational material. Keep large payloads off the DHT and use Holochain remote calls for peer transfer.

Do not add direct peer HTTP, HTTPS, WebSocket, TCP, gRPC, a centralized service, a file drop or another side channel. Preserve native Holochain bootstrap, relays, transport and local conductor communication. Keep the local dashboard and API on loopback. HTTPS acquisition from approved external educational sources remains allowed. If Holochain constrains scalability, document the bottleneck and investigate remedies inside Holochain first. An alternative peer technology requires the user's explicit approval.

## Enforcing the communication boundary

The boundary above is permanent and applies equally to tests with real participants and future protocol versions. Keep the application transport tests in `tests/test_holochain_boundary.py` and the local conductor endpoint checks in `holochain/client/endpoint.test.mjs`. Native Kitsune bootstrap and relay configuration must never carry application data outside Holochain. Keep load tests on controlled infrastructure.

### Experimental protocol boundaries

- Keep the sharded discovery DNA separate from the installed hApps. Check the original hashes. A bounded page, a missing link, a lease or an availability offer alone cannot authorize a checkpoint.
- Preserve schemas 1–4 with their pinned historical validators, limits and aggregation rules. A schema 5 transition requires both original signatures at an untouched boundary and an explicit policy pin. Use disposable identities and a separate registry. A delegated signer cannot also approve the legacy successor. Preserve every journal across retries, rollback and restart.
- For schema 5, require parent-specific signed assignments, independent leaf evaluation, disjoint certified child ranges, counted sums, explicit losses and curriculum evidence, root verification and final quorum. Never infer consensus from Holochain visibility. A history summary alone cannot enable voting. The experimental launcher has no authority over the pilot. See [protocol transitions](PROTOCOL_TRANSITIONS.md).
- Keep the original single-page `RULES` and [open-prefix experiment](OPEN_TRAINING.md) separate. Require the sharded hApp, dual-endorsed `OPEN_RULES`, a fresh `OpenRegistry` and explicit learning consent for open training. Verify both root proofs and the final certificate. A cached Holochain hint cannot replace publication, signature checks or quorum. Treat incomplete or saturated views as unresolved.

## Resume an existing checkout

1. Run `git rev-parse --show-toplevel`, `git remote get-url origin`, `git status --short --branch` and `git log -1 --oneline`. The upstream is [DiogoRafaelAmadoAlmeida/velveteen-network](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network). Respect the current branch and any uncommitted work.
2. Read [the current handoff](PROGRESS.md#session-handoff) first. Use its file map to open the relevant sections of [ARCHITECTURE.md](ARCHITECTURE.md), [README.md](README.md) and the affected tests before implementation. Earlier progress entries are dated research history. A new chat does not require the previous conversation or a full repository scan.
3. Reuse the checkout and existing environment. Do not reset, clean, clone, reinstall, regenerate identities, rebuild bundles or restart services just to resume. Keep experiments isolated from existing conductors, network seeds, ports, data and signing keys.

## Preserve local work and privacy

- Git excludes the working models and live node state. Preserve `artifacts/`, `data/processed/`, `work/`, the Holochain sandbox and its markers, and any externally configured storage. Keep checkpoint files, tokenizer, optimizer and RNG state, registries, learning history, signed bundles, policies, configuration, local pause state and rollback targets together.
- Preserve the original Holochain installation, Ed25519 identity and adjacent `.round-journal` across restarts. A token renewal must not create another identity. Never discard an existing signing decision or overwrite a published checkpoint. Verify current service state before any requested operational change.
- Keep the dashboard and API on loopback. Never publish credentials, key material, app tokens, private data, machine-specific paths, raw logs or runtime databases. Check the staged diff and add only intended files. Public evidence may include reviewed measurements and public signatures from disposable test identities.

## Research and protocol invariants

- **Velveteen** is the decentralized language model (DLM). **Velveteen Network** is the project. Build the decoder and tokenizer from scratch, initialize new model lineages randomly and train the tokenizer on the training split only. Resume verified Velveteen checkpoints when continuing a lineage. Do not import pretrained weights or depend on hosted model APIs, Ollama or llama.cpp.
- Keep training and inference local and CPU-first, suitable for a 16 GB laptop. Preserve opt-in participation, resource caps, pause, resume, graceful shutdown and recovery. Record dataset provenance and licensing. Never train on private conversations without explicit permission.
- Use Holochain for identity binding, discovery, signed provenance and peer transfers. Keep neural computation on participant devices and large payloads off the DHT. Avoid a mandatory central training or file server. Holochain records authored claims and does not provide global model consensus.
- Use Safetensors for tensors and JSON for metadata. Never execute remote artifacts or deserialize remote pickle files. Check author binding, signatures, hashes, size, parent, architecture, tokenizer, age, replay, finite values and norm bounds. Evaluate individual updates and the aggregate against separate pinned holdouts. Record exclusions. A signature alone cannot establish quality or safety.
- Keep submission, approval and replication separate. Preserve deterministic ordering, one equally weighted update per eligible identity and the two independent validator approvals required by schemas 1–4. Never bypass these gates during recovery. Preserve pinned policies and older lineages. Document any necessary migration and test rollback. Local rollback does not erase learned information elsewhere.

- Keep educational schema 3 separate from existing lineages. Verify the roster, assignment, two signatures, independent loss gates, prior scores and signed cursors. Never use private exam prompts for training or development gating. Preserve the registry consent files and interrupted optimizer state. Do not enable a new learner by default or install a startup service.
- Keep schema 4 changes explicit. Require two original endorsements, verify older signatures under their original policy, protect the issuer journal and test admission with disposable identities. Shadow review certificates and a counted tree alone have no activation authority. Run the relevant offline evidence verifiers and preserve the original language model.
- Keep the installed curriculum, two onboarding pages and [educational service guide](CONTINUOUS_EDUCATION.md) aligned. Verify both platform commands with the onboarding tests. Use fresh, ignored output directories and unused ports for the educational drill.

## Delivery

- Implement focused changes, preserve unrelated work and keep Linux and macOS instructions aligned in `docs/index.html`, `docs/macos.html` and the README. Preserve the platform-specific dependency markers and hApp compatibility when changing installation instructions.
- Run relevant tests and record observed outcomes, limitations, decisions and next actions in the handoff. Distinguish syntax checks, local execution, hosted native runs and physical-device tests. Label synthetic history separately from trained generations. Keep failing assertions meaningful.
- Use the established Git and GitHub CLI workflow to commit and push completed, verified work to the existing repository. Monitor applicable Actions and Pages deployments. Keep documentation portable and omit host-specific absolute paths.
