# Velveteen Network

## Get Velveteen Network v0.1.16-alpha

Every desktop conversation uses [Online chat](#run-one-model-across-computers) with the shared model. **Use public text only.** Other computers can help generate each reply. The desktop app includes the runtime, evaluation data and Holochain tools. No external browser or command line is required. The model is small and its replies can be incoherent.

| Platform | Download | Install |
| --- | --- | --- |
| Ubuntu or Debian · x86_64 | [Download .deb](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/download/v0.1.16-alpha/Velveteen-Network-0.1.16-alpha-linux-amd64.deb) | Open with the software installer and choose **Install**. |
| Fedora · x86_64 | [Download .rpm](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/download/v0.1.16-alpha/Velveteen-Network-0.1.16-alpha-linux-x86_64.rpm) | Open with Software and choose **Install**. |
| Apple Silicon · macOS 14+ | [Download .dmg](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/download/v0.1.16-alpha/Velveteen-Network-0.1.16-alpha-macos-arm64.dmg) | Drag **Velveteen Network** into **Applications**. |

**Mac Gatekeeper notice.** This alpha uses an ad-hoc signature and has no Apple notarization. macOS may block first launch. Read [Apple’s guidance](https://support.apple.com/en-us/102445) before deciding whether to open it. Linux requires glibc 2.34 or later and may need internet access to install system libraries.

### Run one model across computers

1. Review the disclosure each time you open the app. **Join Velveteen Network** publishes a signed profile and connects you to the shared model through Holochain. Choose **Quit** to leave without joining.
2. **Use public text only.** Other participants can see intermediate values and gradients that may reveal prompts or training text. Velveteen excludes chat messages from training. While connected, your computer contributes memory, storage and CPU time, including computation for other readers. Choose **Disconnect and quit** or close the app to stop participating. Copies of weights and signed records can remain on other computers.
3. Before each reply, Velveteen checks for updates to the [shared model](MODEL_PARALLEL.md). It verifies signatures, checks the weights and tests the model on separate passages. Chat uses the latest fully verified generation available. For versions in the same generation, it prefers lower loss on those passages, then more layers, then the smaller revision ID. Each reply stays on one revision.
4. If no other computers are online, yours can still answer using the saved shared layers or the packaged checkpoint on first use. All layers must be available and fit in memory. Other computers can reconnect automatically, so keep using public text even when you’re alone.
5. With **model sharding**, each computer above the previous peak can add one trainable layer if space permits. New layers preserve predictions initially. Extra capacity can also keep backup copies. Slow connections can delay every token.

**Network generation** shows the highest generation in the shared model’s signed history that this computer has verified. **Local generation** identifies the model selected here for chat, even when other computers run some of its layers. If you see **Network generation 12** and **Local generation 11**, your computer has checked the newer history but cannot yet reach or verify all the weights for generation 12. Discovery takes time. Disconnected computers can see different values.

A new computer starts at **0** with the packaged seed. Leave both computers connected to the same network while the new one discovers a peer and checks its signed history. You can leave training off. A reachable peer can supply that history even when it lacks some weights. If the connection drops, Velveteen can reuse verified records while the app stays open.

Upgrade all participating computers and keep each existing workspace. After joining, allow time for **Synchronizing…** to clear and compare the local and network generation counters. One active reader can supply lessons to the group. Multiple active readers can take turns proposing lessons. A missed reply can leave an offline computer in the count for up to 75 seconds.

**Online · Catch-up** means computers on the current revision can continue training while a peer on an earlier verified revision checks the new model. The peer stays visible and rejoins after selecting the same weights. See [asynchronous catch-up](MODEL_PARALLEL.md#asynchronous-catch-up) for the safety checks and limitations.

Version 0.1.16-alpha keeps [network retention](MODEL_PARALLEL.md#network-retention) goals in view while newer models arrive. **Shared learning** identifies which revision a computer declined. **Learning Health → Network retention** distinguishes measured limits, estimates and missing weights. Every computer still checks each candidate against its own original baseline.

[Upgrade the active readers first](MODEL_PARALLEL.md#safe-upgrade-on-linux-and-macos), then the computer catching up. Stop training, quit and back up each workspace separately before replacing the app. Keep the lagging computer connected so it can check newer models.

See [how progress is counted](MODEL_PARALLEL.md#how-progress-is-counted) for an example.

### Train on public books

**Mixed curriculum.** Choose **Train** and leave **Include six other subjects** checked to alternate book passages with mathematics, science, Python, languages, dialogue and reasoning, and dated contemporary knowledge. These [bundled lessons](INTERNET_EDUCATION.md#mixed-curriculum) use original public examples and sourced facts. Your book resumes at the saved passage. Uncheck the option for books only. Once enabled, the additional performance checks remain in place.

The book reader starts off. To let this computer download books, choose **Train**, review the notice and confirm. **Stop training** turns off this reader. The computer can still help others train while connected. Learning can continue if another reader is active and every layer is available. If all readers stop, new lessons pause.

Velveteen looks for new English books on PGLAF’s Project Gutenberg mirror over HTTPS. It rechecks the machine-readable catalog daily while training, skips duplicates and [screens each book’s metadata](INTERNET_EDUCATION.md) for U.S. public domain status. Check your local rights before downloading. Historical texts can contain bias. The mirror can see your IP address, requested books and request times.

The reader works through one book at a time in short passages. It revisits previously sampled books from the beginning and saves its position after each decision. It checks reserved passages separately without training on them. You can stop and resume in the same workspace.

**Book progress** advances even when Velveteen rejects an update. The **Accepted updates** counter shows how many attempts improved the model on a separate test. Watch **Learning rate** to see how the reader adjusts the size of each update. See [how reading and learning work](INTERNET_EDUCATION.md#reading-progress-and-chat).

The next round starts as soon as any upload and required checks finish. There is no routine cooldown, so your CPU may stay busy. During outages, the reader reuses verified cached books or retries later. Bundled lessons can continue during retries. It never falls back to the CC0 sample. Training can also pause if memory, storage or a required layer is unavailable.

**Upgrading?** Quit the existing app and install the new package or replace the Mac app in Applications. Keep your desktop workspace to retain your identity, model and history. Earlier local training workspaces stay on disk. Velveteen never publishes those checkpoints automatically. Command-line installations stay separate. See [desktop setup and privacy](desktop/README.md), [release notes](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/tag/v0.1.16-alpha) and [checksums](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/download/v0.1.16-alpha/SHA256SUMS).

### Set independent RAM and disk limits

Under **This computer**, set each limit separately and choose **Apply** beside it. Each menu includes the full detected maximum. Leave RAM and disk space for your operating system and other apps. Your saved limits stay in place even if capacity falls.

**Cached weights in RAM** limits the memory used to keep model weights ready. Choose in 2 GiB steps up to this computer’s maximum. If the maximum falls between steps, the last choice is the exact detected amount. Existing settings are preserved. The maximum uses installed RAM (estimated on Linux), subject to system or container limits. Seeing 4.9 MiB of 4 GiB is normal for a small model. Computation needs additional RAM.

**Weights on disk** covers saved shards, backups and temporary training weights. Choices start at 1 GiB and double up to the space available on the workspace drive, including space already used by these weights. The maximum can change as other files come and go. Books, signed records and Holochain data use additional disk space.

**If the next update won’t fit**, use **Review disk limit** to raise the disk limit while the reader is running. For example, increasing 8 GiB to 16 GiB leaves RAM unchanged. If you’re at the maximum, free space on the workspace drive. Stop training before changing RAM or reducing the disk limit. A lower limit must still fit the stored weights.

**Freed since launch** shows separate totals for discarded temporary weights and superseded solo weights. Updated workers automatically discard rejected candidates when the computer reading the book also runs the update. This works when you train alone, too. Older clients may still save rejected weights permanently.

**Upgrading keeps all accepted history** and every weight saved before the upgrade. Older weights may be needed as backups, even when their purpose is unclear. If the previous limit was full, upgrading alone won’t free that space.

**Solo weight cleanup is automatic.** After a new solo update is saved and verified, Velveteen permanently removes weights it can identify as belonging only to the previous solo version. It keeps the seed, selected weights, signed history, reading progress, peer replicas and existing archives. This applies to new installations and upgrades even if cleanup was previously off. You can’t restore deleted versions from the signed history alone.

**Source preview for v0.1.17-alpha on Linux and macOS.** After joining, each updated computer automatically compresses eligible older versions of shared layers, including ones saved before the upgrade. **Freed since launch → Shared compression** shows the net space saved in this session. Every compressed layer can be reconstructed locally and checked against its original hash. The model, signed history and seven retention limits stay the same. Keep the entire workspace together. See [distributed weight cleanup and downgrade instructions](MODEL_PARALLEL.md#distributed-weight-cleanup). The installers linked above still contain v0.1.16-alpha.

## About the project

The main objective is decentralized, continuous machine learning. In the desktop [distributed workspace](MODEL_PARALLEL.md), Velveteen uses **model sharding**. Each participating computer can hold and run different layers of one language model. As more memory becomes available, Velveteen can add trainable layers while retaining the existing weights.

Velveteen is an open research project for building a small decentralized language model from random initialization and studying how independently operated devices can evolve compatible model branches. A Holochain hApp coordinates provenance and peer identity, and Holochain remote calls transfer signed update bundles directly between online conductors. Velveteen trained the bundled seed from scratch. It uses no third-party pretrained weights, hosted model API, Ollama or llama.cpp.

The first implementation is a CPU-first research prototype. It contains an independently trained byte-level BPE tokenizer, a hand-written decoder-only Transformer in PyTorch, a local next-token training loop, safe tensor checkpoints, and a reproducible dataset preparation command. The first run uses a small original CC0 text fixture to validate the pipeline; it is not evidence of useful general language ability.

[Continuous decentralized education](CONTINUOUS_EDUCATION.md) uses the 5,263,360-parameter language model, a verified schema 3 policy and an isolated synchronization hApp network. It keeps the original pilot intact. The seven-stage curriculum, assignment cursors, input counts and retention evidence travel with approved model generations. [Language results](LANGUAGE_DEVELOPMENT.md) distinguish next-token improvements from exact-answer capability.

**Command-line installation on [Linux x86_64](https://diogorafaelamadoalmeida.github.io/velveteen-network/#join) or [Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#join).** Steps 01–04 set up independent local learning. For optional Holochain exchange, follow steps 01–03 and 05–08. Each computer uses its own key and conductor. A returning participant should [restart with the existing model and identity](https://diogorafaelamadoalmeida.github.io/velveteen-network/#restart).

## Current status

In v0.1.16-alpha, **Shared learning** can show whether a peer is checking weights, retrying a transfer, waiting for disk space or keeping its previous model after a failed learning check. The desktop includes [adaptive reading](MODEL_PARALLEL.md#adaptive-reading). The reader can use longer local context, retry selected rejections at a different rate and review earlier successes. **Learning Health → Adaptive reading** compares progress per hour for recent books, subjects and types of practice. The first pass continues in order.

Open [Learning Health](MODEL_PARALLEL.md#learning-health) to follow evaluation loss, compare improvement per active training hour and inspect retention across seven subjects. Short explanations beside each measurement show which direction is better. When progress stalls, the desktop reader automatically [tests one extra layer](MODEL_PARALLEL.md#automatic-layer-tests) on private copies. It only adds the layer if the larger copy passes the learning and retention checks.

**Distributed training in v0.1.16-alpha.** The desktop reader can reconstruct an update from a local copy and check it against the worker’s result. Two upgraded computers can also send smaller lossless layer differences over Holochain. **Learning Health → Network progress** keeps verified updates separate from signed reports of attempts, accepted steps, active time and test improvement. Reports start with the first lesson on the upgraded reader and remain available after disconnection. Computers running versions before v0.1.13-alpha can contribute verified updates but do not send these reports.

**Legacy browser workflow.** [Learn on one computer and add peers](#learn-on-one-computer-and-add-peers). Each device can train and update its own chat without a vote, roster, issuer or connection. With sharing enabled, independently trained branches exchange signed models through the original Holochain app. Each computer tests them against its own current model. A device can keep learning while others are offline.

**Experimental enrollment on an existing lineage.** [Schema 4](DYNAMIC_ENROLLMENT.md) lets a new key discover a transition signed by both original validators and request a time-limited contribution grant from a delegated issuer. All participant communication uses Holochain, including policy discovery and grants. Native networking, loopback controls and [approved external HTTPS readers](INTERNET_EDUCATION.md) remain available. No existing network has been migrated.

Nine previously unknown contributors verified grants under the same signed policy in a [12-conductor admission drill](NETWORK_BENCHMARKS.md#admission-measurements). The [acceptance report](GROWTH_REPORT.md) separates the two compact five-peer V3 training trials, [reader comparison](LANGUAGE_DEVELOPMENT.md#controlled-reader-comparison), [committee experiment](DISTRIBUTED_VALIDATION.md), [counted aggregation](HIERARCHICAL_AGGREGATION.md) and [simulated demand](NETWORK_BENCHMARKS.md). Run `python scripts/ci/verify_growth.py` in the activated environment to replay the public certificates. The [scalability audit](SCALABILITY.md) records remaining limits. The educational learner still depends on global profile reads and both validators.

For the educational network, complete steps 01 and 05 on [Linux](https://diogorafaelamadoalmeida.github.io/velveteen-network/#install-linux) or [Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#install-macos), then follow the [enrollment and service commands](CONTINUOUS_EDUCATION.md). Both platforms use Python 3.12 with the platform lock, Git, curl, Node.js 22+, npm, client 0.21.0 and Holochain 0.7.2. Verify the enabled ID with `node holochain/client/check-apps.mjs 8906` for the educational example or substitute your actual admin port. Do not mix the original pilot seed with the educational registry.

After enrollment, connect the dashboard to Holochain, review sharing consent and click **Train Velveteen now** once. The existing peer learner continues through training, validation, waiting, synchronization and cooling without a round limit. **Stop training now** persists across service restarts. Closing the tab leaves the peer running. See **Training activity and retention** for measured local work and separately certified network progress. Normal chats stay private.

The [four-conductor trial](LANGUAGE_DEVELOPMENT.md#approved-network-trial) incorporated seven updates into three approved generations. Literary loss fell, but exact answers remained at zero and V3's protected answer loss rose 0.70%. Run `python scripts/ci/verify_education_evidence.py` to check the [published signatures and measurements](evidence/continuous-education-v1/). [Reproduction instructions](LANGUAGE_DEVELOPMENT.md#verification-and-reproduction) cover the isolated dashboard drill.

The [automatic contributor pilot](#automatic-integration-of-registered-contributors) lets registered non-voting participants join an existing lineage, train locally and affect approved weights. Both validators must evaluate each selected update and approve the same aggregate. This earlier protocol uses the synchronization hApp and a verified schema 2 policy. See the [signed trial reports and replay instructions](#verify-recorded-learning-results).

For optional sharing, run a local Holochain conductor with the pilot hApp, compatible bootstrap and relay settings, and a peer service. `velveteen peer join` binds a local Ed25519 signing identity to the local Holochain agent. With sharing consent, the dashboard publishes provenance and hashes to the Holochain DHT. Online peers request signed updates over Holochain remote calls. An earlier exchange passed between hosted Linux and native macOS agents. Testing on independently operated machines remains open. See [the project handoff](PROGRESS.md#session-handoff) for measured results and remaining work.

## Choose the right network

The [parallel research report](PARALLEL_REPORT.md) records 16 Holochain conductors on one Linux laptop. Three approved generations included 9, 8 and 10 signed contributions. At peak, nine trainer processes overlapped across four groups. Those measurements belong to a disposable experimental network. Earlier signed lineages retain their original approval and aggregation rules.

| Goal | Start here | How chat selects a model |
| --- | --- | --- |
| Learn alone or with other computers | [Start local learning](#learn-on-one-computer-and-add-peers). Use the same seed and tokenizer for optional Holochain exchange. | Each computer automatically adopts improvements it measures locally. |
| Share locally evaluated models | Add [Holochain sharing](https://diogorafaelamadoalmeida.github.io/velveteen-network/#sharing) to the same local lineage. | The original transfer hApp delivers signed updates. Each device tests the model and blend independently. |
| Run one model across computers | Open [Online chat · Distributed model](MODEL_PARALLEL.md) to participate over Holochain. | Reachable computers contribute to a shared revision. Intermediate values can reveal prompts. |
| Resume an existing two-signature pilot | Use its [original approval procedure](#automatic-chat-updates-on-the-original-pilot) with the original policy, registry and key. | Both authorized signers are required on that lineage. |
| Train on an existing educational network | Complete steps 01 and 05, then use [educational setup](CONTINUOUS_EDUCATION.md) with `velveteen_sync.happ` in a separate sandbox. Schema 3 requires a reserved ID. On schema 4 follow [new participant enrollment](DYNAMIC_ENROLLMENT.md#new-participant). | Both original validators must approve each generation. A contribution grant gives no voting rights. |
| Rehearse parallel learning privately | The [schema 5 trial](PARALLEL_TRAINING.md) uses the synchronization hApp, a fresh network seed, disposable keys and isolated registries on one host. | Both original validators sign a [committee charter](PROTOCOL_TRANSITIONS.md). Work panels validate groups, intermediate panels check counted sums, and a final quorum certifies activation. |
| Test paged admission privately | [Sharded discovery](SHARDED_DISCOVERY.md) uses the separate `velveteen_sharded_v1.happ` and versioned DNA. | The signed policy sets the registrar threshold. The discovery drill tests admission and lookup separately from training. |
| Join an open training trial | After steps 01 and 05, follow [open training](OPEN_TRAINING.md) and [join after V1](PHYSICAL_NETWORK_TESTING.md#join-an-open-training-trial). Use a new local cell with the sharded hApp, verified offline readers and the original policy pin. | Three of four registrars sign a training grant. Reviewers certify assignments by identity prefix and check the sums. A separate final quorum approves the next model. |

The [signed open growth trial](evidence/open-prefix-v1/growth.json) grew from four to nine overlapping trainers in one running Holochain network. Five empty cells inherited V1 and contributed to V2. The 15 conductors shared one Linux host. A [separate hosted network](evidence/open-prefix-v1/hosted-growth.json) grew from four to six. The [acceptance report](OPEN_TRAINING.md#acceptance-report) separates native results from offline CPU trials and simulations. Sustained operation across independently operated devices remains unverified. A new [open trainer](scripts/ci/join_open.py) starts stopped. Review sharing on its loopback dashboard before choosing **Train Velveteen now**. Use `--resume` with the same local identity and conductor to retain your settings.

The private trials are opt-in and leave deployed networks unchanged. Never use live keys to rehearse a transition. All participant communication goes through Holochain. Keep the dashboard and local conductor interfaces on loopback. The bridge accepts `ws://` URLs with an explicit port on `127.0.0.1`, `localhost` or `[::1]`. Preserve Holochain’s native bootstrap, relay and transport settings.

### Verify an educational installation

On each authorized machine, activate the Python environment in the Holochain shell and run the matching read-only check from the repository root. Choose an unused path under `work/`. The check verifies the local runtime and packaged synchronization hApp without joining a network or creating a sandbox.

    # Linux x86_64
    python scripts/physical_preflight.py --expect linux-x86_64 --destination work/physical-rehearsal

    # Native Apple Silicon
    python scripts/physical_preflight.py --expect macos-arm64 --destination work/physical-rehearsal

For an established schema 4 network, bind the new identity and discover both endorsements using the installation’s trusted original schema 3 policy digest (`PIN`). Start the services with training off. After the first approved generation, the peer can retrieve the latest observed checkpoint, signed stage and assignment cursors through Holochain. At generation zero it needs a verified local seed. With the [example paths](CONTINUOUS_EDUCATION.md#start-the-services), check the selected model after synchronization.

    E=artifacts/education
    python scripts/verify_device.py --policy "$E/policy.json" --registry "$E/active.json" --pin "${PIN:?}" --minimum 1

Raise `--minimum` to the earliest expected generation. Compare the canonical model ID, weight hash and education digest on devices at the same height. A local check cannot prove the DHT has no newer generation. Request and verify the grant for that parent before enabling training. In the [local dashboard](http://127.0.0.1:8020), **Nodes connected** includes this computer when its peer reports an active connection, plus reachable peers in its sample. A zero calls for checking the conductor, peer heartbeat and configured ports.

See the [independent-device procedure](PHYSICAL_NETWORK_TESTING.md) for disconnect, recovery and persistent Stop checks. Local conductors and hosted runners provide separate evidence. Participant-owned hardware and separate internet connections still need independent validation.

## Quick start

This developer example trains a new seed from scratch. To exchange models with the pilot, use the [shared release checkpoint](https://diogorafaelamadoalmeida.github.io/velveteen-network/#seed) instead. Never train over an installed seed or reuse a prepared directory for different data.

Requirements: Python 3.12 or newer and a C/C++ runtime supported by PyTorch. Python 3.12 is recommended and tested on Linux x86_64 and native macOS Apple Silicon. Confirm the interpreter reports 3.12.x before creating the virtual environment. Platform markers select `torch==2.15.0+cpu` on Linux and `torch==2.15.0` on macOS; `requirements.lock` pins the transitive Python dependencies.

    python3.12 --version
    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.lock
    python -m pip install -e .

Prepare the bundled original fixture:

    velveteen prepare-dataset data/examples/seed.txt data/processed/seed --source "Velveteen original seed fixture" --license CC0-1.0

Train the tokenizer and a small randomly initialized model:

    velveteen train --dataset data/processed/seed --output artifacts/seed-run --steps 20 --vocab-size 320

Generate a short sample:

    velveteen generate --run artifacts/seed-run --prompt "Velveteen Network"

## Language-acquisition experiment

The original CC0 fixture remains a smoke test. To prepare reviewed English study data, inspect the approved catalog, download the source files with size and digest checks, and keep prepared corpora in the ignored local data directory:

    velveteen dataset sources
    mkdir -p work/language-development/raw
    velveteen dataset download pg-alice-11 --output work/language-development/raw/alice.txt
    velveteen dataset prepare pg-alice-11 --input work/language-development/raw/alice.txt --output data/processed/alice-v1
    velveteen dataset download pg-wizard-55 --output work/language-development/raw/wizard.txt
    velveteen dataset prepare pg-wizard-55 --input work/language-development/raw/wizard.txt --output work/language-development/wizard-holdout-v1

Wizard of Oz is a separate evaluation source in the initial study. Do not copy its training split into the Alice experiment. The scripts and fixed prompt files are in the language development and evaluation directories. See [the full study report](LANGUAGE_DEVELOPMENT.md) for measurements and a complete experiment command.

The seven local curriculum stages require measured scores to advance. To make complementary shards, provide the same stable participant roster JSON array to each participant. Its sorted order assigns one unique shard per participant. This local roster and progress ledger are not currently synchronized through Holochain. On the separate educational network, both validators must approve a shared candidate.

## Local dashboard and API

Start the browser dashboard with the local checkpoint:

    velveteen serve --run artifacts/seed-run --port 8000

Open <http://127.0.0.1:8000>. Stop the server with Ctrl-C. The server verifies and loads the checkpoint at startup, binds only to `127.0.0.1`, and uses Python's standard-library HTTP server; no additional package is required. Prompts are processed locally. The conversation transcript stays in browser memory and is not saved by the server.

For [automatic local learning](#learn-on-one-computer-and-add-peers), use the evolution commands below. For transfer-only publishing, install the matching hApp on the local conductor and issue an app token. Start the dashboard with a local identity file path (it can be created by the dashboard), the local conductor settings, and a prepared dataset:

    velveteen peer issue-token --admin-url ws://127.0.0.1:8888 --app-id velveteen_network --output artifacts/holochain.token
    velveteen serve --run artifacts/seed-run --contribute-dataset data/processed/my-data --identity artifacts/agents/my-agent.ed25519 --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token

In the dashboard, click **Create identity & connect**. If the configured identity file does not exist, the local server creates a mode-600 Ed25519 key. The button connects to the local Holochain app and publishes the signed profile to the Holochain DHT. No private key or app token is sent to the browser.

The dashboard action trains from the configured prepared dataset and the loaded checkpoint on the local CPU, saves a signed Safetensors delta on disk, and publishes public dataset/training metadata. A running `velveteen peer run` service serves that bundle in response to authenticated Holochain peer requests. The user must check the sharing consent box before starting. Raw dataset text is not uploaded; model updates may still reveal information about training data. The dashboard can optionally evaluate and save a candidate from signed updates by trusted agents. Candidate checkpoints require explicit selection as the next base. This action is available only when the dashboard was started with all contribution settings.

The conversation panel shows **Nodes connected**: this peer service plus trusted peers in closed mode, or discovered peers in open mode, that answer a Holochain remote presence call. It does not count every DHT profile or indicate that optimizer steps are running. The peer service writes this status to `artifacts/peer-node/network-status.json`; the dashboard reads that same path by default. If you choose another path, pass it to both `velveteen peer run --network-status-file ...` and `velveteen serve --network-status-file ...`.

The dashboard streams replies from both the original pilot checkpoint and conversation-format checkpoints. The pilot continues a plain-text transcript and can produce incoherent replies. The browser sends recent turns to the local model within the API limits. Generation uses only the last tokens that fit the checkpoint's context window. If a request fails before showing a reply, the browser restores the draft for retry and leaves it out of the next turn's history. Starting a new conversation clears the browser transcript. Chats are never submitted for training.

The JSON API is served from the same origin:

- `GET /api` lists endpoints and limits.
- `GET /api/health` reports the loaded checkpoint, model configuration, and `network.connected_nodes` (`0` when the peer node is offline or its status expires).
- `POST /api/chat` accepts `{"message":"...","history":[]}` and returns a generated `reply`. For streaming, add a unique `request_id` and send `Accept: text/event-stream`. The server chooses the prompt format for the loaded checkpoint.
- `POST /api/generate` accepts `{"prompt":"..."}` and returns generated `text`.
- `GET /api/peer` reports whether the configured local Holochain app has a joined peer profile.
- `POST /api/peer/join` creates or loads the configured local signing key and publishes its Holochain-bound peer profile after an explicit dashboard action.
- `GET /api/training` reports contribution setup, local training status and, during a timed wait, the remaining seconds. The standalone dashboard also reports storage usage and the reason for the wait.
- `POST /api/training` requires `{"confirm_share":true}` for sharing or `{"confirm_train":true}` for a local-only learner.
- `POST /api/training/stop` takes the current `job_id` and interrupts a timed wait immediately.

Generation options such as `max_new_tokens`, `temperature`, `top_k`, `top_p`, and `seed` are optional on both POST endpoints. Request sizes and token counts are bounded. The server does not enable CORS or listen on a network interface.

### Continuous training and storage

After updating the software, restart the dashboard and peer service with the same settings, identity, shared directory and conductor. Refresh the browser. The standalone dashboard starts with training off. After you consent and select **Train Velveteen now**, the worker continues across browser refreshes until you stop it or it encounters an error.

- **Continuous training.** The worker starts the next round as soon as the current round finishes its upload and required checks. There is no routine countdown. The worker runs one round at a time. Book downloads and peer exchanges still take time, and continuous work can keep your CPU busy.
- **Next resource check** means the machine needs to cool down or recover memory or disk space. The worker checks again automatically. **Stop training now** interrupts a resource check or book retry wait. A Holochain operation already dispatched can finish.
- **Shared** shows the active peer store. **History** shows dashboard output. New confirmed standalone updates can share one immutable tensor allocation across both locations, so adding the numbers would double-count some data. Never edit these files in place. Older updates remain available by signed ID through the updated Holochain peer. Preserve both directories together when backing up.

The active store allows 512 MiB and 2,000 bundles. The local dashboard history allows 2 GiB and 2,000 bundles. The worker keeps at least 512 MiB of free space in reserve and budgets for temporary training files. At a limit it pauses and retries, preserving signed history. If dashboard history fills up, stop the worker and back up older archived dashboard outputs to separate storage. Verify the backup before moving any originals. Keep the peer's shared directory, including its hidden history, intact. Hard links share one allocation, so keep an independent backup.

The standalone transfer pilot trains from its selected parent. Publishing more updates does not automatically advance the approved model. Registered learners keep their own cooldowns, signed assignments, validation and activation rules. A wait for another participant or for approval has no promised completion time.

### Learn on one computer and add peers

Start with the verified pilot seed from step 02 of the [Linux](https://diogorafaelamadoalmeida.github.io/velveteen-network/#seed) or [macOS](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#seed) guide. Keep the seed directory unchanged. Run the following only for a new key and new datasets. On an existing installation keep the original paths and skip the steps you have already completed.

    velveteen identity create --output artifacts/agents/my-agent.ed25519
    velveteen prepare-dataset data/examples/seed.txt data/processed/my-data --source "Velveteen original seed fixture" --license CC0-1.0
    velveteen dataset download pg-wizard-55 --output work/pilot-evaluation/wizard.txt
    velveteen dataset prepare pg-wizard-55 --input work/pilot-evaluation/wizard.txt --output data/processed/wizard-holdout-v1

The following command uses the bundled sample for offline training. The [reviewed book](data/language/README.md) provides separate evaluation text. The initial download contacts a Project Gutenberg mirror. Keep evaluation paragraphs, private chats and reserved exam material out of training. Start the dashboard in the activated environment.

    velveteen serve --run artifacts/seed-run --port 8000 \
      --identity artifacts/agents/my-agent.ed25519 \
      --contribute-dataset data/processed/my-data \
      --evaluation-dataset data/processed/wizard-holdout-v1 \
      --evolution-dir artifacts/local-evolution

Open [the dashboard](http://127.0.0.1:8000), review the consent box and choose **Train Velveteen now**. Without conductor arguments this works offline and shares nothing. Ten CPU steps per session and two threads are the defaults. Each session continues from the selected checkpoint. The next message uses the latest model that improved on the first evaluation split without losing ground on any additional `--evaluation-dataset` splits. A reply already in progress keeps its starting weights. A failed check leaves chat on its previous model. The history shows local training, peer merges and rollbacks.

**Discover books in the browser.** Append `--internet-education --discover-books` to the `velveteen serve` command with `--evolution-dir`. Keep your existing dataset and evaluation paths. Confirm each session in the dashboard to enable [automatic book discovery](INTERNET_EDUCATION.md). For the original three books, Alice, McGuffey and Aesop, use `--internet-education` alone with `--evolution-dir`. Both reading modes work with or without Holochain. Include your chosen flags again on future launches.

**Enable experts in the browser.** For the separate legacy workflow, add `--experts` to `velveteen serve` with `--evolution-dir` to train and use local experts. To share them, also add `--experts` to `velveteen peer run --open-network --evolution` below. The peer automatically caches and serves verified expert files even while dashboard training is off. Stop the peer to end these transfers. Keep the same flags on restart.

**Add Holochain exchange.** Keep the same key, seed, data and evolution directory. Stop the local dashboard. Follow steps 05–07 of the [platform guide](#first-install-and-restart) to start the original hApp and issue a private token. On first connection, complete the step 07 profile command once before launching either service.

    velveteen peer join --identity artifacts/agents/my-agent.ed25519 \
      --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 \
      --app-token-file artifacts/holochain.token

Append these options to the local dashboard command, matching your installation.

    --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 \
      --app-token-file artifacts/holochain.token --shared-dir artifacts/peer-shared

Refresh the browser and choose **Connect Holochain** if needed. Once the profile is connected, run the peer in another terminal. Use the same shared directory on this computer and each computer's own private identity and conductor.

    velveteen peer run --open-network --evolution --base-run artifacts/seed-run \
      --identity artifacts/agents/my-agent.ed25519 --shared-dir artifacts/peer-shared \
      --incoming-dir artifacts/peer-incoming --admin-url ws://127.0.0.1:8888 \
      --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token

Opt in again after starting the dashboard. Training continues if exchange fails. Public provenance and signed, cumulative weight changes may reveal training information. Chat transcripts stay local. While training is enabled, the learner checks up to one newly received model after each completed training attempt. Both that model and an equal blend with the current model must pass local tests. Peers can diverge. More computers create more opportunities for improvement, with no guarantee that each model will help.

**Stop and recover.** Closing the tab leaves the process running. Use **Stop training now** and wait for it to stop. A dashboard restart always starts idle. Retain the entire private evolution directory, its signed history and anchor, all checkpoints, the original seed, key and datasets. To undo the most recent selection, stop the dashboard and add `--rollback-evolution` to its command once. Omit the flag on later starts. The rollback is local and recorded. The default 2 GiB local learning budget and a 512 MiB free-space reserve can pause training. Choose 2, 4 or 8 GiB in the idle discovery dashboard or set the server’s starting limit with `--evolution-storage-gib`. No checkpoints are pruned. The separate outgoing peer store defaults to 512 MiB. To raise its limit to 2 GiB, set `VELVETEEN_SHARED_STORAGE_MIB=2048` for both the dashboard and the serving peer. Keep the same setting when restarting them. See [design and limits](ARCHITECTURE.md#local-learning-and-asynchronous-exchange).

### Automatic chat updates on the original pilot

This section describes the older two-signature lineage. Its historical rules and recovery commands remain available. For independent local decisions use [local learning](#learn-on-one-computer-and-add-peers).

Chat uses the most recent **locally verified generation**. A message in progress finishes on the model it started with. The next message checks the selected generation again. The chat header refreshes within about ten seconds. `GET /api/health` includes the exact generation, network model ID, local checkpoint ID and pilot status. A published contribution alone never changes the model.

On Linux or macOS, stop training and wait for any active reply to finish. From the existing checkout and virtual environment, prepare the original transfer pilot once. Use the same seed run and network status file as both services. The defaults are shown here.

    velveteen pilot --seed-run artifacts/seed-run --network-status-file artifacts/peer-node/network-status.json prepare

Restart the dashboard and peer with their original arguments and refresh the browser after saving any conversation you want to keep. Leave the conductor, identity, network seed and hApp in place. The private sibling directory `network-status.approved` holds the trust settings, verified history and recovery state. Keep it together with the original identity, its signing journal, model directories and peer storage. Preparation records the seed only. Training stays opt-in. The original standalone publisher remains available while waiting for validators. Its signed updates retain their original checkpoint IDs and remain separate from approved rounds.

**Only for an authorized validator.** Both independently operated validators need the same approved schema 2 policy for this exact seed, their own bound Holochain identities and matching independent holdouts. Use locally provisioned settings with a previously authenticated fingerprint of the canonical policy export. Never infer trust from discovery, use a test fingerprint, send keys, or share policy or vote files between participants. If these prerequisites are unavailable, leave the pilot waiting. The training dataset must be distinct from the evaluation material. Repeat `--evaluation-dataset` in policy order for additional regression checks.

    velveteen pilot --seed-run artifacts/seed-run --network-status-file artifacts/peer-node/network-status.json enroll \
      --policy "$LOCAL_POLICY" --policy-pin "$TRUSTED_POLICY_SHA256" --identity "$EXISTING_IDENTITY" \
      --training-dataset "$TRAINING_DATA" --evaluation-dataset "$INDEPENDENT_HOLDOUT"

The running pilot detects enrollment on its next poll. It starts with training off. After both operators opt in through **Train Velveteen now**, the peer trains one update per parent, evaluates eligible signed contributions and reconstructs the candidate locally. Each validator must approve the same parent, weights and contributor set. Both evaluate each selected update and the aggregate against every pinned holdout. The next round builds on the approved model. Inventory collection, transfer, validation and the other operator's availability can all take time. **Stop training now** persists across restarts. Already signed decisions can still finish an approval.

If verification fails, the running chat keeps its last verified model. A cold start without a verified selection refuses inference. Restore the original matching artifacts and history. For an intentional local rollback, run `velveteen generation --registry artifacts/peer-node/network-status.approved/active.json rollback --model-id "$EARLIER_MODEL_ID"` with training stopped. This retains later decisions and blocks further training from the old parent. See [the approval and recovery rules](ARCHITECTURE.md#approved-chat-on-the-transfer-pilot).

## Collaborative training prototype

The local collaboration workflow lets each agent fine-tune the same parent checkpoint on a prepared local dataset, export a signed Safetensors delta bundle, and let an aggregator combine compatible updates.

Create an Ed25519 identity on each participant machine. Keep the key local. Use the signed Holochain profile to advertise the public ID.

    velveteen identity create --output artifacts/agents/agent-a.ed25519
    velveteen identity show --key artifacts/agents/agent-a.ed25519

Each participant starts from the same base checkpoint and uses a prepared dataset with source and license metadata:

    velveteen contribute --base-run artifacts/seed-run --dataset data/processed/agent-a --identity artifacts/agents/agent-a.ed25519 --output artifacts/contributions/agent-a --name agent-a --steps 10 --seed 41

For peer exchange use only the Holochain transfer service below. A received local directory contains `manifest.json` and `update.safetensors`. The manifest signature binds the public-key identity, parent checkpoint, model configuration, tokenizer, dataset provenance hashes, training metadata, and delta hash. Treat update bundles as potentially sensitive: model updates can reveal information about their training data.

The aggregator verifies each signature, requires an explicit `--trusted-agent` allowlist, checks parent/config/tokenizer compatibility and tensor bounds, computes a deterministic uniform mean, then evaluates the candidate against a prepared validation dataset. It writes a new checkpoint branch without overwriting the parent:

    velveteen aggregate --base-run artifacts/seed-run --contribution artifacts/contributions/agent-a --contribution artifacts/contributions/agent-b --trusted-agent AGENT_A_FULL_ID --trusted-agent AGENT_B_FULL_ID --evaluation-dataset data/processed/holdout --output artifacts/rounds/round-0001

Replace the two example allowlist values with the full agent IDs printed by `velveteen identity show` for the corresponding keys.

To create candidates automatically after dashboard training, add these options to the normal `velveteen serve` command:

    --aggregate-evaluation-dataset data/processed/holdout
    --aggregate-trusted-agent AGENT_B_FULL_ID
    --aggregate-output artifacts/rounds

Pass the full signing ID of a peer whose updates you approve. A round uses the new local update and the latest compatible update from a trusted peer in the shared bundle directory. The dashboard waits up to two minutes for a peer bundle, then reports whether it saved a candidate, is missing a peer update, or rejected the merge. Each accepted round is saved under its local contribution ID. To use it for the next round, review its validation results and explicitly select it as the base on the participating nodes.

By default, aggregation rejects a candidate whose validation loss regresses by more than 2% relative to the parent. Passing the gate is not proof of general improvement, safety, or resistance to poisoning.

## Holochain peer-to-peer transfer

Velveteen transfers signed update bundles using Holochain remote calls between conductors running the same DNA. There is no shared HTTPS file endpoint, Tailscale dependency, router port-forwarding step, or model-file storage in the DHT. Holochain stores public identity/provenance/contribution metadata and the bundle hash. The contributor keeps its bundle on disk; the recipient's running local peer service receives bounded chunks through its Holochain app connection and writes the assembled files to its own disk.

This path requires both conductors to use the same hApp/DNA and compatible Holochain bootstrap and relay configuration. The source agent must be online and running `velveteen peer run` when a recipient requests its bundle. The recipient also needs `peer run` active to receive the chunks. Holochain remote calls are synchronous and end-to-end encrypted; if a peer is offline or unreachable, the request is retried in a later polling cycle. Holochain discovery and relay infrastructure still matter for connectivity. A relay may temporarily forward encrypted peer traffic when a direct route is unavailable, but Velveteen does not upload bundles to a shared file-storage service. The automated Linux/macOS exchange passed in CI; relay fallback and participant-owned machines remain to be validated.

### First install and restart

Follow the platform guide for first-time installation, checkpoint download, and the matching pilot hApp. After preparing the datasets, run the conductor in Terminal 1, authentication and the dashboard in Terminal 2, and the peer service in Terminal 3. [Linux installation](https://diogorafaelamadoalmeida.github.io/velveteen-network/#join) · [macOS installation](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#join)

Choose **Stop training now**, wait for **Training stopped** and finish any active reply. Press Ctrl+C in Terminals 3, 2 and 1 in that order. After stopping or rebooting, open Terminal 1 in the existing checkout with Holochain 0.7.2 available. For a single saved sandbox run the following.

    . .venv/bin/activate
    hc sandbox --force-admin-ports=8888 run --all

This uses the saved conductor data and Holochain identity from the sandbox recorded in `.hc`. The app interface on 8889 is restored from that data. If a port is occupied, use `lsof -nP -iTCP:8888 -iTCP:8889 -sTCP:LISTEN` to identify its owner and let the existing process shut down before restarting. For multiple saved sandboxes, use `hc sandbox list` and start the Velveteen sandbox by index.

Wait for **Conductor launched**. In Terminal 2, activate the existing environment and check which Velveteen app is enabled.

    . .venv/bin/activate
    node holochain/client/check-apps.mjs 8888

Holochain 0.7.2 keeps issued tokens in memory. Renew the token after a conductor restart or reboot, when it expires, or when recovering a missing app interface. If only the dashboard or peer service restarted, reuse the valid token. Replace the tutorial defaults below with the enabled app ID, ports and original token path for your installation.

    velveteen peer issue-token --admin-url ws://127.0.0.1:8888 \
      --app-id velveteen_network --app-port 8889 \
      --output artifacts/holochain.token --replace

This renews the token within a private temporary directory and atomically replaces the local file with mode 600 permissions. It reuses any compatible app interface or attaches a missing one. Resume the dashboard and peer service with the same seed, datasets, evolution directory, shared directory and Ed25519 key using the launch commands from steps 07 and 08 of the platform guide. Restart both services after renewing a token so they reload it.

To let **Connect Holochain** start the saved conductor, launch the configured dashboard from the checkout containing `.hc`, with Holochain 0.7.2 on PATH. Add `--conductor-passphrase-file /path/to/private-passphrase-file` to the dashboard command. This opt-in uses a mode-600 file containing your existing sandbox passphrase. If your installed app has a different ID, also pass `--app-id` with that ID. The button reuses an online conductor and renews the local token when needed. A separately running peer service must be restarted after token renewal.

The `Native platform and peer exchange` workflow performs fresh dependency installs on Linux x86_64 and native macOS Apple Silicon ARM64 runners, including transitive dependency consistency checks and an archived `pip inspect` report for each platform. It loads the shared checkpoint, trains and signs a contribution, registers a Holochain agent, receives and verifies the peer's signed contribution, and confirms the peer acknowledged the local contribution. [Run 15 passed on both platforms](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49101900341). The workflow also restarts the saved sandbox, checks the persisted identity registration and app interface, and renews authentication before exchanging updates.

### Developer build and transfer-only commands

The platform guides use the packaged pilot hApp. Skip this section for independent learning. If you are developing the hApp with a local Rust toolchain and cached dependencies, build it in a separate checkout.

    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown --offline
    hc dna pack holochain/dna
    hc app pack holochain/happ
    npm ci --prefix holochain/client

Install `holochain/happ/velveteen_network.happ` on each conductor and enable its local admin and app WebSocket interfaces. Then issue a local app token using each machine's own conductor settings:

    velveteen peer issue-token --admin-url ws://127.0.0.1:8888 --app-id velveteen_network --output artifacts/holochain.token

Create a local Ed25519 signing identity and publish its public binding to Holochain. The dashboard's **Create identity & connect** button can do this too:

    velveteen identity create --output artifacts/agents/my-agent.ed25519
    velveteen peer join --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --identity artifacts/agents/my-agent.ed25519

Start the peer service on each participating machine. The open-membership option accepts peers with valid, discoverable profiles; closed mode requires `--trusted-agent` IDs:

    velveteen peer run --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --identity artifacts/agents/my-agent.ed25519 --base-run artifacts/seed-run --shared-dir artifacts/peer-shared --incoming-dir artifacts/peer-incoming --open-network

The peer service listens to local Holochain app signals, polls the DHT for compatible contributions, requests missing bundles from their authors, and responds to requests for bundles saved on its own machine. Each received bundle is checked against its signed manifest, Holochain author and metadata, hashes, base checkpoint, model configuration, tensor bounds, and update-norm limit before it is saved. A validated local copy can be served to another peer. The basic peer command only downloads updates. Registered-contributor rounds can evaluate and incorporate them automatically under the separate [schema 2 policy](#automatic-integration-of-registered-contributors).

Contribute from the dashboard or the CLI. The dashboard stores the update locally and publishes its public provenance/metadata; online peer services request and transfer the bundle directly over Holochain:

    velveteen contribute --base-run artifacts/seed-run --dataset data/processed/agent-a --identity artifacts/agents/my-agent.ed25519 --output artifacts/contributions/agent-a --name agent-a --steps 10 --seed 41
    velveteen peer publish --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --bundle artifacts/contributions/agent-a --base-run artifacts/seed-run --identity artifacts/agents/my-agent.ed25519 --shared-dir artifacts/peer-shared

`velveteen peer sync` asks reachable peers for eligible contributions; keep `velveteen peer run` active on the receiving machine so it can accept the transfer signals and write the files. Bundles are limited to 128 MiB and use 256 KiB chunks, with a 1 MiB manifest cap. An acknowledgement lets senders stop retrying a completed transfer. If the source agent is offline, the request cannot complete; a validated peer that already has a local copy can relay it while online.

`Nodes connected` is based on Holochain remote-call presence probes to a rotating sample on schema 4 (all eligible discovered peers in earlier modes), plus the local agent. It measures responsive Holochain conductors, not active training. Transfer requests and public contribution metadata are visible to the shared Holochain network; signed deltas may reveal information about their training data. Open membership still allows Sybil participation and has no distributed denial-of-service protection. This is a research path, not a production-ready public network.

Run component tests:

    python -m pytest

## Holochain hApp

Building the hApp from source requires Holochain CLI/conductor 0.7.2, Rust, and the `wasm32-unknown-unknown` target. It pins the matching HDK 0.7.2 and HDI 0.8.2 crates. From the repository root:

    cargo test --workspace --locked
    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown
    hc dna pack holochain/dna
    hc app pack holochain/happ

The coordinator zome exposes peer-profile publishing/listing, dataset provenance publishing/listing, and contribution publishing/listing by dataset or parent checkpoint. Contributions must reference a published dataset record with the matching content ID. Holochain carries small public metadata and its authored action signatures. Dataset text, model weights, optimizer state, and update files remain local artifacts; the hApp records their hashes and does not verify their contents.

The default configuration is intentionally small for a CPU-only demonstration. Use --help for configuration options. A tiny corpus and a few optimizer steps only prove that initialization, training, checkpointing, recovery, and generation work; they do not establish benchmark quality.

## Research and governance

- Training inputs require a source and license record. Do not feed private user conversations into the pipeline without explicit authorization.
- Every checkpoint uses Safetensors for tensors and JSON for metadata. Never load an untrusted pickle checkpoint.
- A signed contribution proves who signed a byte sequence; it does not prove that the update is safe, private, or beneficial.
- A checkpoint rollback restores an earlier parameter state. It does not guarantee machine unlearning.
- The initial tokenizer identity is derived from its serialized vocabulary and merges. A model run refuses tokenizer mismatch.
- Neural updates remain local artifacts. The initial Holochain layer carries small authored metadata records and validation/index links, not model tensors or datasets.

Read ARCHITECTURE.md, TRAINING.md, SECURITY.md, RESEARCH.md, and ROADMAP.md before extending the protocol.

## Experimental local generation registry

The registry prototype is opt-in. Configure two trusted full signing IDs and a prepared independent evaluation dataset. Use the same datasets, in the same order, on each validator. Additional `--evaluation-dataset` arguments act as historical regression checks.

    velveteen generation --registry artifacts/active-model.json init \
      --seed-run artifacts/seed-run --member "$AGENT_A" --member "$AGENT_B" \
      --evaluation-dataset data/processed/holdout
    velveteen generation --registry artifacts/active-model.json status

Set `AGENT_A` and `AGENT_B` to the two signing IDs first. Add `--active-registry artifacts/active-model.json` to the dashboard's serve command to follow the selected checkpoint. The experimental `evaluate` command takes `--run`, `--identity`, the configured `--evaluation-dataset` files, and both `--contribution` directories. It independently rebuilds and evaluates the candidate and prints a signed approval as JSON. With two matching approval files and the local candidate, use:

    velveteen generation --registry artifacts/active-model.json activate \
      --run "$CANDIDATE_RUN" --approval approval-a.json --approval approval-b.json

Run the controlled three-round check from a checkout containing the pilot seed with `python scripts/ci/run_controlled_generations.py`. It performs real training, aggregation, independent evaluation and inference locally with two signing identities and separate registries. It uses synthetic lesson text and local artifact files.

Use `rollback --model-id "$PREVIOUS_MODEL_ID"` under the same registry to restore a previously verified local checkpoint. Add the same `--active-registry artifacts/active-model.json` option to `velveteen peer run` to follow the local selection on its next poll. For automatic activation across peers, use the learning pilot below. For full checkpoint retrieval after an outage, use the synchronization hApp.

## Autonomous two-node learning pilot

Use a separate checkout and sandbox on each Linux or macOS machine. Install the same `holochain/happ/velveteen_learning.happ` with the first-run commands in the platform guide, replacing the hApp path in the generate command. Both machines need the same seed checkpoint and the same pilot Holochain network settings. The learning hApp has a new DNA and forms a separate network from the existing transfer-only pilot. Keep the existing sandbox and keys for that network. In the new sandbox, bind the signing key with `velveteen peer join` before starting the closed learning pilot.

With the conductor running, issue the token and register the signing identity from the project directory:

    . .venv/bin/activate
    velveteen peer issue-token --admin-url ws://127.0.0.1:8888 \
      --app-id velveteen_network --app-port 8889 --output artifacts/holochain.token
    velveteen identity create --output artifacts/agents/my-agent.ed25519
    velveteen peer join --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 \
      --app-token-file artifacts/holochain.token --identity artifacts/agents/my-agent.ed25519

Run the identity creation command only if the key file does not exist. Exchange only the public signing agent IDs. To use the dashboard with a learner, use the same registry, token, identity and network status file. Add `--network-status-file artifacts/learning-network-status.json` to both service commands if they run alongside a separate pilot.

Set `LOCAL_AGENT` and `PEER_AGENT` to the two full signing IDs on each node. Prepare your own training data at `data/processed/local-training` and prepare the same independent evaluation data on both nodes at `data/processed/holdout`. Configure each registry once in Terminal 2:

    velveteen generation --registry artifacts/active-learning.json init \
      --seed-run artifacts/seed-run --member "$LOCAL_AGENT" --member "$PEER_AGENT" \
      --evaluation-dataset data/processed/holdout

Start the dashboard with the normal Holochain settings and add `--active-registry artifacts/active-learning.json`. Use the same identity and token paths in Terminal 3. Starting the following command opts in to repeated local training and sharing for up to three generations. It reuses the configured training dataset once per approved parent.

    velveteen peer run --admin-url ws://127.0.0.1:8888 \
      --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token \
      --identity artifacts/agents/my-agent.ed25519 --trusted-agent "$PEER_AGENT" \
      --base-run artifacts/seed-run --shared-dir artifacts/learning-shared \
      --incoming-dir artifacts/learning-incoming --active-registry artifacts/active-learning.json \
      --learning-dataset data/processed/local-training \
      --learning-evaluation data/processed/holdout --learning-steps 5 \
      --learning-threads 2 --learning-rounds 3 --learning-cooldown 30

The default local training budget is 300 seconds per attempt. Set `--learning-training-timeout` to change it. The learner checks the budget between optimizer steps and backs off after errors.

The pilot stages one contribution per member for the active network model, reconstructs the candidate from both signed updates, and publishes approval metadata to the Holochain DHT. Both validators must sign the exact same weights and lineage before activation. Approval and candidate state survives an application restart. The dashboard can pause or resume future learning ticks. Ctrl+C stops the peer process. Renew authentication after restarting the conductor as described in the platform guide.

Both nodes must retain the signed updates for reconstruction. The current pilot stops on incompatible model hashes or conflicting votes. There is no full-checkpoint retrieval fallback or Byzantine fault tolerance. A candidate rejected locally remains blocked on that parent. Additional evaluation datasets may be configured in matching order when initializing and running the pilot. Signed updates can reveal information about training data.

### Verify a physical Linux and macOS pilot

On both machines, start with a fresh learning registry and the same verified seed. Run the learner on both until each reports three `generation_activated` events. Record the model and parent IDs from each event. Use these commands on each machine to check the registry and the running inference engine:

    velveteen generation --registry artifacts/active-learning.json status
    curl -fsS http://127.0.0.1:8000/api/health
    curl -fsS http://127.0.0.1:8000/api/generate \
      -H 'Content-Type: application/json' \
      --data '{"prompt":"The beacon","max_new_tokens":1,"seed":17}'

Compare the network model ID, parent ID, and weight hash for every accepted generation across both registries. The inference response's checkpoint ID must match that machine's own active checkpoint ID. Local checkpoint IDs can differ because their artifact metadata differs. Keep the two learning directories and original signing keys so either node can resume a round after a restart.

The hosted workflow has demonstrated three consecutive autonomous rounds and live inference reload. Physical verification on the participant machines is pending. See [the verified lineage and evaluation losses](PROGRESS.md#autonomous-learning-pilot).

## Resilient checkpoint synchronization preview

Use the synchronization hApp to run a consumer or checkpoint provider without replaying historical training. Approval stays with the two validator identities pinned in the network policy. A registered peer may serve or download approved checkpoints. The original schema 1 policy accepts training updates from the two validators. Fresh networks can enable registered contributors with the schema 2 policy below.

### Prepare a parallel pilot

On Linux x86_64 use the [Linux installation guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/#join). On Apple Silicon use the [macOS installation guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#join). Use each guide's Python 3.12 environment, dependency and Holochain 0.7.2 setup in a separate checkout named `velveteen-sync`. Keep your working pilot checkout, sandbox and private keys in place. The commands below use ports 8896, 8897 and 8010 so the original pilot can remain on 8888, 8889 and 8000.

On either platform, install the prerequisites from Step 01 of your platform guide. For a fresh parallel checkout, use the following commands in place of that step's clone and dependency commands. On a machine with an existing synchronization checkout, open that checkout instead. The examples below assume it is at `~/velveteen-sync`; substitute its actual path throughout.

    git clone https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network.git ~/velveteen-sync
    cd ~/velveteen-sync
    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.lock
    python -m pip install -e .
    python -m pip check

Complete step 05 in this parallel checkout to install Node.js 22+, the locked client and both Holochain 0.7.2 tools. Verify the packaged hApp before generating a sandbox. The expected digest for this preview is `18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662`.

| Platform | Command from the parallel checkout |
| --- | --- |
| Linux x86_64 | `sha256sum holochain/happ/velveteen_sync.happ` |
| macOS Apple Silicon | `shasum -a 256 holochain/happ/velveteen_sync.happ` |

A validator exports the public trust configuration from its existing learning registry. This legacy procedure assumes a locally pinned network seed and policy digest. Compare the export with that pin. Use [Holochain discovery](DYNAMIC_ENROLLMENT.md) for upgraded educational networks. Keep a backup of this policy separate from the model cache.

    cd /path/to/existing/velveteen-network
    . .venv/bin/activate
    velveteen generation --registry artifacts/active-learning.json export-sync-policy > sync-policy.json
    python -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path('sync-policy.json').read_bytes()).hexdigest())"

This legacy example uses the participant's existing trusted local `sync-policy.json`. In Terminal 1, set `NETWORK_SEED` to the pilot's existing learning network seed if continuing its lineage after a coordinated upgrade, or to a new shared value for a fresh test network. For a new validator pair, export the policy after initializing the two registries as described below. Keep its membership and seed separate from the existing pilot. Use a fresh sandbox only for the fresh test network below. A fresh sandbox creates a new Holochain identity. Continuing a network with the original identity requires a verified coordinator update of the existing cell and a backup of its state. The fresh setup does not migrate that cell.

    cd ~/velveteen-sync
    . .venv/bin/activate
    NETWORK_SEED='replace-with-your-coordinated-test-network-seed'
    mkdir -p conductors
    hc sandbox --force-admin-ports=8896 generate \
      --app-id velveteen_sync --network-seed "$NETWORK_SEED" --root "$PWD/conductors" \
      --directories sync-pilot --run=8897 --in-process-lair \
      holochain/happ/velveteen_sync.happ network \
      --bootstrap https://dev-test-bootstrap2.holochain.org/ \
      quic https://use1-1.relay.n0.iroh-canary.iroh.link./

In Terminal 2, issue the first token. Keep the token and key files private.

    cd ~/velveteen-sync
    . .venv/bin/activate
    velveteen peer issue-token --admin-url ws://127.0.0.1:8896 \
      --app-id velveteen_sync --app-port 8897 --output artifacts/sync.token

Only a **new enrollment** needs the following key creation command. An existing participant uses its original signing key and conductor identity. If either is missing, restore the backup or coordinate re-enrollment with the validators.

    mkdir -p artifacts/agents
    velveteen identity create --output artifacts/agents/sync.ed25519

Register the participant and start the dashboard. Use the actual path of the enrolled signing key in every command.

    velveteen peer join --admin-url ws://127.0.0.1:8896 --app-url ws://127.0.0.1:8897 \
      --app-token-file artifacts/sync.token --identity artifacts/agents/sync.ed25519
    velveteen serve --port 8010 --active-registry artifacts/sync-active.json \
      --network-status-file artifacts/sync-network.json

Open [the local synchronization dashboard](http://127.0.0.1:8010). It can wait for an approved model with an empty registry. In Terminal 3, start the synchronizer. Omit `--consume-only` if you want to serve verified replicas. Consumers do not need a local seed checkpoint.

    cd ~/velveteen-sync
    . .venv/bin/activate
    velveteen peer run --admin-url ws://127.0.0.1:8896 --app-url ws://127.0.0.1:8897 \
      --app-token-file artifacts/sync.token --identity artifacts/agents/sync.ed25519 \
      --active-registry artifacts/sync-active.json --sync-policy sync-policy.json \
      --sync-dir artifacts/sync-cache --consume-only \
      --shared-dir artifacts/sync-shared --incoming-dir artifacts/sync-incoming \
      --network-status-file artifacts/sync-network.json

### Start a fresh two-validator pilot

On each of the two new validators, use Step 02 of the platform guide to download the seed into the parallel checkout. Prepare the local training data and the agreed independent holdout as described in the autonomous two-node pilot above. Both validators must have the same seed and holdout. In Terminal 3, activate the parallel environment and inspect the local public signing ID. Read registered Holochain profiles and set `LOCAL_AGENT` and `PEER_AGENT` accordingly.

    cd ~/velveteen-sync
    . .venv/bin/activate
    velveteen identity show --key artifacts/agents/sync.ed25519

Initialize each fresh registry once using the agreed IDs, seed and prepared holdout. Export the policy and compare the file digests on both machines before starting the peer service. Share the confirmed public policy with consumers.

    velveteen generation --registry artifacts/sync-active.json init \
      --seed-run artifacts/seed-run --member "${LOCAL_AGENT:?Set the local public signing ID}" \
      --member "${PEER_AGENT:?Set the other validators public signing ID}" \
      --evaluation-dataset data/processed/holdout
    velveteen generation --registry artifacts/sync-active.json export-sync-policy > sync-policy.json
    python -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path('sync-policy.json').read_bytes()).hexdigest())"

Each validator runs the following peer service in Terminal 3. It serves approved checkpoints and opts into three learning rounds. The dashboard can pause or resume learning. A consumer or non-voting replica uses the earlier peer command instead.

    velveteen peer run --admin-url ws://127.0.0.1:8896 --app-url ws://127.0.0.1:8897 \
      --app-token-file artifacts/sync.token --identity artifacts/agents/sync.ed25519 \
      --shared-dir artifacts/sync-shared --incoming-dir artifacts/sync-incoming \
      --network-status-file artifacts/sync-network.json --active-registry artifacts/sync-active.json \
      --sync-policy sync-policy.json --sync-dir artifacts/sync-cache --trusted-agent "$PEER_AGENT" \
      --learning-dataset data/processed/local-training --learning-evaluation data/processed/holdout \
      --learning-root artifacts/sync-learning --learning-steps 5 --learning-threads 2 --learning-rounds 3

### Check or restart a synchronization participant

With both peers running, check each machine from another terminal. Wait for synchronization to finish. Both `model_id` values and generation numbers should agree. An HTTP 503 from inference means that the dashboard is still waiting for a usable checkpoint.

    curl -fsS http://127.0.0.1:8010/api/learning
    curl -fsS http://127.0.0.1:8010/api/generate \
      -H 'Content-Type: application/json' \
      --data '{"prompt":"The beacon","max_new_tokens":1,"seed":17}'

To stop, press Ctrl+C in Terminal 3 and then Terminal 2. Stop Terminal 1 last. To resume, restart the existing sandbox in Terminal 1 from the same checkout and Holochain shell.

    cd ~/velveteen-sync
    . .venv/bin/activate
    hc sandbox --force-admin-ports=8896 run --all

Renew the token in Terminal 2 and repeat the dashboard command. In Terminal 3, activate the environment and repeat the peer command for your role. For a validator, set `PEER_AGENT` to the same enrolled peer's public signing ID.

    cd ~/velveteen-sync
    . .venv/bin/activate
    velveteen peer issue-token --admin-url ws://127.0.0.1:8896 \
      --app-id velveteen_sync --app-port 8897 --output artifacts/sync.token --replace

After model files are lost or corrupted, rerun the same peer command with the original trust policy and both enrolled identities intact. Use **Recover model state** or **Retry synchronization** to request an immediate poll. The synchronizer uses available verified local files and resumes partial downloads. If no provider can serve the latest verified model, it retries on later polls. Keep a private backup of the signing key and conductor state and a public backup of the pinned policy. For an update, stop services first, preserve the old checkout and verify the replacement hApp and policy before restarting. In-place upgrades of the working physical pilot have yet to be verified.

The defaults are 128 MiB per checkpoint, 512 MiB of download cache, three advertised generations, and 2 MiB/s per sender or receiver. Tune these with `--sync-max-mib`, `--sync-storage-mib`, `--sync-retain` and `--sync-rate-kib`. Set `--sync-upload-workers` to 1–4 to limit simultaneous replies. Workers share the configured upload bandwidth. Downloads use one outstanding chunk request at a time. Schema 1 supports up to 256 generations. Schema 2 follows signed parent links in pages and can continue beyond that depth. Replica availability depends on reachable peers. Test infrastructure, policy rotation and scale-out validation remain research work.

### Publish a contribution after synchronization

A registered non-voting participant can opt in to one bounded training round from its synchronized model. This command checks the approval chain before training and again before publication. It publishes the signed contribution under the approved network model ID. Schema 1 aggregates only its two configured members’ updates. Schema 2 independently evaluates eligible registered contributions. Keep the peer service running with the same shared directory to serve the new bundle.

    cd ~/velveteen-sync
    . .venv/bin/activate
    velveteen peer contribute-current --admin-url ws://127.0.0.1:8896 --app-url ws://127.0.0.1:8897 \
      --app-token-file artifacts/sync.token --identity artifacts/agents/sync.ed25519 \
      --registry artifacts/sync-active.json --sync-policy sync-policy.json \
      --dataset data/processed/my-data --steps 5 \
      --output "artifacts/contributions/$(date +%Y%m%d-%H%M%S)" --shared-dir artifacts/sync-shared

### Automatic integration of registered contributors

A **validator** independently evaluates updates and signs approvals. Both pinned validators must approve the same candidate. A **contributor** trains locally and serves its signed update. A **checkpoint replica** can download and serve approved weights without training. One process can fulfill multiple roles.

For a new schema 2 network, follow the synchronization setup above in a separate checkout with a new shared sandbox network seed. Register each signing key with its own Holochain identity. For the two validators, use the following initialization command in place of the schema 1 initialization. Set the same two public signing IDs and use identical seed weights and holdout data on both machines.

    velveteen generation --registry artifacts/sync-active.json init \
      --seed-run artifacts/seed-run --member "${LOCAL_AGENT:?Set your public validator ID}" \
      --member "${PEER_AGENT:?Set the other public validator ID}" \
      --evaluation-dataset data/processed/holdout --dynamic-contributors \
      --round-seconds 120 --round-max-contributors 8 --round-max-age 86400 \
      --round-max-update-norm 10 --round-min-improvement 0.000001
    velveteen generation --registry artifacts/sync-active.json export-sync-policy > sync-policy.json

Both validators check their exports against the existing local trust settings. This legacy mode requires a locally provisioned policy. Start the validator peer command above with `--learning-rounds 0` for continuing rounds. On every training participant, preserve the signing key, its adjacent `.round-journal` directory and the original conductor across restarts. An existing registry pins its policy for its entire lineage. Keep the existing installation when setting up a separate schema 2 network.

A new contributor follows the enrollment and dashboard steps under **Resilient checkpoint synchronization preview** with the same hApp, network seed and verified policy. Leave its sync registry and model cache empty. Prepare a local dataset using Step 04 of your platform guide, then run this in Terminal 3. The dataset path below assumes the output directory from the guide is `data/processed/my-data`; substitute the directory you actually prepared.

    cd ~/velveteen-sync
    . .venv/bin/activate
    velveteen peer run --admin-url ws://127.0.0.1:8896 --app-url ws://127.0.0.1:8897 \
      --app-token-file artifacts/sync.token --identity artifacts/agents/sync.ed25519 \
      --active-registry artifacts/sync-active.json --sync-policy sync-policy.json \
      --sync-dir artifacts/sync-cache --shared-dir artifacts/sync-shared \
      --incoming-dir artifacts/sync-incoming --network-status-file artifacts/sync-network.json \
      --learning-dataset data/processed/my-data --learning-root artifacts/sync-learning \
      --learning-steps 5 --learning-threads 1 --learning-rounds 0 --learning-cooldown 60

The peer verifies the lineage, installs the latest approved checkpoint, trains and publishes once per parent. It serves the update while online. A validator that already has the bundle can serve the other validator if the author leaves. After approval, the peer verifies the new weights and repeats. Use the same command after restarting. Both validators must return before a new generation can activate.

On the dashboard, **published** means the network has the signed update reference. **Accepted** means a validator verified the bundle and measured a sufficient improvement on its holdout. **Incorporated** means both validators signed a generation that lists that contribution ID. Expand generation history for the parent, canonical weights, incorporated IDs and per-validator results. The connected contributor count measures reachable identities seen submitting to the local current round. It can lag by a poll. A validator also shows its recent local rejection and exclusion reasons under the relevant generation. The full local record remains in each parent’s `evaluations.json`. Pause stops training at the next optimizer-step boundary. Resume restarts an unfinished local update. Ctrl+C stops the peer service.

Each validator starts its collection window after two distinct updates qualify. New networks allow announced files two more collection intervals to arrive, with this extra wait bounded between 180 and 360 seconds. Each validator signs at most one initial inventory per parent. Within capacity, the two validators have priority, then public signing IDs sort lexicographically. Conflicting submissions from one identity are excluded. Observed late and unavailable updates receive local reasons.

If the inventories differ, both validators recheck only IDs already named by either signer. Each checks delayed files independently before signing one reconciliation inventory. Only matching IDs in both final inventories enter aggregation, with one equal-weight delta per identity. Fewer than two qualifying updates, a persistent split or a failed final holdout gate keeps the parent active.

Existing schema 2 networks without `reconcile_partial` keep their signed policy. They wait up to one extra collection interval capped at 180 seconds, and reconcile only if fewer than two entries overlap. Keep existing trust files and signing journals intact. To use the new rule, upgrade all participants and initialize a separate network with a fresh policy and a separate registry. Never edit signed history to change the policy.

The primary holdout must improve by the configured minimum for each individual update and the final candidate. Additional pinned holdouts must show no regression. Use independently sourced evaluation material and keep it separate from training. Distinct dataset IDs alone cannot detect copied passages. A lower pilot loss measures performance on those samples only. It cannot establish general intelligence, prevent all poisoning or ensure one signing identity per person.

Start on a consumer CPU with one learning thread. `--learning-steps`, `--learning-cooldown` (seconds), and `--learning-training-timeout` bound training work. `--learning-memory-mib` caps the estimated tensor working set. Framework overhead and process memory vary. `--learning-storage-mib` limits local round storage. Completed payloads age out with `--sync-retain`; signed history, decisions, the active checkpoint and rollback checkpoint are retained. The checkpoint transfer rate and cache limits are listed above. Keep signing keys, validator journals and conductor backups outside disposable model storage.

### Verify recorded learning results

The final hosted runs used the released pilot checkpoint and independent Holochain conductors. In every pair the third participant started without weights, synchronized at V3, ran inference and contributed to V4–V9. The fourth participant rejoined with the original identity after two missed generations. Both validators agreed on all nine generations. The depth test ran separately on each host with a compact decoder.

| GitHub Actions run | Archived signed reports | V9 canonical weight hash prefix |
| --- | --- | --- |
| [Linux and macOS 15 ARM64](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49654781638) | [Run 49654781638](evidence/49654781638) | `b33948635309` |
| [Linux and macOS 26 ARM64](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49654854188) | [Run 49654854188](evidence/49654854188) | `bf1fcaf74385` |
| [Two Linux hosts](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49654855359) | [Run 49654855359](evidence/49654855359) | `f55a566fdb23` |

Each run is an independent network. Compare the hashes of participants within the same run. The two sides of each hosted experiment are saved in separate directories. To verify all three pairs from a checkout with the virtual environment active, run

    for run in 49654781638 49654854188 49654855359; do
      python scripts/ci/verify_contributor_evidence.py evidence/"$run"/*/dynamic-rounds.json
      python scripts/ci/verify_contributor_evidence.py evidence/"$run"/*/deep-lineage.json
    done

From the checkout with the virtual environment active, verify the public Linux reports with the following command.

    python scripts/ci/verify_contributor_evidence.py evidence/dynamic-v4-linux.json evidence/late-join-v4-linux.json evidence/dynamic-v101-linux.json
    python scripts/ci/verify_contributor_evidence.py evidence/compact-v9-first.json evidence/compact-v9-second.json

The paired reports cover nine genuinely trained generations on independent conductors on one Linux host. The first non-voter joined at V3 and contributed to V4–V9. The second contributed to V5, missed V6 and V7, and returned for V8 and V9. Both validators excluded six invalid submissions while incorporating four legitimate V9 updates. All four active checkpoints had identical canonical weights. The separate V101 depth trial uses 100 synthetic ancestors and one genuinely trained generation.

To reproduce the compact Linux trial, run the following command with the pinned CPU dependencies. It retrains V1–V8 from the public fixture lessons with fresh disposable keys. It checks every approved weight hash, the four original V8 signatures and delta file digests, and the change in weights when omitting the new V4 participant or the returning V8 participant. It needs no conductor, private test keys or downloaded model weights. Exact numerical reproduction on other CPU architectures has not been established.

    python scripts/ci/replay_compact_trial.py

The verifier checks both Ed25519 approvals, the measurements for each contribution and the aggregate, and the model ID derived from the canonical weight hash and parent. The public reports identify disposable test signers. A live network must verify its own pinned validator IDs. The test harness records the counterfactual and activation observations separately from the signed generation. The compact replay regenerates the example weights from public lessons. The hosted reports retain hashes and measurements, without the model files.

For a new paired workflow run, download both `learning-lineage-*` artifacts into separate directories under `lineage`. Run the following checks from the checkout.

    python scripts/ci/verify_contributor_evidence.py lineage/*/dynamic-rounds.json
    python scripts/ci/verify_contributor_evidence.py lineage/*/deep-lineage.json

The first command checks nine genuinely trained generations, including contributor recovery and the invalid submissions. The second checks a separate experiment that uses 100 synthetic ancestors followed by one genuinely trained generation, V101.
