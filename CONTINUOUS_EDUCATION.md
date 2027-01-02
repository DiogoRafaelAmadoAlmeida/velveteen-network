# Continuous decentralized education

## Which service is active

The v0.1.17-alpha desktop reader offers a [mixed curriculum](INTERNET_EDUCATION.md#mixed-curriculum). Its optional public lessons and additional local checks belong to the shared decoder. The educational service below retains its original data, consent, roster and approval rules.

For **Velveteen Network v0.1.5-alpha**, follow the [desktop guide](desktop/README.md) or [independent browser learner](README.md#learn-on-one-computer-and-add-peers). Both support [book discovery](INTERNET_EDUCATION.md) and [expert training](EXPERTS.md) on one computer, with optional Holochain replication. No enrollment or external approval is required for those modes. Desktop also offers a separate [distributed model](MODEL_PARALLEL.md) with layer sharding, automatic cooperation after opt-in and progressive growth. Any participating computer can enable its own book reader. Others can continue learning if the first goes offline, provided a reader, sufficient capacity and a copy of every layer remain available.

The installation procedure below uses the established educational service. It keeps its historical approvals and enrollment rules. The isolated [schema 5 experiment](PARALLEL_TRAINING.md) binds the same **Train Velveteen now** and **Stop** controls to a separate registry. It calls the existing lesson generator, local optimizer and gated publisher. The rehearsal submits consent only to a disposable participant's own loopback API. It sets a finite observation horizon and requests Stop. It does not install a user service or enable a production committee mode.

The experimental dashboard distinguishes a locally verified certificate, a discovered tip, scheduled slots and actual observed work. A root count alone says nothing about a particular user's inclusion. Stopping stays available if proof replay fails. On rollback the registry retains the full certified suffix and each signer's journal. Reverify and reinstall the certified head before attempting further training. Never erase a journal to resolve a conflict.

### Joining the open training experiment

The separate [open training trial](OPEN_TRAINING.md) uses `velveteen_sharded_v1.happ`, a charter signed by both founders and [replicated admission](OPEN_ADMISSION.md). The trial host uses private loopback Holochain infrastructure. Keep the existing service and all its credentials separate. An established schema 3 or 4 learner cannot switch protocols by changing its token or replacing the hApp.

After the trial certifies V1, follow the [standalone joining instructions](PHYSICAL_NETWORK_TESTING.md#join-an-open-training-trial) with the original trust pin and [three verified local readers](INTERNET_EDUCATION.md#prepare-offline-readers-for-open-training). The new dashboard starts with training off. After **Train Velveteen now**, the learner verifies the visible signed history, requests admission and retrieves the approved model through Holochain. It can offer work for that parent. A grant alone does not guarantee an assignment or incorporation.

Choose **Stop training now** to pause the open learner. Closing the tab or exiting the process leaves its saved preference intact. Restart the same command with `--resume`, the original private directory and the same conductor identity. An enabled learner can continue under its saved consent. A stopped learner waits for another explicit start.

## Daily use

For the established service, configure all three local processes and open the [educational dashboard](http://127.0.0.1:8020). If needed, click **Connect Holochain**. A connected participant already sees **Disconnect Holochain**. Review the disclosure, check the sharing box and click **Train Velveteen now** once. Leave the conductor and peer service running. You may close the browser. The peer automatically selects verified material, trains bounded rounds and follows the newest compatible model. Both validators must approve the same candidate.

**Stop training now** persists your choice immediately. Wait for **Training stopped** before resuming. A CPU step, evaluation or network call already under way can take time to return. An already dispatched write cannot be recalled. The peer checks cancellation before new publications. Synchronization, serving previously published files and local inference remain available. A compatible interrupted lesson resumes from its last saved optimizer and random state. A newer approved parent supersedes that assignment.

Expand **Training activity and retention** to see the current stage, model, input counts, sampled sources, validation losses and exact-answer scores. A completed local round, an announced update, a validator's local decision and incorporation in a two-signature certificate are separate events. The approved token counter can include replay. A shard can cycle after its material is exhausted. No percentage measures intelligence.

Ordinary chat and local feedback are outside the approved lesson stream. The network receives signed updates and public metadata including participant IDs, dataset provenance, counts and evaluation results. Updates may disclose information about training sources. Never put personal data, keys, private files or dashboard conversations in the educational catalog.

The [four-participant trial](LANGUAGE_DEVELOPMENT.md#approved-network-trial) shows how to verify the three signed generations and interpret their scores. The experimental model remains at language foundations. It cannot yet hold a reliable conversation.

## Before joining

Choose the policy already in force. Legacy schema 3 has two validators and two to eight reserved participants. **For an upgraded schema 4 network**, follow [dynamic enrollment](DYNAMIC_ENROLLMENT.md) before enabling training. It uses Holochain to discover the authorized policy, request admission and obtain a lease. Existing models and services are never automatically converted. Both routes require trusted network settings and a reachable checkpoint provider.

1. Complete step 01 and the Holochain tools section of the [Linux](https://diogorafaelamadoalmeida.github.io/velveteen-network/#install-linux) or [native Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#install-macos) guide. Reuse an up-to-date installation. Use Python 3.12 with the platform lock, Git, curl, Node.js 22+, npm and Holochain CLI and conductor 0.7.2. The pinned client is 0.21.0. No GPU is required.
2. Keep several GB free for weights, temporary deltas, cache and conductor data. Use the same software revision on all participants. Start each terminal in the project root. Only the conductor terminal moves into the separate sandbox directory. Choose unused ports if these are occupied.
3. Check that the packaged synchronization hApp SHA-256 equals `18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662`. On Linux run `sha256sum holochain/happ/velveteen_sync.happ`. On macOS run `shasum -a 256 holochain/happ/velveteen_sync.happ`. Use a separate sandbox, registry, token and identity with the correct educational network seed. Keep existing services, checkpoint paths and signing journals intact.

## First installation only

In Terminal 1, use the Holochain shell. Set `NETWORK_SEED` to the installation's trusted educational network seed. Do not generate a second sandbox when returning.

```sh
. .venv/bin/activate
project="$PWD"
mkdir -p artifacts/education/sandbox/conductors
cd artifacts/education/sandbox
hc sandbox --force-admin-ports=8906 generate \
  --app-id velveteen_education --network-seed "${NETWORK_SEED:?Set the existing educational seed}" \
  --root "$PWD/conductors" --directories education --run=8907 --in-process-lair \
  "$project/holochain/happ/velveteen_sync.happ" network \
  --bootstrap https://dev-test-bootstrap2.holochain.org/ \
  quic https://use1-1.relay.n0.iroh-canary.iroh.link./
```

Wait for **Conductor launched**. In Terminal 2, verify the enabled app. Use the exact same ID and ports throughout. Issue the first local token, enroll and prepare the two original development holdouts. Only create a key for a new identity. If the validators already reserved your ID, use its original key in place of the creation line.

```sh
. .venv/bin/activate
E=artifacts/education
node holochain/client/check-apps.mjs 8906
velveteen peer issue-token --admin-url ws://127.0.0.1:8906 --app-id velveteen_education \
  --app-port 8907 --output "$E/app.token"
velveteen identity create --output "$E/agent.ed25519"
velveteen peer join --identity "$E/agent.ed25519" --app-token-file "$E/app.token" \
  --admin-url ws://127.0.0.1:8906 --app-url ws://127.0.0.1:8907
velveteen identity show --key "$E/agent.ed25519"
python scripts/language/education_material.py "$E/evaluation"
```

The join command publishes a signed Holochain binding. On schema 4, return to [policy discovery](DYNAMIC_ENROLLMENT.md#new-participant) now. Keep secrets and the adjacent signing journal private. The peer acquires a pinned Project Gutenberg text over HTTPS on demand (Alice on schema 3 or one of [three approved readers](INTERNET_EDUCATION.md) on schema 4) and validates its size, digest and prepared split. Check the source licensing for your location. A preverified split can be installed once at `artifacts/education/material/alice`. For offline use, the prepared dataset ID must be `sha256:8266d7c1467bfd2aaaf95d59ea9c69abca05a22b5d73c97436cb2362525e9a4c`. No personal training folder is used.

### Validator setup for a fresh lineage

Both validators independently obtain and verify the same Velveteen SFT seed and tokenizer from the [language experiment](LANGUAGE_DEVELOPMENT.md). It is a separate 5,263,360-parameter starting model. The small public transfer-pilot archive is incompatible. The trial's exact weight and tokenizer hashes are recorded in [the replay report](evidence/continuous-education-v1/replay.json). A reproduction with different weights has a different identity. Do not accept an unverified replacement. The trial seed model ID is `sha256:9ca85e0d7916c330faa9225ccde9c0fc0dabf1ba0628ef805aeaaade5e8fcbf6`.

Set `SEED_RUN` to the verified checkpoint run directory. Set `A`, `B` and `C` to the full public IDs of the validators and participant. Repeat the participant flag for every additional reserved ID. The example uses a four-contribution bound and 60-second collection period. When starting from V0, any participant training immediately at genesis needs the same verified seed and initialized registry. A participant joining after approval skips initialization and needs only the public policy and evaluation data.

```sh
. .venv/bin/activate
E=artifacts/education
velveteen generation --registry "$E/active.json" init \
  --seed-run "${SEED_RUN:?Set the verified seed directory}" --member "${A:?}" --member "${B:?}" \
  --dynamic-contributors --round-max-contributors 4 --round-seconds 60 \
  --education-participant "$A" --education-participant "$B" --education-participant "${C:?}" \
  --evaluation-dataset "$E/evaluation/reading" --evaluation-dataset "$E/evaluation/knowledge"
velveteen generation --registry "$E/active.json" export-sync-policy > "$E/policy.json"
python -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path('artifacts/education/policy.json').read_bytes()).hexdigest())"
```

This legacy initialization assumes the model, ordered holdouts, roster and network settings are already pinned locally. Check the exported digest on each validator. Never forward a registry, token or key. For an explicit transition, follow the [validator rehearsal](DYNAMIC_ENROLLMENT.md#explicit-validator-transition-rehearsal). Upgraded peers discover both signed endorsements through Holochain. After V0, they verify the chain and fetch only the latest approved checkpoint.

## Start the services

In Terminal 2, start the peer. Keep this process running. The educational mode has no generation limit and stays off until consent. Both validators and contributors use the same commands with their own credentials.

```sh
. .venv/bin/activate
E=artifacts/education
velveteen peer run --identity "$E/agent.ed25519" --app-token-file "$E/app.token" \
  --admin-url ws://127.0.0.1:8906 --app-url ws://127.0.0.1:8907 \
  --education-app-id velveteen_education --sync-policy "$E/policy.json" \
  --active-registry "$E/active.json" --network-status-file "$E/network.json" \
  --sync-dir "$E/checkpoints" --shared-dir "$E/shared" --incoming-dir "$E/incoming" \
  --learning-root "$E/rounds" --education-cache "$E/material" \
  --learning-evaluation "$E/evaluation/reading" --learning-evaluation "$E/evaluation/knowledge" \
  --learning-threads 1 --learning-batch-size 2 --learning-steps 12 \
  --learning-cooldown 30 --learning-training-timeout 300 --poll-interval 30 \
  --learning-memory-mib 1024 --learning-storage-mib 1536 --sync-storage-mib 512 \
  --sync-retain 3 --sync-rate-kib 2048 --education-download-kib 512 --thermal-limit-c 90
```

In Terminal 3, start the dashboard. Do not supply a custom training dataset or a second learning worker.

```sh
. .venv/bin/activate
E=artifacts/education
velveteen serve --port 8020 --active-registry "$E/active.json" \
  --network-status-file "$E/network.json" --identity "$E/agent.ed25519" \
  --admin-url ws://127.0.0.1:8906 --app-url ws://127.0.0.1:8907 \
  --app-id velveteen_education --app-token-file "$E/app.token" --shared-dir "$E/shared"
```

Return to [daily use](#daily-use). Each validator also needs to consent and start its own worker. One participant cannot enable training on another computer.

## Restart and troubleshooting

After a reboot, start the saved conductor in Terminal 1 using the same Holochain environment. Use the saved sandbox passphrase if asked. This example assumes a dedicated directory containing only the educational sandbox.

```sh
. .venv/bin/activate
cd artifacts/education/sandbox
hc sandbox --force-admin-ports=8906 run --all
```

Repeat only the two service commands. The example explicitly permits the peer to replace an expired or rejected local app token for the named enabled app on loopback. For a missing token, reissue it with the original command. If the file exists and needs manual renewal, append `--replace`. Do not replace the identity. If the dashboard reports Holochain unavailable, verify the conductor, enabled app ID and exact ports first. This setup installs no operating-system startup service. Restarting the peer restores the last durable preference, including a deliberate stop.

- **Waiting for approval** means the current update cannot be counted as incorporated yet. A provider and two independent validators must be reachable for progress. A missing provider delays checkpoint installation. A learner with no reachable validators waits. Persistent failures back off. Check the peer log locally without publishing it.
- **Training needs attention** means a policy, provenance, resource or verification check needs review. Fix the cause and stop and resume the learner. Do not edit the policy, clear the signing journal, skip evaluation or lower approval requirements. Rejected candidates may leave the generation unchanged until coordinated remediation.
- **Resource limits** apply to work per round. Use 1–4 threads, 1–8 examples per batch and 1–100 steps. Training timeout covers the optimizer loop. Memory is an estimated tensor budget plus sampled worker RSS, not a system-wide limit. Storage settings cover the learning directory and checkpoint cache separately. Reserve additional space for the conductor, journals and transport copies. The rate applies per checkpoint direction, to the approved source download and to outgoing delta streams on this peer. Other peers control their uploads. On Linux, supported CPU sensors trigger cooling. Unavailable sensors report no value. Use conservative settings where temperature readings are unavailable.
- **Recovery** keeps local lesson counts, immutable signed decisions and verified certificates separate. Keep the active and previous model, cache, identity, sidecars and journals together. A local rollback pauses progression. It cannot revoke published contributions. A final-stage learner continues practice subject to the same gates.
