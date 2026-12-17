# Progress

Updated: 2026-12-17

## Session handoff

### Pilot chat replies

The local dashboard at `83c345a` requested streaming with every chat. With the original pilot checkpoint the same synthetic greeting returned HTTP 409 (`streaming_unavailable`) for streaming and HTTP 200 for JSON. The updated [chat path](ARCHITECTURE.md#chat-compatibility) preserves the pilot's plain-text prompt and the newer tokenizer's separate conversation format. The browser also handles the specific older-server refusal, restores failed drafts and limits history to recent pairs. The checkpoint and tokenizer are unchanged.

After an authorized dashboard-only restart, both modes returned HTTP 200 and identical visible text for a 15-token seeded request. The browser displayed two successive local replies including a follow-up. The output was incoherent, so this measures working delivery only. The peer and conductor processes, checkpoint and signing identity stayed unchanged. Training remained idle and the dashboard showed one connected node. The earlier pending restart for adaptive scheduling was completed before this repair.

Linux verification passed 334 Python tests with one platform skip in 112.11 seconds, 16 dashboard tests, four Holochain client tests and five historical evidence checks. The focused command is `python -m pytest tests/test_server_streaming.py tests/test_conversation.py tests/test_model.py` followed by `node --test tests/dashboard_parallel.test.mjs`. For future language-quality comparisons, evaluate conversation training on a separate authorized lineage. Keep the pilot checkpoint and its signed updates together.

### Standalone dashboard pacing

This change builds on `f5ae709` on `main`. See [training intervals and storage](README.md#training-intervals-and-storage) and [the implementation boundaries](ARCHITECTURE.md#local-pacing-and-lossless-storage-management). It changes the transfer pilot's local work schedule. The sharded training milestone below keeps its own activation and validation rules.

- The loop in `server.py` now samples local resources before each round and reuses a bounded Holochain bridge and verified working-set index. A successful publication starts an adaptive rest. Aggregation time counts toward the rest. Stop interrupts the timer. Dashboard polls display remaining time, resource rechecks and storage. Managed workers only advertise cooldown deadlines that they know.
- `pilot_storage.py` deduplicates confirmed tensors on supporting filesystems. It rotates only verified, marked standalone publications into a bounded local archive when a compatible peer holds the history lease. A sender pins paths through its final Holochain acknowledgment. Unconfirmed data, historical originals and validation inputs are protected. A full history causes an interruptible resource wait. Archiving signed content cannot reclaim its last physical allocation.
- An early isolated one-thread check used a 7,552-parameter CPU fixture, four steps and a scripted conductor. Its original gap was 60.186 seconds and four adaptive gaps had a median of 2.137 seconds. This measured scheduling and real local computation with simulated publication. Under concurrent test load, a separate native run had a median of 27.099 seconds across four gaps after connection reuse. The one-minute load average could remain elevated even with free CPU time. Linux now measures idle ticks across each round as well.
- Final controlled comparison on one Linux laptop used the original transfer hApp in a fresh sandbox, a private native Kitsune bootstrap and relay, one disposable identity, synthetic paragraphs (96 training and 24 validation), a randomly initialized 1,291,200-parameter model, ten steps, two CPU threads and 2,560 input tokens per update. The previous server from `f5ae709` and the revised server used the same parent and conductor, in that order. Polling every 50 ms measured entry into the post-publication wait. One fixed gap took 67.052 s. The four adaptive gaps were 4.141, 4.088, 6.308 and 13.040 s (median 5.225 s). The first three rests were 2.26, 2.23 and 2.21 s. Elevated load extended the fourth to 10.32 s. The timer cleared on Stop, cancellation was observed in 0.0102 s and there was no further publication during an 8.5 s observation. Rechecking all seven Holochain records, signed manifests, tensor hashes and the unchanged parent succeeded. The private test processes shut down. This is a local publication measurement. No independent participant, approval throughput or change in model quality was measured.
- Each new 5,169,776-byte update used one tensor allocation across the two paths instead of two. In a separate offline pressure test, a simulated 20 MiB working-set budget and reader lease moved four of the five real signed bundles to the archive. Transfer locking delayed rotation, and all five verified after reopening the store. A private browser fixture showed a decreasing timer and working Stop button. No live pilot session was started or resumed.
- The active pilot reported one connected node and training stopped after six publications. After authorization, both pilot services restarted with the adaptive scheduler and archive reader available. The same conductor stayed up, and all 17 shared bundles remained present. Keep the existing identity, local conductor and paths. The original signed updates remain untouched. Re-run the focused checks with `python -m pytest tests/test_pacing.py tests/test_pilot_training.py tests/test_pilot_archive.py tests/test_managed_countdown.py` and `node --test tests/dashboard_parallel.test.mjs`. Next, exercise archival backfill across independently operated, authorized native peers. The experimental protocol work continues below.

Linux verification passed 332 Python tests with one platform skip in 97.48 seconds, ten dashboard tests, four Holochain client tests and five historical evidence checks. Both signed parallel trial summaries matched the original pins and metrics. The latest macOS and two-machine transfer results below predate this change. For this change use the controlled local results above and the Pages deployment, without a public-relay training drill.

### Open-prefix training

The open-prefix continuation on `main` builds on `7c51078` and the opt-in activation commit `aacf773`. Keep the pilot, installed bundles, data, identity and consent unchanged. The sharded laboratory uses a separate DNA, founder signatures, fresh keys and a distinct registry.

- **Current implementation** is `7f1e270`. Read the [open training acceptance report](OPEN_TRAINING.md#acceptance-report) before the historical handoffs. The [local growth test](evidence/open-prefix-v1/growth.json) started on `8019481` with working-tree updates later committed at `7f1e270`. It increased the number of trainers from four to nine and conductors from ten to fifteen on one Linux laptop. Five new cells inherited the signed V1 and all nine contributed to V2. All nine optimizer intervals overlapped. All 13 reporting actors installed the same weights and curriculum. Nine Stop states were rechecked after shutdown. The [independent numerical audit](evidence/open-prefix-v1/growth-audit.json) verified 13 inclusion paths, 13 signed updates, 15 loss pairs and all 15 tensors per generation. The [benchmark](NETWORK_BENCHMARKS.md#sharded-open-training) gives timings and limits.
- The [hosted Linux growth rerun](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49893850576) passed at `8019481`. Its [separate network](evidence/open-prefix-v1/hosted-growth.json) grew from four to six overlapping trainers. Each new learner installed 99,577 bytes of V1 before contributing. The extracted replay matched the runner's metrics byte for byte. Neither run tested independent physical devices.

- Continuing from `8019481`, [an interrupted expansion](evidence/open-prefix-v1/interrupted-v1.json) installed V1 on four learners and four reviewers. The first new sandbox timed out checking its own keyed profile. The [private numerical check](evidence/open-prefix-v1/interrupted-audit.json) subsequently verified every retained inclusion path, signed leaf, individual and aggregate loss pair and all 15 tensors against a flat reference. The laboratory now staggers late starts, retries cold reads and confirms the exact signed profile after a lost reply. It splits saturated multi-identity profile lookups without truncating one binding. The [external open procedure](PHYSICAL_NETWORK_TESTING.md#open-training-across-authorized-computers) accepts private native Holochain settings with manual consent. It has configuration tests only.
- Final Linux regression with both growth reports passed **290 Python tests** with one platform skip in 101.73 seconds, five dashboard and four client tests, and five historical evidence replays. A separate nine-identity offline smoke test passed after extracting the flat reference. Both onboarding pages matched their sources byte for byte after [deployment](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49893859521). The test conductors and private relay have shut down. The existing peer and dashboard remained active and reported one online pilot node. Use `git rev-parse HEAD` for the final evidence commit.

- The first [signed Linux prefix](evidence/open-prefix-v1/native.json) replays from the independent original pin `sha256:b320feecc0e8ff98f92bd93f89e51a1289efbd9fa3cf3aa243692ca18af3aef0`. Four trainers contributed one lesson each. Two optimizer intervals overlapped on a ten-conductor host. All eight actors installed V1. A dashboard assumption about the old tree prevented V2 in that run. Preserve this result as V1 only.
- The [24](evidence/open-prefix-v1/offline-cpu.json), [32](evidence/open-prefix-v1/offline-cpu-32.json) and [65](evidence/open-prefix-v1/offline-cpu-65.json) signed CPU tests all passed both loss gates and matched a separate reference across all 15 tensors. They used two concurrent processes, simulated committees and no participant transport. The 65-contributor case used 51 groups and 199,680 positions. A separate synthetic test streamed 10,240 signed offers.
- The participant path renews keyed presence, freezes measured local step offers, retries split discovery, prunes transient reductions after consuming quorum and limits cached checkpoint permissions. Four reviewers activated a nested synthetic lesson tree with real computation over simulated delivery. Linux regression passed 259 Python checks with one platform skip before the separate growth harness additions.
- [Consecutive native approvals](evidence/open-prefix-v1/continuous.json) passed on ten Linux conductors with the fixes under development at `aacf773`. All eight actors verified both heads. Three then four trainers overlapped, eight updates covered 24,576 positions, both loss gates improved and four Stops were recorded. Replay with `python scripts/ci/verify_open.py evidence/open-prefix-v1/continuous.json --pin sha256:5e4d3dc081a8eac4ecdb91e41a6dd09060c81d2f555cae2c8008f4ec3de64405`.
- [Hosted Linux and Apple Silicon](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49885926479) both passed the two-generation open rehearsal at `aacf773`. Each reported four overlapping trainers in both generations. These were separate networks. The first [hosted growth attempt](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49890420908) at `dea828c` failed reading keyed Holochain profiles before V1. Only a sanitized stack is available. The next revision isolates failed read batches, bounds individual retries and recognizes credential errors without retrying writes.
- Next, use the [authorized physical procedure](PHYSICAL_NETWORK_TESTING.md#open-training-across-authorized-computers) with separately operated learners and native Holochain infrastructure. Measure per-device reception, approval latency and dropout under comparable workloads. The next code change should split the proposer's full sweep and the reviewers' full layout traversal into independently certified Holochain subtrees while preserving disjoint reservations, signature locks and local Stop. Review the [remaining limits](OPEN_TRAINING.md#graceful-growth-and-failure-boundaries) before changing any trust or deadline rule. The pilot has no authorization to transition.

## Previous single-window handoff

The open-ended training milestone is **partially implemented** on `main`, resumed from [292ea0e](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/292ea0e0b6153721ed884b729c3629567fa9f4e6). The last native recovery rehearsal targets [7623cac](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/7623cac). The last implementation commit is [a72529a](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/a72529a472a3013db5994bb0c3d288eb80b9c95a). Only evidence and documentation follow it. Check the current handoff revision with `git rev-parse HEAD`. Read the [18 answers and A–M ledger](PARALLEL_REPORT.md) first. Both historical verifiers passed before changes. No further baseline audit, clone, key generation, live policy migration or service restart is required.

### Current boundaries

- [Permanent Holochain rule](AGENTS.md#permanent-holochain-communication-boundary) and [architecture](ARCHITECTURE.md#permanent-holochain-communication-boundary) apply to all participant communication. Use only native bootstrap, relay and transport, local conductor and loopback dashboard access and pinned external educational acquisition. Neither source fixtures nor post-run observations may serve as a participant exchange channel.
- [Sharded discovery](SHARDED_DISCOVERY.md), `discovery.py`, `enrollment.py` and `coordination.py` add a separate DNA, keyed reads, bounded entry retrieval, repeated prefix sweeps and replicated admission. Link metadata is still unbounded under adversarial concentration. The three installed hApps remain compatible. The new registration path for fresh lab cells uses keyed checks. The independent joining command still checks the original directory for prior use of its supplied author.
- [Committee transitions](PROTOCOL_TRANSITIONS.md), `authority.py`, `authority_history.py` and `parallel_registry.py` preserve historical verification. Both original validators must delegate at a clean parent under a separate trust pin. Approval in the isolated registry uses a 3-of-4 final panel and two-of-two work and intermediate panels. Shadow reviews remain advisory. No production authorization or nonzero registry migration exists.
- [Training groups](PARALLEL_TRAINING.md), [work scheduling](WORKLOAD_BALANCING.md), [counted reductions](HIERARCHICAL_AGGREGATION.md), `parallel_network.py`, `parallel_window.py` and `parallel_transfer.py` exchange control records and certified tensors through Holochain. The existing learner, consent controls and loopback dashboard run the lessons. The private experiment ends at V3. It still uses a single issuer and at most 16 offers. The prefix scheduler supports 64 candidates per page. Multiple independently issued pages cannot yet activate one successor.
- The [independent participant procedure](PHYSICAL_NETWORK_TESTING.md#additional-schema-5-acceptance) documents the host, standalone learner, trusted installation settings and device checks. Require authorized equipment, private native infrastructure and informed consent. Do not use the running pilot, old keys, live database, private exam or any existing training registry as test fixtures.

### Measured evidence and delivery

- [Three-conductor discovery](evidence/parallel-v1/discovery.json) took 476.623 s. A third observer found an 8 + 1 split after 121.033 s. The first attempt used a duplicated relay path. Pass the base URL only. Real multi-issuer failover remains unverified.
- [Training T](evidence/parallel-v1/trial.json) at `3747c9f` reached 16 simultaneous conductors and 15 measured actors on one Linux laptop. The sequence of 9, 8 and 10 contributions approved 82,944 input positions. Nine optimizer intervals overlapped across four groups. All three weight hashes matched the independent flat comparison. One interrupted worker returned after a certified V2 replacement. The newcomer inherited V2 and contributed to V3. Ten durable stops were recorded. Both loss gates improved with no stage promotion.
- [Control C](evidence/parallel-v1/control-four.json) at `6213f36` reached 11 conductors and 4, 3 and 5 approvals in 1,316.43 s. The [comparison](NETWORK_BENCHMARKS.md#comparing-cohorts) reports an observed 2.29× ratio during rounds and 1.77× including setup. Different CPU priority, contention, setup and propagation preclude a general efficiency claim. The 81 finite-queue cases through one million offers and 10,000 synthetic decisions are separate from genuine training.
- At `7623cac`, 191 local Python tests passed. After adding signed prefix exchange, 195 local Python tests passed with one native Mac skip in 51.94 s, plus seven JavaScript tests and five historical and current evidence checks. Both signed trial summaries matched the recalculated metrics under the original pins. The sharded and legacy Rust suites passed three and two tests respectively. Offline cases now cover a replicated grant with an absent primary, expiry after incomplete observations, idempotent handover recovery, unavailable providers and corrupted sums. The [native results](PARALLEL_REPORT.md#native-checks) include failed and unallocated jobs as well as approved runs.
- [The joint historical workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49859754915) passed on `3747c9f`, including dynamic V9, exact V1–V3 identity agreement, interrupted recovery and a trained step after synthetic V100. Independent replay of the reports passed. The [private recovery workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49870307393) passed on both native platforms at `7623cac`. Each hosted system approved 4, 3 and 5 updates and installed V3 across ten reporting actors, with 11 conductors. Linux took 601.51 s and native Apple Silicon took 947.35 s. These were separate networks. [Measures and limitations](NETWORK_BENCHMARKS.md#native-platform-rehearsals) include the missing combined schema 5 test and the need for authorized independent hardware.
- The [Pages deployment](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49859754831) passed at `3747c9f`. Both Linux and Apple Silicon pages matched the source files byte for byte. All local experimental conductors and private relays closed. The original pilot peer and conductor stayed up. The loopback UI stopped responding and was restored as a transient user process. Its API and visible dashboard showed one connected node. No experiment or training consent was started on the pilot.

### Certified prefix exchange

[PrefixExchange](src/velveteen/prefix_exchange.py) can publish and reconstruct previously certified child sums through native Holochain mailboxes and authorized transfer signals. It cannot issue a ballot or activate a model. [The admission integration](tests/test_shard_schedule_integration.py) verified two replicated-grant schedules under one dual-endorsed parent, with a withheld child, replay and exact recovery. [Exchange tests](tests/test_prefix_exchange.py) verified delays, tampered proofs and alternate providers. These tests use scripted zome responses, real signatures and synthetic arithmetic.

### Exact next step

Run the focused checks below, then create an isolated native exchange test for two disjoint prefix children, with two independently attesting reviewers per child. Extend the private lab only. Use separate Holochain profiles and registries, make one certified provider unavailable, recheck the identical parent sum and reject an unendorsed layout. Follow with distributed layout signing and a separately authorized cross-page activation and replay rule. The current lab issuer must reject an unrecognized page or policy.

```sh
python -m pytest -q tests/test_shard_schedule_integration.py tests/test_prefix_reduction.py tests/test_prefix_exchange.py \
  tests/test_parallel_handover.py tests/test_parallel_recovery.py tests/test_native_parallel_evidence.py
```

## Previous growth handoff

The verified implementation and public evidence are on main at [31c534a](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/31c534a8c1f7e8c947e820c961a4876fb83a501f). Only the handoff and acceptance report follow it. Use `git rev-parse HEAD` for the current documentation revision. Continue this milestone from [the acceptance ledger](GROWTH_REPORT.md) and [the Holochain investigation](SCALABILITY.md#holochain-limits-and-next-experiment). The pre-change audit is in `6d3d515`. Do not repeat it, migrate the pilot, open the retired exam or regenerate a key. The existing network, verified SFT checkpoint, training history and service configuration were not modified.

### Code and trust boundaries

- [Permanent Holochain-only rule](AGENTS.md#permanent-holochain-communication-boundary) and [architecture](ARCHITECTURE.md#educational-schema-4) apply to all participant messages. Native discovery, relay, local conductor and loopback dashboard remain. Approved external reader downloads use restricted HTTPS. The bundled synchronization hApp and two-validator activation gate are unchanged.
- See [operator commands](DYNAMIC_ENROLLMENT.md), `scripts/enroll.py`, `enrollment.py`, `coordination.py`, `synchronization.py` and `generations.py`. Both original schema 3 validators must authorize the anchored schema 4 policy. Keys, signing journals and issuer SQLite decisions stay local. Grant issuance is delegated and rate-limited. Expiry is by parent epoch. Nonrenewal preserves current work. Enrollment confers no vote. Never manually exchange enrollment files.
- `catalog.py`, `language_data.py`, `education.py` and `learning.py` define pinned readers, 24 virtual streams, frozen local step sizing and approved progression. `checkpoint_sync.py` and `peer_transport.py` sample providers while retaining integrity, resume and historical verification. `committees.py` signs and transports experimental Holochain ballots. `reduction.py` implements a local counted tree. Neither replaces canonical flat aggregation or either original voter.

### Verified results and delivery

- Linux baseline was 70 passed. Final local regression was **91 passed, one native Mac skip in 23.05 seconds**. Both Node tests, dashboard syntax, shell examples and both evidence verifiers passed. The two public onboarding pages deployed in [Pages](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49820038098) and matched local SHA-256 values.
- [Keyed enrollment](evidence/growth-v1/keyed.json) verified the existing Holochain profile index and a separate read-only signing capability on four conductors. The original grant files remained distinct and owner-only. Global discovery still precedes provider sampling.
- [Twelve live conductors](evidence/growth-v1/nine-grants.json) on one host included nine unreserved, independently bound applicants, two validators and one issuer. Grant latency from posted application was 20.85 seconds median. A departure-heavy attempt failed at the sixth registration on a native unresponsive-peer error. The repeat kept applicants connected. Read-only retries are bounded, writes are never automatically repeated by this change.
- [Six-conductor training repeat](evidence/growth-v1/training.json) used five educational peers plus an issuer. Two new peers independently joined after V2 and V3. V3 incorporated the late online McGuffey lesson, all five agreed on weights and progress, and Stop persisted. This is a compact disposable decoder, 30,720 inputs in 1,255.45 seconds. Never merge its counts with earlier trials.
- [Holochain shadow review](evidence/growth-v1/committee.json) reached a 3-of-4 certificate with one unavailable voter and two observers after an earlier isolated reviewer timed out. The [SFT study](LANGUAGE_DEVELOPMENT.md#controlled-reader-comparison) has zero network approvals and 0/70 exact answers. The flat and counted results matched. [Synthetic V10,000 and one million modeled participants](NETWORK_BENCHMARKS.md) are separate workloads. No real million-peer claim.
- **Native verification complete.** The [Linux and macOS 26 Apple Silicon workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49829747121) for `31c534a` passed both native jobs and the exact lineage comparison. Linux passed 91 tests with the Mac-only skip. Mac passed all 92 with a virtual Metal device warning. Both ran the 20 onboarding and education checks, verified public evidence, exchanged contributions, exercised interrupted transfer and recovery, then trained V101 after 100 synthetic ancestors. The hosted exchange uses the earlier native protocol fixtures. It does not duplicate the schema 4 multi-conductor admission trial on separate laptops.
- The [Linux and macOS 15 retry](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49823792186) also passed the full comparison at `a9713fb`. Two other attempts [at df3a646](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49820038168) and [at 31c534a](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49825970920) stopped after GitHub could not allocate the macOS 15 runner. The final successful run used the existing macOS 26 dispatch option. No pending workflow needs monitoring.

### Next executable step

In the existing activated environment, run `python scripts/ci/verify_education_evidence.py` and `python scripts/ci/verify_growth.py`. Start the next change with a failing isolated test for paged, prefix-sharded application discovery under dropped and duplicate Holochain links. Compare it with the current global profile read and 128-row mailbox guard. Reuse the existing keyed binding lookup. Add a versioned coordinator capability and compatibility tests before changing any packaged hApp. Do not remove the legacy verifier or weaken quorum. Keep load generation offline or on explicitly controlled infrastructure. Future work includes pre-transfer admission windows, issuer availability and abuse controls, remote audited reduction, secure committee rotation, genuine device-level workload reassignment, broader licensed sources, long-running recovery, native physical tests and repeated language studies.

Disposable trial outputs remain under ignored `work/scale-v2-20261216/`. The successful additional cases are `drill-2`, `coord-live` `committee-2` and `coord-keyed`. Earlier failed `coord-9` and `committee-1` runs remain separate. Test sandboxes used transient passphrases and all were closed. Use fresh ignored roots, unused ports and the [reproduction commands](GROWTH_REPORT.md#verify-or-repeat) for any further drill. The previous handoff below remains the operator map for the untouched educational pilot.

## Previous continuous education handoff

Continuous decentralized education is implemented in [9e8d5da](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/9e8d5da34072543a653667cc5438f548d5dc1795) on `main`, following `adb842e`. See [operator setup](CONTINUOUS_EDUCATION.md), [design](ARCHITECTURE.md#continuous-education-and-trust-policy-schema-3), [measured language results](LANGUAGE_DEVELOPMENT.md#approved-network-trial) and [public evidence](evidence/continuous-education-v1/). The original pilot remains a separate network. No production migration, replacement checkpoint or login service was installed.

### What changed

- `learning_control.py`, `learning.py`, `peer_transport.py`, `server.py` and the dashboard use one registry-bound worker, persistent consent and a single start/stop button. A browser can close while the peer continues. An intentional stop survives restart. Standalone and earlier network policies remain supported.
- `education.py` and `lessons.json` provide seven stages, 84 original supervised pairs, 12 stories, verified Alice material, deterministic participant streams, replay and 70 development probes. Only approved contributions advance signed cursors. Input milestones at 1M, 10M, 50M and 100M do not end training. Model size, tokenizer and the two-validator threshold are unchanged.
- `generations.py`, `synchronization.py`, `rounds.py` and `federation.py` check assignments, independent evaluations and signed curriculum transitions. Training has bounded CPU and storage settings, checkpoint recovery and cooling. The app ID check is read-only. The Linux and macOS guides separate the original pilot, educational enrollment and offline study.

### Acceptance and limitations

- The isolated Linux drill ran for 1,713.65 seconds with three initial Holochain conductors and a fourth late joiner. One real dashboard start persisted through refresh, tab closure and two approvals. The contributor stopped in lesson three at step 5/12, stayed off after refresh and resumed to step 12 from that checkpoint. The validator peer interruption lasted about 225 seconds. The late peer installed V2 without V1 weights, published and joined the resumed contributor in V3. Two approvals per generation, no conflicting publications observed, seven incorporated updates and identical final weights across all four peers. All drill services were closed. The trial spanned local eligibility and recovery refinements. The complete Linux suite was rerun on the resulting implementation.
- With 21,504 approved input positions, Alice improved from 2.801648 to 2.751583 bits/byte and Wizard from 3.279757 to 3.225158. Reading and knowledge losses also fell. V3 still scored 0/70 on development and 0/42 on the private exam. Protected answer loss increased 0.70%. The two separate 25,600-input replay studies improved literary loss, with only the dialogue mix improving protected answer loss. No promotion or conversational proficiency was demonstrated. Keep the exam retired and private.
- Peak sampled peer RSS was 541.58 MiB and maximum per-node directory size was 666.09 MiB. Disk use increased during the drill. A longer endurance trial and tests on separate participant-owned laptops remain necessary. The host was an i7-7500U. V100 educational coverage uses synthetic signed history with a genuine V101 submission. Real educational training reached V3.
- A separate 860.26-second offline run completed 32 lessons and 98,304 inputs on one thread. Sampled RSS was 445–458 MiB. Three retained checkpoint payloads occupied 181.001 MiB after each cleanup from lesson 3 onward. See [measurements and limitations](LANGUAGE_DEVELOPMENT.md#repeated-local-lessons-and-storage). This did not add to the approved network count.
- Linux regression passed 70 tests with the native Apple Silicon check skipped. Automated tests cover stop across nine phases, deterministic resumption, duplicate ownership, consent, ineligibility, protected pruning, V100 enrollment and synchronized onboarding. The JavaScript client test, syntax checks and offline signature verifier passed. [GitHub Pages](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49797473433) deployed both onboarding guides. Public Linux and macOS HTML matched the tested files byte for byte.
- Both [native runners](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49797473604) passed the 19 onboarding and education checks, including independent verification of the signed V1–V3 educational record. Full regression was 70 passed with one platform skip on Linux and 71 passed on macOS ARM64. PyTorch skipped the hosted Mac's virtual Metal device with a warning. CPU tests ran. Live cross-platform tests exercised the original contributor pilot through V9, interrupted transfer recovery, three controlled generations, and synthetic V100 enrollment followed by genuine V101 training and activation. The final cross-platform comparison passed the signature, rejection, model identity and weight checks. These hosted exchange tests are separate from the four-conductor Linux educational drill.
- Resume with `python scripts/ci/verify_education_evidence.py`. Preserve the existing pilot, the ignored language experiment, educational drill registries and private benchmark. Future experiments should improve answer quality using independent development measurements, diversify licensed content and investigate rejected lessons without weakening either approval gate. Use new ignored output directories and an isolated network.

## Previous language-acquisition handoff

The language-acquisition pilot is implemented in the existing `main` checkout. It adds a separately versioned tokenizer and experimental model lineage, reviewed local datasets, assistant-only conversation training, reproducible evaluation, a local progress dashboard and a seven-stage local curriculum. The first experiment improved next-token loss after pretraining, then regressed both literary holdouts after supervised fine-tuning. The experimental checkpoint was not submitted for network approval.

### Checkout and preserved state

- The project was at handoff commit `a401d0b4f9268f206530eefcf5c08d749dc9bfe3`. The implementation is committed as `c9559a784238c6b609e0abf7069f8f4253c3ca35`, with subsequent handoff updates on `main` tracking the existing `origin` repository.
- The prior automatic decentralized-contribution milestone and its recorded Linux and native macOS acceptance results remain intact. The implementation uses the same checkout and does not replace those results.
- No Holochain conductors or existing services were started, stopped or reconfigured. The seed checkpoint, local identities, signed policies, registries, training history, runtime data and network contributions were not modified by the language experiment. Raw public-domain downloads and experimental full checkpoints remain in ignored local work and artifact directories.
- The existing two-validator approval threshold, model publication process and decentralized architecture remain unchanged. The new educational model has not been published, approved or activated.

### Completed language work

- Added a checksummed, HTTPS-only source catalog for two Project Gutenberg English books, deterministic corpus preparation, privacy-oriented contact filtering, exact and near-deduplication, license provenance, a streaming local text path and prepared-dataset hashes. The initial study trained on Alice only. Wizard was kept out of training and used as a separate holdout. Raw books are not committed.
- Added structured user and assistant conversations, schema-versioned chat tokens, assistant-response-only loss masks, fixed evaluation fixtures, held-out next-token loss, bits per byte, exact-answer scoring, multi-turn name retention and content-addressed experiment reports.
- Added deterministic curriculum stages, complementary local data shards, per-participant ledgers, stage and retention gates, token and document accounting, and a compressed checkpoint-adjacent document-sampling sidecar. Actual progress is local. The roster and stage ledger are not synchronized through Holochain.
- Added streaming local dashboard generation and cancellation, browser-memory conversation history and feedback controls, and an optional report-backed learning progress view. Reports are read from a configured local directory. Isolated checkpoints do not become active network models through the dashboard.
- Added CPU model and tokenizer benchmarks, study reproduction and checkpoint evaluation scripts. Linux and macOS onboarding now contain identical language-lab instructions.

### Experiment results

The from-scratch experimental model has 5,263,360 parameters, six decoder blocks, a 256-wide embedding, a 128-token context and a 2,048-token chat vocabulary. It used float32 on a Linux Intel Core i7-7500U with two physical cores and two CPU threads. The project's i7-7600U was not directly benchmarked. The hosted Apple Silicon workflow passed the platform test suite, but the language experiment and performance benchmark have not been run on an Apple Silicon runner or participant device.

| Phase | Training | Independent Wizard holdout | Answer and retention checks |
| --- | --- | --- | --- |
| Random initialization | — | 3.746 bits per byte | 0/4 answers, 0/2 name turns |
| After 100 language-pretraining steps | 25,600 tokens at 869.5 tokens/s | 3.261 bits per byte | 0/4 answers, 0/2 name turns |
| After 30 supervised steps | 1,485 assistant targets at 123.4 targets/s | 3.280 bits per byte | 0/4 answers, 0/2 name turns |

Pretraining improved the independent holdout over random initialization. Supervised training then increased Wizard loss by 0.56 percent in bits per byte and increased Alice validation loss by 1.73 percent. It remains ineligible for promotion. The deterministic samplers reached 436 of 598 unique pretraining documents and 21 of 24 training conversations. Neither short phase reached complete document coverage. The report explicitly records the earlier run's elapsed duration as unrecorded because that first run did not save timings.

The measurements are early baselines from one English novel, one public literary holdout and 30 authored dialogue examples. Generated responses remain incoherent. The public prompts and holdout are reproducible but not a protected hidden benchmark. No broad comprehension, factual, multilingual, long-context or programming capability is established.

### Verification

- The full Python suite passed 51 tests with one platform-specific skip. The temporary loopback HTTP tests were run with the local-socket permission that the sandbox blocks.
- The Holochain client Node suite passed both tests. Dashboard JavaScript syntax, Python compile checks, CLI curriculum listing, `git diff --check`, HTML internal links, and shell syntax in both onboarding guides passed.
- The language-lab sections in `docs/index.html` and `docs/macos.html` are byte-identical. The staged content was checked for credentials and machine-specific absolute paths.
- The [native platform and peer-exchange workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49687144784) passed on Linux x86_64 and native Apple Silicon ARM64, including the learning-lineage comparison. Both platform jobs passed the 51-test Python suite with one platform-specific skip, the Holochain client tests and the network integration drills.
- The [onboarding Pages workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49687144891) also passed. These hosted checks validate the code and network integration. They do not measure language quality or Apple Silicon training speed.

### Recommended next milestone

Prepare larger, clearly licensed educational corpora and an unseen protected evaluation suite with English retention, grammar, reading, instruction following, factual and European Portuguese coverage. Then design the Holochain binding for roster membership, stage assignments and compatible tokenizer/model lineage without changing validator identities or approval policy. Validate it on at least three disposable conductors, including recovery, partial progress, holdout retention and exact weight agreement after two-validator approval. Replay mixing and opt-in continuous education should follow only after that integration succeeds.

## Automatic integration of decentralized contributions

### Final acceptance on the revised policy

All three GitHub Actions workflows for implementation commit `94fbccb` passed both native jobs and the comparison job. The downloadable workflow artifacts were checked again locally. The repository retains the original signed generation, V101 and recovery reports from each runner.

| Hosted pair | Workflow | Reports | V9 model ID prefix | V9 canonical weights prefix |
| --- | --- | --- | --- | --- |
| Linux x86_64 and macOS 15.8.3 ARM64 | [Passed](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49654781638) | [Pair](evidence/49654781638) | `121a6c081448` | `b33948635309` |
| Linux x86_64 and macOS 26.7.3 ARM64 | [Passed](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49654854188) | [Pair](evidence/49654854188) | `2edc7030da02` | `bf1fcaf74385` |
| Two Linux x86_64 hosts | [Passed](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49654855359) | [Pair](evidence/49654855359) | `386c7f9fe25e` | `f55a566fdb23` |

The six validator audits matched the IDs in all nine approved generations of their respective trials. Each pair incorporated 2, 2, 2, 3, 4, 3, 3, 4 and 4 updates, excluded all six fault submissions, and converged within that network. In the [Linux report for the macOS 15 pairing](evidence/49654781638/ubuntu-24.04-first/dynamic-rounds.json), the V3 parent starts with `3b85fd058549`. The contributing identity `c05802d26635` submitted `b20f6c4b0c06`. The V4 contribution set was `eadb1a6593da`, `3d7cba995fa2` and `b20f6c4b0c06`. Both validators measured a change from 4.6730203 to 4.6197312 or 4.6197313 for the third participant alone, and to 4.5604594 or 4.5604592 for the aggregate. Excluding that participant changed the weight hash from `74a13f0c3613` to `66dbbd515b44`. Both validators and the contributor activated V4 model `a916aca22964`. Full identifiers, signatures and losses are in the reports.

The independent depth checks used 100 synthetic signed ancestors and a genuinely trained V101 on each runner. The native environments passed all platform-specific dependency pins and active transitive requirements. The network tests used GitHub-hosted machines, controlled public lessons and disposable identities. They do not measure unrestricted public-network safety, general language ability or long-term operation on participant-owned devices. The live personal pilot and its existing signed policy were left unchanged.

Earlier entries below record development and interim results in reverse chronological order.

### Hosted checks on the original schema 2 policy

The [Linux and macOS 15.8.3 run](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49648460145) and [Linux and macOS 26.7.3 run](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49648480893) both passed all three jobs on `d0189ee`. Each cross-host pair trained the pilot through V9 with contribution counts 2, 2, 2, 3, 4, 3, 3, 4, 4. Each pair had identical V9 weights within its own experiment. Independent local verification of all four downloaded reports confirmed the signatures, exclusion reasons and both V4 counterfactuals. The separate recovery tests transferred 5,174,141–5,174,145 bytes in 19.797–20.122 seconds. Each runner also passed its own three-conductor synthetic V100 to trained V101 test.

The downloaded pip reports match all 20 applicable lock pins and all 19 active dependency requirements per environment. They record CPython 3.12.10 and torch 2.15.0 on macOS ARM64, and CPython 3.12.16 and torch 2.15.0+cpu on Linux x86_64. The revised reconciliation policy was retested separately on `94fbccb`.

### Nine trained generations on independent Linux conductors

Both [first](evidence/compact-v9-first.json) and [second](evidence/compact-v9-second.json) acceptance harnesses exited successfully. These were independent Holochain conductors on one Linux x86_64 host, using a compact randomly initialized Velveteen decoder and the original signed schema 2 policy. The trial began before the new partial-overlap option. The two validators trained through V3. The first non-voter joined empty at V3, served inference and contributed to V4–V9. The next joined at V4, contributed to V5, missed V6 and V7 and contributed again to V8 and V9 with its original identity.

At V9 each validator accepted four genuine updates. Both rejected a harmful update (holdout loss 5.1036127 to 5.1586527), two distinct submissions from one author and an expired update. They excluded wrong-parent and corrupt bytes at the transfer boundary. Both votes passed verification. After a temporary provider failure, the last peer automatically recovered. Reloading all four checkpoints from disk returned the same model ID `sha256:035c3a9832c6d8ebf0ba2eb12efd08d5492b96dfab78101f4733fe6fbc5bdd58` and weight hash `sha256:1d179993d1819307f12f553f387e20006b92014622bfb2712843fa44e04c1f35`. The two harnesses shut down the disposable conductors. The separate V101 test still uses 100 synthetic ancestors.

Both installation guides now distinguish standard publication, opt-in automatic incorporation and the earlier two-node pilot. Strict HTML5 parsing, internal and README navigation, 14 Bash and 14 Zsh command syntax checks passed. [GitHub Pages](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49656372211) deployed both guides. The live pages returned HTTP 200 and matched the tested files byte for byte.

### Independent reproduction of contribution effects

The eight-generation compact Linux trial recorded update counts of 2, 2, 2, 3, 4, 3, 3 and 4. Both validators recorded a loss change from 5.387222 to 5.317881 for the third participant alone at V4 and to 5.317822 for the aggregate. With fresh disposable keys and the public training fixtures, the CPU replay reproduced every approved canonical weight hash and all four signed V8 update file digests. The measured V4 counterfactual matched the live validators’ result. Removing the returning contributor alone changed the V8 hash from `edafa21f…` to `d32aa97e…`. The [public record](evidence/compact-replay-linux.json) includes the four signed V8 manifests. Run `python scripts/ci/replay_compact_trial.py` to reconstruct both comparisons. This is a reproduction on the same Linux machine, separate from the live network tests.

### Transfer timing and reconciliation

The [two-host Ubuntu trial](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49648476378) agreed on V4 and independently confirmed the counterfactual weight change on both runners. The V5 four-contributor assertion failed. That run did not retain the individual decisions, so the exact omission remains unknown. The independent compact Linux trial has now activated matching V8 on all four conductors. The fourth participant rejoined with the same identity after missing V6 and V7 and contributed to V8.

The new policy reconciles partial disagreements even when two updates already overlap. The signed cutoff remains fixed, delayed files must pass both evaluations and the two-approval threshold is unchanged. Earlier signed policies retain their original selection behavior. The peer can serve a newly registered file between polls and answer a new request after a prior acknowledgment. The hosted harness waits for inbox commits before interrupting validators at staged enrollments, preserves the four-way inclusion assertion and retains sanitized signed progress on failure. On Linux, 29 Python tests passed with one native Apple Silicon skip. The Node.js test and source checks passed. Live validation of the changes is pending.

### Resumed acceptance work

The previous native runner pairings were cancelled when work paused. On resumption, separate CPU-only rehearsals with the pilot checkpoint and a compact Velveteen decoder passed each individual gate and the combined gate through V9. A correctly re-signed inverted update at V8 failed the holdout gate in both rehearsals. These runs did not exercise the network.

The synchronized peer now reuses a bounded Holochain connection for reads and checkpoint messages, renews it after a token change and probes up to 16 peers in one client process. Invalid assembled transfers release their staging slots. Dynamic rounds retry missing transfers from the author or another validator after 30 seconds. The acceptance test starts invalid senders before publication, checks a signed wrong-parent update in addition to the other four cases and compares both validators’ rejection reasons and observed contributor weights. The local Linux suite passed 25 tests, with one native Apple Silicon skip. The Node.js serialization test passed. The new independent-conductor trials are pending.

The resumed local pair activated identical V1 and V2. The expanded Linux suite passed 27 tests with one Apple Silicon-only skip, including a real optimizer-step interruption, a simulated lost publication response, repeat publication of the identical signed bundle, dashboard pause and resume over HTTP and rejection history. The new evidence verifier successfully checked both published Linux reports. GitHub reported Apple Silicon capacity constraints for the earlier trial. An additional manual workflow selection pairs two independent hosted Linux runners using the same acceptance gates. This provides a separate cross-machine test while the native macOS runs queue.

### Staged enrollment through V4

Two independent validators on this Linux host trained and approved V1–V3 using a compact Velveteen decoder. A third, empty conductor installed a 99,321-byte V3 checkpoint, ran inference, trained and published `sha256:b35cf02950b5e0ed2e454702e511f8b4b05ab8f109da3e0b44ba8b82f0a04195`. Each validator measured 5.387222 → 5.317881 for this individual and 5.387222 → 5.317822 for the three-update candidate. Both signed and all three automatically activated V4. I rechecked the first four certificates at each participant and recomputed canonical hashes from all three installed V4 checkpoints. Both validators’ separate rebuilds excluding only the third contribution had the same different hash. [V4 enrollment evidence and signatures](evidence/late-join-v4-linux.json). The third participant subsequently published on V4. The test harness uses staged validator budgets for enrollment and leaves the contributor in continuous mode.

The superseded `e9a653c` macOS jobs were never assigned runners, according to GitHub's capacity annotations. On `d0189ee`, the [macOS 15](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49648460145), [macOS 26](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49648480893) and [two-host Linux](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49648476378) trials passed native setup and unit tests and entered live trials. Their final results are pending.

### Earlier implementation and measurements

Development continues on an opt-in schema 2 trust policy. Registered participants train from a verified parent. Each validator evaluates individual deltas, signs a fixed round inventory and reconstructs the equal-weight intersection before approving the candidate. A native acceptance harness compares generation 4 with an aggregation excluding the third contributor, then checks two simultaneous contributors and offline catch-up. The existing 20 Linux tests passed with one Apple Silicon-only skip during development. Independent-conductor results for this milestone are pending.

The local Linux independent-conductor test approved V1 and V2 with matching model IDs on both validators. A separate three-conductor test has published 100 explicitly synthetic signed certificates and is exercising direct bootstrap and real V101 training. Real local PyTorch negative tests rejected a correctly signed loss-increasing delta, byte corruption, a non-finite tensor, the wrong parent, impersonation, excess norm, overlapping holdout data and an unmet improvement threshold. Round tests covered duplicate submissions, late files and identity-bound inventory recovery. Signed histories use paged reads. Tensor budget, payload retention and validator cache fallback are implemented. The paired hosted workflows and later-generation acceptance checks are still running.

Both Linux validators subsequently activated V3. A fresh third conductor synchronized and autonomously published a V3 update. Approval and weight influence are separate checks. The expanded native Linux suite passed 22 tests with one macOS-specific skip. A separate local CPU aggregation experiment using independently worded evaluation paragraphs passed the individual and combined gates through V8. It did not use Holochain. A network fault phase now introduces disposable test identities to submit corrupt bytes, expired updates, duplicate submissions and a signed loss-increasing delta, with a healthy V9 required. The deployed Linux and macOS guides link to schema 2 enrollment ([Pages deployment](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49632741919)).

### Measured third-party influence on Linux

Four independent conductors ran on the same Linux machine in a disposable network. Both validators activated V4 with the same four signed contributions. For contributor `sha256:d50c6e66aedd63940c114dc88c6f6c88fd63e361985f422242092de314bf0b82`, both validators measured held-out loss moving from 3.735727 to 3.618129. The four-update model scored 3.499230. Rebuilding the same parent with only that contributor removed changed the canonical weights from `sha256:b0951d78f24c14ab5c88c690504be97f03ae05a414f93895f988c51f72d4f941` to `sha256:e7519b62669b143165bfafe9946291c451eb8b4b2c81956b4410e5d0ae2b0ed7`. The [public signed evidence](evidence/dynamic-v4-linux.json) includes the parent, approved model ID, all four contribution IDs, both validators’ full measurements and signatures, and the counterfactual. This preliminary local test enrolled both new contributors at V3. The hosted scenario enrolls them separately at V3 and V4. The separate V100 receiver verified 100 synthetic certificates, installed exactly one checkpoint and autonomously published a genuinely trained update. V101 finality and the hosted results are being checked.

The first full-size Linux V100 drill verified 100 certificates, installed one 15,505,456-byte checkpoint, served inference and published real update `sha256:2c89d2bc25fe1a69ebbde9362537409951ea0d333c2a10a5056bfd877bbc5f77`. Its two initial validator inventories had only one eligible update in common. No V101 was approved in that run. Schema 2 now has a separately signed reconciliation phase for split inventories. It restricts eligibility to previously announced inventory IDs and retains all individual and final validation gates. A new complete depth drill uses a compact Velveteen decoder to isolate long-chain verification from large-file throughput.

### Completed V100 to V101 drill

Three separate Holochain conductors on Linux used 100 synthetic, doubly signed ancestors and a compact, randomly initialized Velveteen decoder. The new non-voter installed only V100, served inference, trained normally, and published `sha256:4a5e4d7f5b7efc3b7a0cd735c4544f689855052594a996930dcb3a02e3c7c7b1`. Both validators evaluated that update and signed the same V101. All three automatically activated model `sha256:847a361152cfc7578773a1119857ef593c700ef748b83898e703c3ffa25e72e7` with canonical weights `sha256:95880bda24267fcc985db7ac1955955c9a49030e8849ddc5b103cdad984a8e44`. [V101 report and signatures](evidence/dynamic-v101-linux.json). Generations 1–100 in this fixture used synthetic measurements. Only V101 was genuinely trained. The earlier full-size rehearsal reached six independently approved local generations. This was separate from the compact depth drill. The local regression suite on `3bdf68b` passed 23 tests and skipped the native Apple Silicon check. Cross-platform end-to-end status is tracked separately in the [macOS 15 pairing](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49639713357) and the [macOS 26 pairing](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49639737187).

## Resilient checkpoint synchronization

[Native macOS 26 ARM64 and Linux x86_64 on 5d7f546](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49618695994) passed, including the exact lineage comparison. Both validators served inference after each activation. Each observer caught up after missing two generations, resumed an interrupted transfer, recovered from empty model storage with its original identities, and published a signed contribution for the restored parent. Full recovery transferred 5,174,145 bytes on each platform in 70.794 seconds on Linux and 70.515 seconds on macOS. Both reused 263,899 bytes on resume and fetched 4,910,246 more. Linux passed 20 Python tests with one platform skip. macOS passed all 21 with a PyTorch warning that the hosted virtual GPU lacks Metal 2.0. Training and inference used the CPU.

| Generation | Approved network model ID on both validators |
| --- | --- |
| 1 | `sha256:6935fa9eaf5de22d97b4d9fae5ca467fbd06c2adabe61a2ccbe0a9de4951eb16` |
| 2 | `sha256:cf94bf893888052015f6115342ce91142a446cde342855a5087d094935298c8a` |
| 3 | `sha256:9166bd5c574bdde1e052445de046f6cdbab9acf0b6f57c0273cfa58fcab24677` |

Both recovered observers matched the generation 3 canonical weights hash `sha256:fde91c832dd94b7ac91e8095db9744025f6f81779b9d999749efdccd2132f6ec`. The two contributions discovered after recovery were `sha256:0011d4111560dc74f6ec2a915d39e94d56fa3c10def4a302079a82ca63b89e86` and `sha256:038c2b75aa0f4dac66f73cf048a966f2bb80a682c2e0d115d140e4cf92cd6362`.

[Native macOS 15 ARM64 and Linux x86_64 on the same commit](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49618674221) also passed the full exchange, observer publication and exact lineage comparison. Each independent pairing used its own isolated network. In the macOS 15 pairing the approved model IDs, in order, were `sha256:226d3621c587b01422e2297362428957d0e3b8173d1edaf9e076e747184b0d10`, `sha256:5a7b490d4ccfde8ea3f7a6911404200b919b8104a6bc2c25ad3f62464b381934` and `sha256:2f42536197fdc6f08371b74c74375db85432e2de886ec79b607e93810557ce66`. Both peers reproduced the canonical weights `sha256:f5a6031c4bfe5e3a25beb808be41eccd71cf502c3abf6463e252fc8646a0a5ad`. Full recovery transferred 5,174,144 bytes in 20.947 seconds on Linux and 5,174,141 bytes in 66.642 seconds on macOS. Interrupted transfer on both reused 263,895 bytes and fetched 4,910,246 more. The Linux suite passed 20 tests with one platform skip and macOS passed all 21.

[Earlier macOS 15 ARM64 and Linux readiness run on 91c87d2](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49615333003) also passed the full exchange and lineage comparison. Empty-state recovery took 24.364 seconds for 5,174,145 bytes on Linux and 54.984 seconds for 5,174,142 bytes on macOS.

[Native acceptance run on commit df70066](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49401448670) passed with independent Linux x86_64 and native macOS ARM64 conductors. The validators activated the three generations below and both served inference after each activation. Each non-voting observer joined at generation 1, went offline for two generations, resumed an interrupted checkpoint transfer, and recovered again after removal of its disposable registry and model cache. After recovery, each trained a signed contribution on generation 3 and a validator discovered it on Holochain. Both observers reproduced the canonical weights hash `sha256:37f70b3fd39cce8bb6a3250a21f4ef92cb818cd3ceb09b89aef86a76948fcce4`.

| Generation | Approved network model ID |
| --- | --- |
| 1 | `sha256:252a8889da386f5fa47f151ca0058043994d8f55998af3850a46868abd83046e` |
| 2 | `sha256:d2cde4e6c66e7763ee6ce453c9a29e1d8353c9db7ea9c8fe081c438b86f5511e` |
| 3 | `sha256:5d90ff64e9aafe50000026935a73e38e1fa3bb2ebc6bfdc4b983dab644f4a7da` |

| Observer | Full recovery | Transfer duration | Bytes reused on restart | New bytes after restart |
| --- | ---: | ---: | ---: | ---: |
| Linux | 5,174,142 bytes | 27.618 s | 263,896 | 4,910,246 |
| macOS | 5,174,142 bytes | 26.537 s | 263,896 | 4,910,246 |

On the participant's Linux host a separate three-conductor exercise used signed fixture generations and isolated sandboxes. Its observer recovered all 1,746,130 bytes in 19.129 seconds and served an inference request. The interrupted run reused 263,270 bytes. These measurements cover the transport and recovery paths on one physical host.

The upload worker limit now accepts 1–4 concurrent replies with one shared bandwidth budget. The Linux suite passed 19 tests with one Apple Silicon-only skip, including two simultaneous chunk requests under the same rate limit.

With two upload workers enabled in the staged Linux installation, a non-voting replica joined a three-conductor fixture network after generation 3. After stopping the original provider's peer service, a validator with empty model storage downloaded all 1,746,130 bytes from the replica in 26.859 seconds. It matched model ID `sha256:ba54e8e99f2737a21dce0c044cfa840b36ba8a3a99fbec6cb36bad55d63dc542` and served an inference request. The test stopped all three disposable conductors afterward.

A second same-host drill stopped the original provider and the replica's conductor. The recovering validator reported `provider_unavailable` and kept its registry empty. The replica restarted from its existing sandbox and renewed its token. Its Ed25519 signing ID and Holochain agent key matched the originals. The waiting validator then fetched 1,746,130 bytes from the replica in 34.014 seconds, activated generation 3 (`sha256:cf214dfed14d99935e7f33e5c695ea253c7ba7b78cd3559295c0258d183ed0ab`) and served inference. All sandboxes and fixture data belonged to the disposable test network. This exercised a conductor restart on Linux. A physical machine reboot is still pending.

The physical setup guide now includes the hApp digest, separate validator and consumer commands, a two-host status check and the full token renewal command. All 14 synchronization command blocks passed Bash and Zsh syntax checks on Linux and all 12 Velveteen invocations parsed with the project CLI. The hApp digest was verified locally. An Actions scheduling delay exposed a timing dependency between the two native jobs. The workflow now waits for both setups before starting its bounded peer exchange. Local fixtures exercised queued, ready and failed runner states.

[Run on a4b6fa4](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49612528547) received no Apple Silicon runner. GitHub cancelled that job before its first step due to hosted capacity, and Linux timed out waiting for a peer. Manual workflow dispatch now offers the standard macOS 26 ARM64 image as an alternative to macOS 15. Both choices retain the ARM64 runtime assertion and all integration checks.

[The first macOS 26 exchange](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49617635505) reached both native runners. Linux encountered an Iroh connection timeout during the profile lookup after its conductor restart. The client now retries this read up to twice with backoff and still requires the signed profile to match its enrolled identity. Authentication and malformed-result errors propagate immediately. The Linux suite passed 20 tests with one Apple Silicon-only skip, including transient retry, exhaustion and invalid-token checks. The JavaScript serialization suite passed.

A parallel Linux checkout was staged with the locked Python 3.12 dependencies and the pinned Node bridge. The dependency check and both Node tests passed. Activation on the participant-owned pair needs their pinned validator policy, network settings and access to the Mac. The hosted runs used disposable enrollments. Production provider availability, key rotation and operation through extended network partitions remain open.


- The opt-in synchronization hApp uses existing Holochain generation votes for approval discovery and adds bounded, addressed signals for checkpoint inventory and chunk requests. Nodes pin the seed's canonical identity, two validator identities and evaluation dataset IDs. They traverse certificates in parent order and halt on conflicting unanimous approvals.
- Providers advertise verified artifacts to querying peers. Consumers resume hash-checked chunks on disk and verify all artifact hashes and approved canonical weights before atomically installing the checkpoint and registry. The original seed weights and contributions are unnecessary for a recovering consumer. Sync storage and transfer rates are configurable.
- Initial validation on Linux passed 18 Python tests with one Apple Silicon-only skip, two Node tests and the release WASM build. The native workflow includes third-conductor onboarding, interrupted transfer, catch-up, and recovery scenarios. The hosted and local results above supersede the initial checks. The two-machine physical rollout remains pending.

## Dashboard training sessions

- **Train Velveteen now** starts repeatable local rounds and becomes **Stop training now**. Each round publishes its signed update as soon as it finishes, with a minimum 60-second gap after publication before the next round starts. Existing peer polling handles transfer. A stop cancels unfinished training, allows any publication already underway to finish, and prevents further rounds.
- A local check with mocked publication confirmed that round one was published while the session remained active and stopping round two produced no further publication. Python and JavaScript syntax checks passed. Live peer exchange was outside this check.

## Autonomous learning pilot

[Run 37](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49261808342) repeated all three autonomous rounds with the Linux learner intentionally stopped for 35 seconds after V2. It resumed from its saved registry and both conductors reached V4 with identical canonical weights. Both running inference APIs returned their new local checkpoint ID after every activation. Linux passed 17 Python tests with one Apple Silicon-only skip, and macOS passed all 18. The restart test keeps the conductor online during the learner outage. Earlier in the run each conductor separately restarted and renewed its authentication.

| Model | Network model ID | Parent ID | Linux held-out loss | macOS held-out loss |
| --- | --- | --- | ---: | ---: |
| V2 | `sha256:99f5e7a1990257d00d9c3b2efe552a763f7a64e63263975cbeeb8b0c33215e16` | `sha256:cf36dea057d504fea493c99eb3b059342b12cc8b95412c53ee1f99f0615da18a` | 4.420115 | 4.420115 |
| V3 | `sha256:1a46bb2cc03b29090bc7c47853faaffda680281e55945ad8056300b077a352f9` | `sha256:99f5e7a1990257d00d9c3b2efe552a763f7a64e63263975cbeeb8b0c33215e16` | 4.094055 | 4.094055 |
| V4 | `sha256:e119e83a42c03388213e007388d3307f198ea89720fd81fb6f5f632899328401` | `sha256:1a46bb2cc03b29090bc7c47853faaffda680281e55945ad8056300b077a352f9` | 3.797006 | 3.797006 |

The restart check demonstrates a short learner outage with persistent local state. Recovery when the registry or original signed contributions are missing remains unverified. Full checkpoint retrieval still needs a separate transfer path.


- Added a separate learning hApp and a two-member peer loop that trains from the active model, exchanges signed updates, reconstructs the candidate, evaluates it locally, exchanges signed approvals through Holochain, and activates the matching approved model. The registry persists activation and the dashboard exposes pause and resume controls.
- The independent-conductor CI check now attempts three autonomous generations after checking the original contribution flow. Exact checkpoint fallback, physical-machine acceptance and comprehensive recovery coverage remain outstanding.

[Native run 30](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49155227634) completed three autonomous rounds between independent hosted Linux x86_64 and macOS ARM64 conductors. Both runners activated identical canonical weights and served a generation request from each newly activated checkpoint. Two isolated Linux conductors on one host also completed three rounds with matching lineage. Losses below are from synthetic held-out text. IDs carry a `sha256:` prefix.

| Model | Network model ID | Parent network model ID | Linux loss | macOS loss |
| --- | --- | --- | ---: | ---: |
| V1 | `cf36dea057d504fea493c99eb3b059342b12cc8b95412c53ee1f99f0615da18a` | Seed | 5.068963 | 5.068963 |
| 2 | `252a8889da386f5fa47f151ca0058043994d8f55998af3850a46868abd83046e` | `cf36dea057d504fea493c99eb3b059342b12cc8b95412c53ee1f99f0615da18a` | 4.420115 | 4.420115 |
| 3 | `d2cde4e6c66e7763ee6ce453c9a29e1d8353c9db7ea9c8fe081c438b86f5511e` | `252a8889da386f5fa47f151ca0058043994d8f55998af3850a46868abd83046e` | 4.094055 | 4.094055 |
| 4 | `5d90ff64e9aafe50000026935a73e38e1fa3bb2ebc6bfdc4b983dab644f4a7da` | `d2cde4e6c66e7763ee6ce453c9a29e1d8353c9db7ea9c8fe081c438b86f5511e` | 3.797006 | 3.797006 |

Physical-machine verification, full checkpoint retrieval when signed updates are missing, and recovery after an offline node misses an accepted generation remain outstanding. A local corruption test now verifies that an unreadable active checkpoint rolls back to an earlier verified model and records the reason. The pilot retries against the current verified parent and pauses on conflicting votes or rejected candidates.


## Cumulative learning groundwork

- Added a versioned network model identity, an atomic local active-model registry, unanimous Ed25519 approval verification, independent candidate reconstruction and evaluation, a local vote lock, and verified rollback. Existing checkpoint and contribution formats remain readable.
- An opt-in dashboard tracks an activated registry checkpoint for inference and selects it for subsequent training jobs. A peer service can read the same registry and switch its sync base on the next poll. Activation currently uses local approval files. Holochain generation discovery, exact checkpoint exchange, and continuous training are outstanding.
- The controlled registry test verifies distinct artifact IDs for identical weights, two approvals before activation, live inference checkpoint switching and rollback. It does not represent a cross-machine cumulative learning round.

Controlled Linux run with two signing identities and separate local registries, synthetic training and held-out examples, five optimizer steps per contributor per round. Each accepted model was used for local inference before the next round.

| Generation | Network model ID | Local checkpoint ID | Held-out loss |
| --- | --- | --- | ---: |
| 0 | `cf36dea057d504fea493c99eb3b059342b12cc8b95412c53ee1f99f0615da18a` | `4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1` | 5.080618 |
| 1 | `c981f9e664c665a6ad3ed8a362fc596e31589e9608c654f50cca2f1683814431` | `4dd32f81ebf204bdf52061afb694fe61170a468a705453a8c9a15d96c4431eb2` | 4.377381 |
| 2 | `da7dd9b0324de0dc63ade92f07f875654809eb60767cbc10dc942f0efa4aa1b8` | `289685ef68c301f752fdc22a795f15ef2111c650626f9d48e279a912935633ff` | 4.021459 |
| 3 | `0510e842818e8c63d1e5bc4b23a757c1e6e46a86a943aa9579967380bb962f7a` | `8f0914fbce25f960f8d6733191c8399c1eaaf175359ebfd8ecaf947a6d89cc6c` | 3.651686 |

IDs use the `sha256:` prefix. Each row after generation 0 inherits the preceding row. The three rounds use local artifact files, so they do not establish three generations across independent conductors. Local automated checks passed with 15 Python tests, one Apple Silicon-only skip, and two Node tests.

[Native CI run 25](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49127550150) passed on hosted Linux x86_64 and native macOS ARM64. Each runner passed the separate controlled three-round check. The two runners also passed the existing live Holochain signed contribution exchange on the shared seed. Generation approvals and weight sync across conductors remain unverified.

## Automatic candidate checkpoints

- The dashboard can aggregate a new local update with a compatible signed update from an explicitly trusted peer. It waits up to two minutes for a peer bundle, uses the existing validation gate, and reports the result separately from publication. Successful candidates are saved as separate runs.
- Exercised the aggregation path against signed updates from the two pilot machines. The bundled fixture validation loss was 5.013420 for the base and 4.794901 for the candidate. This is pilot fixture evidence, not a model quality benchmark.

## Onboarding command and navigation audit

- Moved the dashboard URL out of the copyable command blocks, documented all three connection button states, and clarified repository folders, terminal order, prerequisites, and reuse of the saved identity and renewed token. Both guides now show the tested Python 3.12 interpreter explicitly. The Linux guide explains when to reopen the terminal and links to Holochain's NixOS instructions.
- All 15 Linux command blocks passed Bash syntax checks, and all 15 macOS blocks passed Zsh 5.9 syntax checks on the Linux development host. HTML Tidy reported no warnings or errors, and all 11 internal link targets resolved. These are static checks.
- On the Linux development host, 14 Python tests passed with one Apple Silicon-only skip, and the Node test suite passed. Verified the Linux CPU and macOS PyTorch markers in both requirements files and project metadata. [Native workflow run 19](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49122668139) passed on hosted Linux x86_64 (14 Python tests passed, one skipped) and native macOS ARM64 (15 passed). Both runners restored their registered identity and app interface, renewed authentication, trained, and verified signed contributions in both directions. [Pages run 28](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49122668057) deployed successfully, and both live guides served the updated text. The shell checks parsed the guide commands locally. CI executed the project's integration workflow, which installs pinned Holochain binaries directly.

## Installation, restart, and dataset validation

- Updated both onboarding guides, README, and TRAINING.md with the three terminal setup, reboot procedure, explicit app token renewal, and bundled or custom dataset preparation. The macOS guide selects the tested Python 3.12 interpreter explicitly.
- Holochain 0.7.2 restores its persisted app interface. The old restart command attempted to attach it again and failed with an address conflict on the existing local sandbox. Restarting without the extra attachment restored both local ports and the dashboard connected to the existing enabled app and saved identity using a fresh token.
- Added atomic mode-600 token replacement with `peer issue-token --replace`, optional app interface recovery with `--app-port`, and an actionable error for an existing token. CLI renewal preserves the signing credentials and the conductor identity. Dataset validation now reports both token counts before training.
- Local Linux verification passed 14 Python tests with the Apple Silicon test skipped, and passed the Node serialization test. The bundled CC0 fixture produced 1,140 training tokens and 416 validation tokens with the pilot tokenizer. One training step produced a signed update whose signature and delta hash were verified.
- Extended the hosted Linux and native macOS exchange test to restart the saved conductor, check identity and registration persistence, renew authentication, and then train and exchange the signed updates. The initial hosted attempts stopped on a shutdown race. CI now resolves macOS sandbox path aliases and waits for both loopback listeners to close. [Run 15 passed on both platforms](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49101900341), with 14 Python tests passing on Linux (one Apple Silicon skip) and 15 on Apple Silicon. Both conductors restored port 8889 and their original registration, rejected the pre-restart token, authenticated with the atomically renewed token, trained on the bundled fixture, and exchanged and acknowledged verified signed updates. The local Holochain 0.7.2 app also accepted a renewed mode-600 token. The hosted check performs a full conductor process restart within each runner. Participant-owned machine reboots and production relay fallback remain separate checks.

## Latest milestone — Native macOS and cross-platform verification harness

- Added Linux/macOS dependency markers so Linux resolves `torch==2.15.0+cpu` and macOS resolves `torch==2.15.0`; all currently pinned transitive packages remain in the lock file.
- Added an Apple Silicon CPU forward/backward compatibility test and a GitHub Actions workflow that creates fresh Python 3.12 environments on Linux x86_64 and native macOS ARM64.
- Added an end-to-end runner that installs the existing Holochain 0.7.2 hApp and preserved bootstrap/relay settings, registers an identity, loads the shared checkpoint, trains and publishes a signed contribution, and waits for a signed contribution arriving from the other platform over Holochain calls.
- Clarified the three-terminal setup and safe existing-conductor restart command in both platform guides and README while leaving the Linux installation commands and Holochain sandbox configuration intact.
- The first GitHub run passed clean dependency installation and unit tests on Linux x86_64 and native macOS ARM64, including the Apple Silicon CPU compatibility test. Its Linux integration step reached conductor restart but failed because `hc sandbox run --all` did not reattach the app interface.
- Follow-up runs confirmed that agent registration succeeds on both Linux and macOS and the app interface is reattached. Restart still failed because the conductor runs in a separate process session: Linux kept port 8888 occupied, and macOS rejected signaling the launcher's process group. CI now locates the Holochain process by its unique sandbox path and waits for both ports to close before restarting.
- The latest Linux run reached the conductor restart step, then Holochain failed to bind its IPv6 listener because the address was still in use. The exchange workflow now leaves each fresh conductor running for the whole two-agent test; conductor restart remains documented separately and is no longer part of this integration test.
- The macOS Nix bootstrap also hit GitHub's unauthenticated API rate limit, so CI now downloads the official Holochain 0.7.2 Linux and Apple Silicon binaries and verifies their release SHA-256 checksums. The checksums passed; the first direct-binary attempt then revealed that `$GITHUB_PATH` only affects later steps. The installer now also adds the directory to the current shell's `PATH`.
- Run 7 passed clean Python dependency installation, unit tests, checksum-verified Holochain 0.7.2 setup, checkpoint loading, training, and agent registration on both Linux x86_64 and native macOS Apple Silicon ARM64. Both agents discovered the other and requested its signed contribution, but neither completed the transfer: the JavaScript client encoded byte fields as MessagePack binary while the Rust zome expected `Vec<u8>` MessagePack arrays. The bridge now converts transfer bytes to integer arrays and has a Node regression test.
- Run 8 confirmed that fix: the Linux agent received and verified the signed macOS contribution, but its test exited while macOS was still waiting for the Linux contribution. The CI was then changed to wait for both a verified incoming bundle and an acknowledgement of its own contribution before either agent stops.
- Run 9 passed on both clean runners. Each agent loaded the shared checkpoint, trained and published a signed update, received and verified the other platform's update, and acknowledged the update it served. This verifies two-way transfer between GitHub-hosted Linux x86_64 and native macOS Apple Silicon ARM64 environments; participant-owned machines and relay fallback still need separate testing.
- Run 10 transferred and verified contributions in both directions, but macOS did not observe Linux's acknowledgement for its own contribution before timeout. The peer service now retries the existing manifest signal (without resending model chunks) so an already validated recipient can send the acknowledgement again. Run 11 passed on both platforms with the retry enabled; each job confirmed a verified incoming signed update and an acknowledgement for its local update.

## Latest milestone — Linux Holochain setup parity

- Added the official one-time Nix/Holochain setup and 0.7.2 verification steps to the Linux guide, matching the macOS guide.
- Clarified Python environment activation for dashboard and peer commands in new terminals on both guides.

## Latest milestone — Separate platform onboarding pages

- Kept the Linux guide at the main onboarding URL and moved macOS setup to its own page with navigation between them.
- Included the shared contribution steps on both pages and documented macOS Python environment activation for its separate dashboard and peer-service terminals.
- Previewed both published pages and verified the cross-links.

## Latest milestone — Linux and macOS onboarding

- Kept the Linux setup guide and added clickable Linux/macOS choices at the start of onboarding.
- Added macOS Python and Node.js download links, Holochain's one-time Nix setup, 0.7.2 version checks, and the repository setup commands.

## Latest milestone — Interface visual refresh

- Restyled the public onboarding page and local dashboard with light surfaces, cyan-to-violet accents, soft network motifs, and rounded cards while retaining Velveteen branding.
- Kept the onboarding instructions, safety notices, dashboard labels, controls, API information, and application behavior unchanged. The update is limited to CSS and browser theme colors.
- Previewed both pages in the browser. The onboarding instructions and dashboard status, connected-node count, consent, and training controls remain visible.

## Latest milestone — Holochain-only bundle transfer

- Replaced the shared HTTPS artifact endpoint with bounded Holochain remote zome calls between conductors running the same DNA. Public DHT records continue to carry only identity/provenance metadata and content hashes; signed model artifacts remain on local disks.
- Added a persistent local signal listener to `velveteen peer run`. It receives transfer chunks from the Holochain app connection, validates the Holochain sender profile and bundle against its signed manifest/DHT record/checkpoint/tensor rules, writes it to local incoming storage, and makes validated bundles available for peer caching.
- Removed endpoint URLs and TLS certificate fields from peer profile schema v2. Each peer must update to the same current hApp/DNA and run the peer service to send or receive files. Holochain bootstrap and relay configuration remains necessary; relay services may carry encrypted packets when direct connections fail.
- Updated dashboard messaging, README, Holochain documentation, security notes, roadmap, and public onboarding instructions to require `velveteen peer run` and explain the actual Holochain call path.
- The Holochain WASM workspace builds and the DNA/hApp package successfully. At that milestone, no tests or conductor runtime checks were run; Run 9 later verified transfer between hosted Linux and native macOS conductors. The older same-host transfer smoke round below used the previous HTTPS implementation and does not validate this transport.
- Current package hashes: DNA `uhC0kohSPtk-rFYKianpqLAyQHPKhEOvPhtRDp2sRZeF6Hwps5JOB` (SHA-256 `95e73f39749d38e319e6d83322751c32d1dff8a7c0a4e4ce33f107d2f6396ba1`); hApp SHA-256 `09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c`.

## Completed

- Inspected the development host: AlmaLinux 10.3, Python 3.12.16, Intel Core i7-7500U with 2 cores / 4 threads, 15 GiB visible RAM, and no dedicated GPU exposed to this session.
- Confirmed Rust 1.100.1, Cargo 1.100.1, Node 22.23.4, Git 2.52.0, and Holochain CLI/conductor 0.7.2 are available; the wasm32-unknown-unknown target is installed. PyTorch, Safetensors, FastAPI, and Hugging Face tokenizers were not installed before project setup.
- Created this independent Git repository and established Phase 1 boundaries.
- Reviewed current PyTorch/Python install guidance, Safetensors serialization docs, Holochain 0.7 compatibility/validation docs, and primary research on FedAvg, gossip SGD, D-PSGD, DiLoCo-based decentralized training, collaborative inference, model merging, continual learning, and unlearning. See RESEARCH.md.
- Completed a Holochain hApp with immutable dataset, peer-profile, and contribution entries; dataset, peer, and parent-checkpoint lookup; WASM zomes; and packed DNA/hApp bundles.
- Added an initial local dashboard and JSON API. The Python standard-library server verifies a local checkpoint, binds to loopback, serves the dashboard, and exposes health, chat-style generation, and raw-prompt generation endpoints without adding dependencies or persisting prompts.
- Earlier peer implementation: Ed25519-signed content-addressed deltas, Holochain-authored peer profiles with a signed Ed25519-to-Holochain identity proof, HTTPS certificate pinning, replay-protected requests, explicit trust allowlists, bounded downloads, metadata/hash/tensor checks, deterministic uniform averaging, and a shared validation-loss regression gate. The completed same-host smoke round used the HTTPS implementation and is historical evidence only.
- Added a live connected-node count to the dashboard and `/api/health`. It includes the local peer node and trusted or discovered peers that answer a Holochain remote presence call. It measures peer reachability, not active optimizer steps; a stopped or expired peer service reports zero.
- Added an experimental open-membership peer mode: `peer run --open-network` accepts valid peer profiles found in the shared Holochain DHT without hand-exchanged IDs. The path requests bounded transfers and limits incoming storage; it does not automatically aggregate or adopt updates. Run 9 verified Linux/macOS CI peers; an unaffiliated participant on a user-owned machine remains to be tested.
- The previous Tailscale-only pilot file endpoint is retired from the transfer design. Holochain-only file transfer does not require Tailscale or router port forwarding, but it still depends on compatible Holochain bootstrap and relay settings.

## Current implementation status

Phase 1 proof of concept is implemented and exercised locally.

- Tokenizer: deterministic byte-level BPE, Unicode round trips, serialization, and immutable SHA-256 lineage ID.
- Model: configurable four-layer decoder Transformer with 1,288,640 parameters in the seed configuration.
- Dataset: CC0 original smoke fixture, deterministic 6/2 document split, source/license manifest, and split integrity checks.
- Training: 20 AdamW optimizer steps from random weights on CPU; cross-entropy, cosine schedule, gradient clipping, validation loss/perplexity, throughput and resource metrics.
- Checkpoint recovery: model, optimizer and RNG stored in Safetensors; JSON manifests are hashed; CLI resume path and test verified.
- Text generation: prompt generation with temperature, top-k and top-p sampling; output controls are sanitized for terminal display.
- Tests: 9 tests pass, including Unicode/BPE, dataset size caps and tamper detection, causal attention, generation, checkpoint recovery/resume, RNG restoration, checkpoint artifact tampering, and closed-peer self-authentication/remote allowlist enforcement.
- Holochain: the coordinator publishes and reads provenance, peer profiles, and contribution records by dataset or parent checkpoint. Peer clients verify both the Holochain author and Ed25519 profile proof before requesting a remote transfer.
- Peer transport: `velveteen peer run` advertises a peer profile, listens for Holochain app signals, requests peer bundles, verifies incoming files, and serves validated local copies through Holochain remote calls. `velveteen peer publish` publishes signed bundle metadata and stages files locally; `velveteen peer sync` requests a one-time transfer while a peer listener is active. Run 9 verified the current path between hosted Linux and native macOS conductors.
- Open joining: `velveteen peer join` publishes a Holochain-bound local signing identity to the DHT. The public onboarding page documents the local conductor, app-token, dashboard, and peer-service setup. This is not a one-click installer; a real external participant joining across separate machines has not been demonstrated.
- Dashboard/API: the local **Create identity & connect** action creates a mode-600 Ed25519 key when needed, binds it to the local Holochain agent, and publishes the profile to the DHT. The opt-in **Train Velveteen now** flow trains on the user's machine, stores the signed delta locally, and publishes public provenance after explicit consent. The browser never receives the private key or app token; prompts and raw dataset text remain local. The model remains a small next-token prototype and is not chat fine-tuned.
- Dashboard pilot contribution (2026-12-10): two 10-step signed updates were produced from the bundled CC0 seed fixture and published from the local agent to the shared HTTPS peer endpoint, with dataset and contribution records authored to Holochain. The first upload attempt hit a stale peer process that predated the POST upload handler; restarting the peer from the current checkout and resuming the saved bundle completed publication. Both new bundles share the same agent ID and parent checkpoint, so they cannot form an aggregation round together. The two older distinct-agent DHT records do not currently have downloadable bundles locally; their published endpoint `https://127.0.0.1.nip.io:18443` has no listener on this host.
- Public pilot: added a GitHub Pages onboarding site and prepared the base checkpoint and hApp as direct release assets so participants can start from compatible artifacts.
- Onboarding data preparation (2026-12-11): clarified that `my-data.txt` is a user-created UTF-8 text file saved in the repository root, added a terminal creation example, explained that text may cover any topic, blank-line-separated documents, the minimum two unique examples, and the processed output directory.
- Collaboration: contributions use an explicit local Ed25519 identity key and are exported as Safetensors plus a signed JSON manifest. Aggregation requires at least two unique allowlisted agents sharing the same parent checkpoint and writes a new branch directory. The local smoke round used two separately keyed agents and passed the default validation-loss regression gate; this tiny fixture result is pipeline evidence, not a model-quality claim.

The host differs slightly from the original machine description: the observed CPU is Intel Core i7-7500U, and the OS reports AlmaLinux 10.3 (not i7-7600U / AlmaLinux 10.2). The installed runtime is Python 3.12.16 with glibc 2.39. The selected CPU PyTorch wheel reports CUDA unavailable.

## Decisions

- Use byte-level BPE with all 256 bytes as base tokens and versioned special tokens. This guarantees Unicode round trips without an unknown byte.
- Use a compact pre-norm decoder Transformer with rotary positions, causal multi-head self-attention, GELU feed-forward layers, and tied token/output embeddings.
- Keep all model dimensions configurable. The smoke configuration is intended to fit modest CPU memory.
- Use a fully original CC0 fixture for the first training smoke run. This is a pipeline fixture, not a meaningful foundation corpus.
- Keep tensor weights in Safetensors and checkpoint/training metadata in JSON.
- Use the installed Holochain 0.7.2 conductor/CLI with HDK 0.7.2 and HDI 0.8.2. The 0.7.1/0.8.1 combination exposed duplicate transitive Wasmer error types; matching the installed 0.7.2 crate family resolved the build and compiles against the current host toolchain.
- Keep peer artifacts outside Holochain storage. Peer profiles and contribution metadata are public DHT records; the new transfer path carries bounded chunks over Holochain remote calls and stores assembled artifacts on each peer's disk. Closed mode additionally requires an explicit Ed25519 agent allowlist.
- Open peer mode verifies a Holochain-authored Ed25519 profile and signed requests but does not establish a person’s identity, prevent Sybil membership, or imply that a contribution is trustworthy. Downloaded deltas remain quarantined for local review; the service has basic concurrency and signed-agent quotas, but no distributed denial-of-service mitigation.
- The former shared endpoint created one availability point; Holochain metadata remains agent-authored and does not provide global model consensus. Profile discovery can lag up to one peer polling interval.
- Historical same-host local round: two isolated Holochain conductors and Ed25519 contributor identities completed a dashboard-driven contribution, signed HTTPS upload, DHT discovery, peer download, a second contribution, and manual aggregation. This does not validate the current Holochain remote-call transfer path, cross-machine connectivity, or useful model quality.

## Actual metrics

Seed smoke run: 20 steps, batch size 4, context length 64, 5,120 input tokens by the configured token-count estimate, 1,288,640 parameters, PyTorch 2.15.0+cpu, two CPU threads.

- At step 10: training loss 4.9095, validation loss 5.1153, validation perplexity 166.55.
- At step 20: training loss 4.6936, validation loss 5.0150, validation perplexity 150.65.
- Throughput over the final 10-step interval: 3,692.7 tokens/second (project counter uses batch × context × steps).
- Process RSS at step 20: about 362.9 MiB; observed system RAM use was 47.9% of 15.26 GiB.
- Safetensors checkpoint ID: sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1.
- A generated sample is visibly nonsensical, as expected from 20 steps on a tiny fixture. These values are pipeline smoke metrics, not model benchmarks or evidence of useful language ability.
- Tests: 9 passed with pytest 9.2.0. `pip check` reports no broken requirements.
- The CLI resume command reopened the step-20 checkpoint and returned the same checkpoint ID and metrics without taking an additional optimizer step.
- The run now retains a copy of the exact dataset manifest alongside checkpoint metadata so the referenced provenance record remains available.
- Holochain validation: 2 Rust unit tests passed for valid records and malformed hash/split/count rejection.
- Holochain WASM build: `RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown --offline` passed.
- Holochain packaging: `hc dna pack holochain/dna` and `hc app pack holochain/happ` both passed. The bundles are `holochain/dna/velveteen.dna` and `holochain/happ/velveteen_network.happ`.
- Prior HTTPS-pilot bundle IDs (superseded by the schema-v2 packages listed above): DNA hash `uhC0kZSPtYH00viAcGdikuz7qu8aAWEVwfUNtLnFFXZJFQ5k9Ibxh`; DNA SHA-256 `085049e45dab7db377acb33a95fd2771d53a12820f6953a53ab40b530a034535`; hApp SHA-256 `d0435655b3c5cd214fa69c99aaa659e8a2453279bddac6a71a41b12cadf9d80b`.
- Runtime sandbox attempt failed with `Failed to bind iroh endpoint` / `Operation not permitted`; the limitation is the execution environment's socket permission, not a reported manifest or WASM validation error. `cargo fmt --all -- --check` was unavailable because `rustfmt` is not installed.
- Two-conductor smoke round: the coordinator downloaded the second contributor's signed bundle from the loopback HTTPS hub after discovering its Holochain metadata. Both contributions shared parent checkpoint `sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1`; aggregation produced candidate checkpoint `sha256:41b2c9877aa9249507fec942cfa768231b3580f65faccd87dc22b6aefdbf0bed`. On the tiny held-out fixture, parent validation loss was 5.013420 and candidate loss was 4.946033 (−1.344%); the configured maximum permitted regression is +2%. Iroh relay/gossip timeouts occurred intermittently, so repeatability across different hosts still needs validation.
- Dashboard pilot updates: on `data/processed/seed` (CC0-1.0, 6 training documents and 2 validation documents), each local run used 10 steps and reported training loss 4.461675, validation loss 4.788451, and perplexity 120.115. Both signed contribution IDs, `sha256:4a6d7a2a662655d37bf79c555c98d7a41e5d32e40537e14770b23b8b80b38e40` and `sha256:fcdba1573bf5f1316d418a0bf3fc67e3882f15e52aa6d5b89998b1e0f7f7b187`, target parent checkpoint `sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1` and come from the same agent. They have not been aggregated.

## Known issues

- The included fixture is not a broad training corpus; no larger openly licensed corpus has been prepared.
- The completed two-conductor demonstration ran on one host with temporary conductors and the former loopback HTTPS hub. Run 9 separately verified Holochain discovery and two-way signed transfer between hosted Linux and native macOS CI agents. Participant-owned machines, relay fallback, repeatability under long-running use, a production corpus, and a conversation-tuned model remain future work.
- The latest dashboard updates are from one agent; the aggregator requires at least two unique agent IDs per round. Two older DHT contributions have distinct authors, but their published endpoint is not listening and their signed update files are absent from the local incoming directory. A new multi-agent aggregation round needs a reachable bundle from another agent.
- Checkpoints include optimizer state and CPU RNG states; the generated sample quality is very low and not benchmarked.
- Package versions are pinned for the initial CPU setup; accelerator variants for future GPU participants need separate lock profiles.

## Next steps

1. Prepare a larger openly licensed corpus with deterministic manifests and held-out evaluation data.
2. Repeat the two-conductor flow from separate machines on reachable Holochain bootstrap/relay infrastructure and measure reliability.
3. Package and document the clean-machine onboarding needed for an external participant to join the Holochain peer network.
4. Specify and evaluate contribution compatibility, privacy, poisoning resistance, and aggregation policy.
5. Exercise the local dashboard with later checkpoints and refine the conversation prompt format as model quality improves.
6. Run larger signed multi-agent rounds and compare them against the local-only baseline on a fixed licensed holdout.
7. Stand up production Holochain bootstrap/relay infrastructure, package the local conductor/hApp setup, review open-network protections, then demonstrate an unaffiliated participant joining and transferring from a clean machine.
8. Retrieve a compatible signed update from a second distinct agent, aggregate it with one local contribution into a new candidate branch, and evaluate it before considering any base-checkpoint promotion.

### Independent checkpoint recovery evidence

[Native synchronization run](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49345377111) passed on hosted Linux x86_64 and Apple Silicon ARM64. Each validator activated three generations, served inference after each activation and agreed on the canonical weights. A separate observer on each platform joined at generation 1 without a seed checkpoint, went offline for two generations, resumed an interrupted transfer, and recovered generation 3 again after deletion of its disposable registry and checkpoint cache. Final network model ID was `sha256:e119e83a42c03388213e007388d3307f198ea89720fd81fb6f5f632899328401` and canonical weights were `sha256:a49e0857efd63ad43c3f47f3e11ce9050b5956c826ceaa19797856acaaa838e0`. Linux passed 18 Python tests with one platform skip. Apple Silicon passed 19 tests.

| Observer | Full recovery bytes | Transfer seconds | Previously saved bytes | Bytes fetched on resume |
| --- | ---: | ---: | ---: | ---: |
| Linux x86_64 | 5,174,144 | 62.789 | 263,898 | 4,910,246 |
| macOS ARM64 | 5,174,142 | 21.804 | 263,898 | 4,910,246 |

[GitHub Pages](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49344229835) deployed both platform guides. A separate same-host Linux run exposed a measurement race between registry installation and the subsequent status write. The completion check now waits for the successful sync record for the exact active model. The acceptance workflow also exercises a recovered observer publishing a signed contribution for that model. A full two-machine physical rollout requires the intended pilot trust policy and access to both enrolled hosts.
