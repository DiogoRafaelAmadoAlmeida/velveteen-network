# Growth milestone acceptance report

This ledger preserves the schema 4 baseline at `292ea0e`. See the [parallel training report](PARALLEL_REPORT.md) for the single-window trial and the [open-prefix report](OPEN_TRAINING.md) for the current experimental acceptance status. Results below belong to their original protocols and runs.

**Research implementation, no live deployment.** The existing pilot, original validator keys, model, tokenizer, optimizer history and educational progress are unchanged. No new peer protocol or centralized service was introduced. [Holochain is the sole participant communication mechanism](ARCHITECTURE.md#permanent-holochain-communication-boundary). This report distinguishes activation evidence, offline arithmetic and demand projections.

## Measured boundaries

- **Largest genuine population.** [Twelve live Holochain conductors](evidence/growth-v1/nine-grants.json) on one Linux host comprised two validators, a separate non-voting issuer and nine new applicants. Each applicant discovered the same policy and verified its own grant. All twelve bindings were visible together. The median time from application publication to grant verification was 20.85 seconds. This admission test performed no training. The eight-update limit per generation remains.
- **Genuine learning.** Five educational peers on a single Linux host converged on V3 in the compact trial. Four trained for the final parent. A second late joiner synchronized without training. V1, V2 and V3 incorporated 3, 3 and 4 updates, totaling 30,720 approved input positions. [Signed generations](evidence/growth-v1/network.json) record the same final weight hash for all five. The previous [schema 3 SFT trial](LANGUAGE_DEVELOPMENT.md#approved-network-trial) reached V3 with 21,504 approved inputs. The separate [earlier schema 2 test](PROGRESS.md#nine-trained-generations-on-independent-linux-conductors) trained nine consecutive generations. A historical V101 experiment trained only its final step after 100 synthetic ancestors.
- **New identities.** The compact network started with two validators and one contributor. A previously unknown key joined after V2, inherited its curriculum without installing V1 weights, used the dashboard's loopback start action, downloaded and verified McGuffey (121,639 bytes), trained 3,072 input positions and published while one validator service was interrupted. After recovery both validators included it in V3. The second newcomer inherited V3. Stop was confirmed on all learners. The run lasted 802.83 seconds. The harness called the dashboard endpoint directly. The earlier browser-closure test was on schema 3.
- **Control traffic.** The first training trial used local fixtures for transition and grant preparation and Holochain for proof discovery and model exchange. The separate [four-conductor drill](evidence/growth-v1/coordination.json) posted both endorsements, an application, a grant and a nonrenewal through the synchronization hApp. The applicant checked the grant at parent 31 and its expiry at 32. The fixture did not train 32 generations. A [further four-conductor run](evidence/growth-v1/keyed.json) verified the keyed lookup change in 177.75 seconds. Automated tests authorized 12 concurrent unique requests plus retries and rejected the next request at a configured quota.
- **Full Holochain repeat.** The [second training run](evidence/growth-v1/training.json) used a sixth independent conductor as the non-voting issuer. Both endorsements, policy discovery, all three contributor applications, grant discovery, training coordination and checkpoint exchange used Holochain. It reproduced the V1–V3 counts, the late 3,072-position McGuffey update, validator recovery, five-way convergence and persistent Stop in 1,255.45 seconds. The five peers in this trial agreed on a weight hash beginning `fe1468565acadf36`. New identities and assignments make the two runs distinct. Do not combine their totals.
- **Committee messaging.** [Three reviewers](evidence/growth-v1/committee.json) each repeated the evaluation of a fixed signed CPU update and submitted a ballot through Holochain. Two original observers independently obtained the same 3-of-4 certificate. One key remained offline. The test used preinstalled evaluation inputs, without remote review of a fresh tensor transfer or any change to live approval authority.
- **Scale.** [Synthetic signed V10,000](NETWORK_BENCHMARKS.md) took 44.27 seconds for the initial local check and 5.44 seconds unchanged. The largest demand simulation modeled one million participants. V100,000 and V1,000,000 storage values are projections. No public Holochain service was load-tested.
- **Language.** [The controlled study](LANGUAGE_DEVELOPMENT.md#controlled-reader-comparison) used Alice, McGuffey and Aesop. Mixed training improved held-out Wizard bits per byte to 3.2354 from 3.2428 for Alice-only training. Exact answers remained 0/70. Some subjects regressed. Neither increased training inputs nor agreement on weights establishes intelligence.

## Objective ledger

| Objective | Classification | Evidence and remaining limits |
| --- | --- | --- |
| 0 · Resume and architecture audit | Implemented and experimentally verified | [Baseline and decisions](SCALABILITY.md) recorded before protocol work. Live data stayed untouched. |
| 1 · CPU-first model and Holochain boundary | Implemented and covered by automated tests | Permanent instructions, historical signature replay, loopback and onboarding tests. No pretrained model or external inference. |
| 2 · Dynamic enrollment | Partially implemented | Joint transition, delegated grants, expiration, renewal, issuer budgets, binding and nonrenewal. Nine new identities enrolled on an unchanged policy. Human vetting, issuer availability, identity grinding and delayed revocation remain. |
| 3 · Continuous internet lessons | Implemented and experimentally verified | Signed late update with a fresh download. Requires consent, authorization, a reachable source or cache and validation quorum. |
| 4 · Approved sources | Partially implemented | [Three texts from one provider](INTERNET_EDUCATION.md). Other publishers, revision-specific licensing and catalog rotation remain. |
| 5 · Curriculum and language | Partially implemented | Seven stages, replay and retention checks. No reliable comprehension, instruction following, conversation or promotion demonstrated. |
| 6 · Distributed educational work | Partially implemented | Assignment v2 and 24 deterministic streams, overlap-aware cursor advancement. No exclusive scheduling or global coverage guarantee. |
| 7 · Validation committees | Partially implemented | [Authorized shadow review](DISTRIBUTED_VALIDATION.md), 12 test keys and nine CPU evaluations offline, then a 3-of-4 Holochain review with two observers. No live authority transfer or replacement policy. |
| 8 · Hierarchical aggregation | Partially implemented | [Flat and counted tree](HIERARCHICAL_AGGREGATION.md) matched exactly on three real deltas. Remote intermediate sums and replacement remain. |
| 9 · Parallel training groups | Partially implemented | Concurrent peer workers used different streams. Controlled specialist arms ran serially. No independently scheduled network subgroups. |
| 10 · Balancing | Partially implemented | Local timing adapts the step count. Retries retain it. A [paired simulation](NETWORK_BENCHMARKS.md#lesson-distribution-after-dropout) measured returns to abandoned streams. No guaranteed device-aware reassignment. |
| 11 · Cumulative intelligence | Partially implemented | Signed weights and curriculum converge. Durable skill improvement across generations remains unproven. |
| 12 · Checkpoint distribution | Partially implemented | Latest-only inheritance and bounded providers. A schema 4 fault-injection test resumed after provider loss, rejected corruption and completed from a third provider. Forced live failover and large-scale replication remain unverified. |
| 13 · Scalability | Partially implemented | Bounded repeated polling, sampled probes and streaming sums. Global profile and contribution reads, cold replay and the two voters still limit growth. |
| 14 · Fault recovery | Partially implemented | Validator restart, delayed inclusion and failover under injected faults. [Native routing trouble](SCALABILITY.md#failure-observed-during-admission) interrupted a churn test. Issuer outage and multi-day churn need further trials. |
| 15 · Safety, privacy and quality | Partially implemented | Pinned public HTTPS sources, integrity, text filters and disjoint holdouts. No proof against poisoning, privacy leakage or collusion. |
| 16 · Continuous and offline operation | Partially implemented | Persistent consent, cached lessons and restart recovery. Fully disconnected training and later reconciliation remain open. |
| 17 · Dashboard | Partially implemented | Existing controls, enrollment, sampled reachability, assignments, retention, caches, approvals and worker resources. No comprehensive network traffic meter. |
| 18 · Resource efficiency | Partially implemented | Thread, batch, memory, disk, temperature and transfer bounds. Duration, shared-host contention and long-lived journal growth remain risks. |
| 19 · Education versus search | Implemented and covered by automated tests | Catalog-bound acquisition only. No chat-triggered browsing, chat training or external model API. |
| 20 · Large population stress | Experimentally simulated | 18 demand scenarios through one million at 10%, 30% and 50% disconnection. No measured million-peer throughput. |
| 21 · End-to-end acceptance | Partially implemented | Real late join, enrollment beyond eight, inheritance, approved work, validator restart, committee voting and stop. Unattended device-level, browser and source-failure combinations remain. |
| 22 · Scientific comparison | Partially implemented | Equal input budgets and common SFT seed. Different supervised masks, one run, no per-arm network cost or physical parallel speedup. |
| 23 · Versioning and continuity | Partially implemented | Signed schema 3 to 4 boundary, protected historical verification and staged consent. Further changes require a safe authorized transition. |
| 24 · Documentation and delivery | Implemented and experimentally verified | [Operator steps](DYNAMIC_ENROLLMENT.md), platform pages, scripts and [handoff](PROGRESS.md#session-handoff). Both public guides matched their Git hashes. |
| 25 · Phased implementation | Partially implemented | Recoverable commits and evidence. Remaining network-scale phases require additional protocol work. |
| 26 · Acceptance report | Implemented and covered by automated tests | Signed results replay with the command below. Timing, environment and observations are reported separately from signatures. |

## Native verification and public deployment

The [final Linux and macOS 26 Apple Silicon run](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49829747121) passed both native jobs and the comparison of signed lineage and weights at [31c534a](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/31c534a8c1f7e8c947e820c961a4876fb83a501f). Linux passed 91 tests with one platform skip. macOS passed all 92. PyTorch warned that the virtual display device lacked Metal 2.0. CPU tests completed. The [prior macOS 15 and Linux run](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49823792186) passed at `a9713fb`. Two default runs encountered unallocated GitHub Mac runners. The final retry used the existing macOS 26 option.

The hosted workflow verified the new public evidence and ran the existing native exchange, recovery and lineage tests. The schema 4 training and admission trials used separate conductors on one Linux computer. Participant-owned laptops and geographically distributed schema 4 operation remain unverified. The [Pages deployment](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49820038098) succeeded. Both published guides matched the local files by SHA-256.

## Verify or repeat

Use an activated checkout with the installed client and existing Holochain tools. The first two commands are offline. Real drills require unused local ports, new private directories, disposable network settings and working Holochain infrastructure. Each command creates its own sandbox. Never point one at a live registry. The training drill also needs verified [reader splits](INTERNET_EDUCATION.md#reproduce-the-offline-comparison). Fresh identities change assignments, timing and weight hashes.

```sh
python scripts/ci/verify_education_evidence.py
python scripts/ci/verify_growth.py
python scripts/ci/run_coordination.py --root work/new-admission --port 32260 --applicants 9 --keep-online
python scripts/ci/run_enrollment.py --root work/new-enrollment --port 32500 --alice "${ALICE:?}" --readers "${READERS:?}"
python scripts/ci/run_review_network.py --root work/new-review --port 32700 --seed "${SFT:?}" --study "${STUDY:?}"
```

The verifiers authenticate public certificates and compare recorded measurements. They cannot reconstruct a training run from signatures, prove how many independent people participated, or authenticate operating-system timings. Private signing material, identities' local journals, raw downloads and weights stay outside Git.

## Next milestone

Build and exercise **paged Holochain profile and application indexes plus signed admission windows** before increasing the round size. Retain the current hApp for compatibility tests. Measure high-churn replay and saturation in an isolated Holochain environment. Then test remote counted aggregation, committee availability and rollback on independent hosts. Keep both original approvals until an explicit, independently tested and cryptographically authorized transition exists.
