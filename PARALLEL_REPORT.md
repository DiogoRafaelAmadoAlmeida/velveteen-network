# Open-ended distributed training · acceptance report

**Partially implemented on 16 December 2026.** A private schema 5 network approved **10 genuine contributions in one generation**. On one Linux laptop, up to **nine trainers in four groups** had overlapping optimizer intervals, and **16 independent Holochain conductors** ran together. The final update passed two independent loss gates and reproduced the flat reference weight hash. No evidence here establishes open-ended capacity, independent physical ownership, language proficiency or approval to migrate the pilot.

This report continues [the earlier milestone](GROWTH_REPORT.md) at [292ea0e](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/292ea0e0b6153721ed884b729c3629567fa9f4e6). The experimental charter was explicitly signed by both original **disposable** authorities. No production transition was approved. No live checkpoint, key, policy, training consent, installed hApp or operator service was replaced.

## Answers to the 18 acceptance questions

| # | Question | Answer and classification |
| ---: | --- | --- |
| 1 | Open-ended enrollment without a roster? | **Partially implemented.** A previously unknown key can get an expiring grant without rewriting the contributor roster. The separate [prefix index](SHARDED_DISCOVERY.md) supports replicated admission. The training launcher still uses legacy profile registration and one grant issuer. |
| 2 | Open-ended simultaneous training? | **Partially implemented.** Multiple real groups can work concurrently. The lab accepts up to 16 offers per parent. The independent scheduler handles 64 candidates per prefix page. An arbitrary number of pages cannot yet activate one successor together. |
| 3 | Does eight still cap a generation? | **Implemented and experimentally verified.** No for schema 5. V1 and V3 exceeded eight. Schemas 2–4 keep their signed limits and schema 1 keeps its original pair. |
| 4 | Most genuine updates incorporated at once? | **Implemented and experimentally verified.** Ten different eligible authors in V3. The complete sequence was 9, 8, 10. |
| 5 | Peak simultaneous training? | **Implemented and experimentally verified.** Nine distinct workers in four groups, measured between completed optimizer steps on one common clock. Processes shared four hardware threads. |
| 6 | Peak genuine conductors? | **Implemented and experimentally verified.** Sixteen in one private network, including two original authorities, four delegated reviewers and ten trainers. Fifteen processes measured final installation. The other authority independently observed V1. |
| 7 | Largest simulated population? | **Experimentally simulated.** One million offers, including finite queues and failure scenarios. Across nine populations, three policies and three dropout rates, 81 runs performed zero model updates. |
| 8 | Can a committee authorize generations? | **Implemented and experimentally verified.** Yes under dual delegation. All three generations have a 3-of-4 or stronger final certificate. Two independent signatures were required for each work and intermediate decision. |
| 9 | Are the two originals still computational bottlenecks? | **Implemented and experimentally verified** for the isolated change of authority. Neither original approved individual schema 5 updates or final candidates. A single original rechecked every result *after* approval for comparison. The old pair remain mandatory on historical protocols and at the transition. |
| 10 | Distributed hierarchical aggregation? | **Implemented and experimentally verified.** Separate reviewers fetched and recomputed group and parent sums over Holochain. V3 combined four groups through two levels. Independent device ownership remains untested. |
| 11 | Are parallel groups operational? | **Implemented and experimentally verified.** Yes for a certified collection window with a common parent. Training overlapped in every generation. Groups still share one issuer, a collection cutoff and finality. |
| 12 | Is abandoned work automatically reassigned? | **Partially implemented.** After a forced interruption the reserve published the same work ID 8.75 seconds after expiry. Its update counted once. General device loss, multiple missing receipts and arbitrary partitions can still stall progress. |
| 13 | Can newcomers inherit progress? | **Implemented and experimentally verified.** A new participant checked both prior approvals, received 99,577 artifact bytes for V2, inherited its educational state and contributed to V3 without training from the seed. |
| 14 | Does adding participants increase useful throughput? | **Partially implemented.** The [larger cohort](NETWORK_BENCHMARKS.md#comparing-cohorts) delivered 357,396 approved positions/h during rounds compared with 156,117 for the smaller one. The observed 2.29× ratio falls to 1.77× with setup included. Different CPU priority, waiting and propagation times prevent a causal scaling claim. |
| 15 | Is participant communication exclusively Holochain? | **Implemented and covered by automated tests.** Yes in the reviewed paths. See [boundary checks](tests/test_holochain_boundary.py). The review covers code and observed exchanges. It cannot certify every dependency or replace a packet-level audit. |
| 16 | Independently owned physical computers? | **Blocked.** No second authorized owner-operated installation and controlled inter-device native infrastructure were available. The [external join procedure](PHYSICAL_NETWORK_TESTING.md#additional-schema-5-acceptance) is implemented but awaiting physical verification. |
| 17 | Which bottlenecks remain? | **Partially implemented.** Concentrated link metadata, single-window issuance, two-of-two subtrees, a bounded reviewer pool, full history replay, repeated polling, missing receipts, synchronization and single-host contention remain. See [failure boundaries](#failure-boundaries). |
| 18 | What comes next? | **Remaining future work.** Connect replicated prefix admission to end-to-end certified multi-page training, then repeat the same workload with independently operated reviewers and trainers. See [next experiment](#next-experiment). |

## Revisions and evidence

All tests use fresh test state or read-only evidence. The shorthand in the acceptance table identifies these runs. Elapsed times include startup unless otherwise marked.

- **Training T** used [3747c9f](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/commit/3747c9f) at actor launch. Earlier setup began in a working tree based on `5369aa0`. It ran **1,671.72 s** including setup and an operator hold, with **835.48 s** from first round entry through last installation. One AlmaLinux 10.3 x86_64 laptop reported an i7-7500U and 15.26 GiB usable RAM. There were 15 then 16 Holochain 0.7.2 conductors, and 14 then 15 measured actors. Each had its own identity and registry. The synchronization hApp used a private native loopback Kitsune bootstrap and Iroh relay. The one-layer model started from random weights. Each update used 12 CPU steps of two 128-position windows from verified Alice, McGuffey or Aesop splits. [Signed public report](evidence/parallel-v1/trial.json) · [recalculated metrics](evidence/parallel-v1/metrics.json) · [reproduction](PARALLEL_TRAINING.md#reproduce-the-local-checks).
- **Discovery D** used the separate experimental DNA, three isolated Linux conductors and a private native network, **476.623 s** at `7b535c8`. One issuer, one applicant and a third observer checked issuance in 42.851 s, expiry, provider discovery, a split of nine announcements from one applicant across two buckets and nonrenewal. The observer saw 8 + 1 entries 121.033 s after publication. An earlier relay configuration error was corrected before this measurement. [Evidence](evidence/parallel-v1/discovery.json) · [retrieval limits](SHARDED_DISCOVERY.md).
- **Synthetic S** used one Linux process, no conductor and no training. The [finite queue comparison](evidence/parallel-v1/simulation.json) took **16.239 s** for 81 cases. The [lease exercise](evidence/parallel-v1/leases.json) used 64 simulated participants over 128 windows at each of 10%, 30% and 50% loss. Both are published with `5369aa0`. The [authority replay](evidence/parallel-v1/authority-history.json) at `7b535c8` verified 10,000 synthetic decisions in 78.03 s. The optional 3,577-byte read-only summary verified in 6.49 ms. It cannot authorize voting or replace replay in the lab registry.
- **Regression R** used the Linux checkout at `177664d` with the control replay test added. The complete Python suite passed 174 tests with one macOS-only skip in **45.01 s**. Three dashboard and four client JavaScript tests passed. The separate discovery and original Rust suites passed three and two tests respectively. The signed historical, discovery and training verifiers passed. These checks do not add participants to T.

**Control C** used four then five trainers, 10 then 11 conductors and the same CPU laptop. Setup began at `3747c9f` and actors launched at `6213f36`. The [control evidence](evidence/parallel-v1/control-four.json) independently verifies 4, 3 and 5 updates in **1,316.43 s**, with five recorded stops. Each original pin was separately recalculated from the operator's pre-transition registry. The [complete comparison](NETWORK_BENCHMARKS.md#comparing-cohorts) explains differences in setup, priority and timing.

## Mandatory acceptance ledger

| Test | Result | Exact scope and evidence |
| --- | --- | --- |
| A · Dynamic population | Implemented and experimentally verified | T grew from 15 to 16 conductors while the network continued. A fresh registration followed V1 during the V2 window. Admission and first work were for V3. The observation establishes an ongoing session, without claiming registration during an optimizer step. D separately verified bounded index operations. |
| B · Beyond eight | Implemented and experimentally verified | T V1 approved nine in 455.86 s. V3 approved ten in 160.37 s. Round spans run from earliest entry to last installation and overlap across participants. |
| C · Concurrent training | Implemented and experimentally verified | T recorded peaks of 8, 6 and 9 across 3, 3 and 4 groups. Multiple groups trained concurrently for 1.238, 2.346 and 2.636 s. [Interval algorithm](scripts/ci/verify_parallel.py). |
| D · Distributed reduction | Implemented and experimentally verified | T reviewers performed 8, 8 and 14 work or combination computations. V3 grouped 3 + 3 + 2 + 2 updates. Two reviewers checked every node. The reference observer's three independent flat weight hashes matched. [Reduction rules](HIERARCHICAL_AGGREGATION.md). |
| E · Delegated approval | Implemented and experimentally verified | T observed 4, 3 and 3 final signatures from the authorized four. Neither original was eligible. [Quorum assumptions](DISTRIBUTED_VALIDATION.md#schema-5-committee-authority). |
| F · Reassignment after disappearance | Partially implemented | T V2 lasted 238.00 s. The original owner stopped after one optimizer step. A reserve took the same assignment through a signed handover after the 120 s lease. Seven original updates and one replacement counted once each. The process and conductor stayed available. Physical disappearance is untested. |
| G · Newcomer inherits V2 | Implemented and experimentally verified | T's tenth trainer received no seed path, verified the V2 history, weights and school state through Holochain, then published one of ten V3 updates. All 15 measured actors installed the same final model. |
| H · Cross-platform schema 5 | Partially implemented | See [native checks](#native-checks). Separate native networks cannot demonstrate one shared schema 5 lineage across operating systems. |
| I · Physical deployment | Blocked | Zero qualifying owner-operated pairs. No trial elapsed time or device revision exists. The `ccea4c6` [host and participant guide](PHYSICAL_NETWORK_TESTING.md) requires an authorized private network. |
| J · Exclusive transport | Implemented and covered by automated tests | R scanned application imports, clients, endpoints, zomes, CI harnesses and dashboard origins. D and T exercised native communication. No alternate application transport was found. No independent wire capture was taken. |
| K · Growth | Implemented and experimentally verified | T exceeded the previous 12-conductor admission peak and four-update educational peak. S measures demand and queue saturation separately. Neither run establishes unlimited growth. |
| L · Continuous Train and Stop | Partially implemented | T used the existing dashboard action, learner and control files. It observed three generations and ten durable stops, including renewed test consent after one forced interruption. The scripted run ends at V3. Indefinite service, restart during every phase and browser closure on schema 5 remain to be demonstrated. |
| M · Educational integrity | Implemented and experimentally verified | T passed both pinned numerical checks on every approved generation. Loss fell on both. Stage 0 remained unchanged. This measures a small from-scratch experiment only. |

## Educational result

The [reader provenance and gates](INTERNET_EDUCATION.md) were preserved. No pretrained weights, external inference service, private conversation or retired exam was used. All 27 updates are distinct within their own parent. Repeating finite readers means approved inputs can overlap text already studied.

| State | New approved positions | Cumulative positions | First holdout loss | Second holdout loss |
| --- | ---: | ---: | ---: | ---: |
| Seed | 0 | 0 | 5.571143 | 5.577799 |
| V1 | 27,648 | 27,648 | 5.546552 | 5.556059 |
| V2 | 24,576 | 52,224 | 5.519987 | 5.531873 |
| V3 | 30,720 | 82,944 | 5.491505 | 5.505241 |

Both retention scores stayed at zero. There was no stage promotion. The V3 canonical model ID is `sha256:262e455c60a6888c717ad9132f0d276a53a725614c0586153eefc15aac6e0009`. Its weight hash is `sha256:a50f8a5dd099c82f6c4d3e9ab4db792990077d114f8ca26151f1a338f44d07ae`.

## Native checks

- [The initial private pair](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49864009490) at `6213f36` failed. Ubuntu 24.04 passed 162 tests with one skip and confirmed V1 with four updates before an error in the next window. Apple Silicon macOS 26 passed 163 tests and ended during registration after nine of ten initial cells registered. The initial diagnostics did not identify precise causes. Neither attempt counts as a completed trial. The follow-up at `177664d` added interface readiness checks, keyed fresh-cell bindings, serialized macOS startup and filtered diagnostics.
- [Standalone Linux](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49865920128) at `ccea4c6` passed 171 tests with one skip. The [summary](evidence/parallel-v1/hosted-standalone.json) records 11 Ubuntu 24.04 conductors, 4, 3 and 5 approved updates in 544.80 s including setup, five concurrent trainers in two groups at peak, 36,864 inputs, a 99,577-byte V2 inheritance, a replacement 11.42 s after expiry and five reported stops. The newcomer ran the standalone command with explicit disposable test consent. The client verified its original policy pin. Offline replay of this fresh report checked signatures without an independently supplied pin. Subsequent CI requires the operator digest and measured cross-group overlap.

The public hosted artifacts contain aggregate measurements only. The original signed reports stayed on their isolated runners. Each fresh charter and assignment schedule forms its own lineage. Never compare the independently initialized final model IDs as a cross-platform agreement test.

The [onboarding deployment](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49859754831) passed at `3747c9f`. Both [Linux](https://diogorafaelamadoalmeida.github.io/velveteen-network/) and [Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html) returned the exact bytes of the published sources. The ordinary installation retains the original protocol. The private procedure requires separate consent, credentials and a test network.

## Failure boundaries

- **Enrollment and retrieval.** The sharded DNA limits linked entry bodies at the coordinator and narrows address and tag ranges. Native link-count metadata can still grow under hostile concentration. Missing records trigger retry. Repeated sweeps are necessary. The separate replicated issuer tests cover simulated failures. The training network still uses the original profile directory at registration, one admission issuer and a 128-row mailbox guard. Having fewer visible records never certifies global absence.
- **Scheduling and transfer.** One page coordinates a parent. The drill fixes training budgets and deliberately interrupts one worker. [Capacity and lease tests](WORKLOAD_BALANCING.md) cover heterogeneity and standby depletion. They do not prove long-term fairness, starvation freedom or autonomous recovery after arbitrary churn. Handover voters record signed metadata before tensor evaluation. An unavailable payload with a timely receipt can stall approval. A late offer can miss the collection cutoff. Offline arithmetic for 76 synthetic updates across 17 pages cannot authorize a generation.
- **Validation.** Every selected two-of-two subtree must be available. The final three-of-four rule assumes at most one faulty member and durable journals. The pool is fixed by the charter at up to 128 keys. Selection is predictable. A compromised quorum, identity grinding, correlated outages and hidden decisions remain risks. A partition or split votes can halt progress. No timeout or rollback authorizes a rival successor.
- **Recovery.** Tests cover altered commitments, stale assignments, duplicate authors, missing and out-of-order links, signatures, locked decisions across restarts, invalid transitions, rollback, cancellation and inheritance. The historical checkpoint suite covers corrupt chunks and resumable transfer. Power loss during every schema 5 phase, prolonged partitions, live replica loss and a long endurance run remain open. No quorum means no activation. Stop was confirmed by reopening local control state. A manual mid-lesson cancellation can close the finite actor and its local transfer listener. The harness injects new consent only into its own disposable interrupted actor.
- **Operation.** The reference observer downloads every update for the experiment. Its comparison is independent of final approval, but the measurement harness waits for its installation before shutdown. Operational participants would need replicated audit availability, bounded history catch-up and explicit retention budgets. Complete disk growth, native packet counts, sustained CPU utilization and continuous queue depth were not measured. The [dashboard](CONTINUOUS_EDUCATION.md) distinguishes local observations from unavailable network-wide counts.
- **Trust.** The [transition policy](PROTOCOL_TRANSITIONS.md) preserves schemas 1–4 and the earlier advisory committee. Schema 5 acts only in its own registry after both original endorsements. Migration of an existing nonzero registry, public rollout and governance changes remain unauthorized.

## Replay the evidence

Use the existing project environment. The original digest below identifies T. For a different network, obtain its trusted digest independently. Verifying a digest copied from an untrusted report alone cannot establish provenance.

```sh
python scripts/ci/verify_education_evidence.py
python scripts/ci/verify_growth.py
python scripts/ci/verify_discovery.py
python scripts/ci/verify_parallel.py --pin sha256:a9113f7e20286c578f55dd539423f74c47b68240874f75482f961cb45efcd483
python -m pytest -q
node --test tests/dashboard_parallel.test.mjs
npm test --prefix holochain/client
```

Signatures bind assignments, tensor commitments, reported scores, lineage and approvals. The public verifier recomputes policy, receipts, tree structure, overlap and totals. No raw model tensors or private state are published. Timings, counters, Stop observations, physical ownership and actual numerical execution cannot be established from signatures alone. The observer evaluated the original tensors during T.

## Next experiment

First extend the [multi-page reduction tests](HIERARCHICAL_AGGREGATION.md) with two concurrently issued, disjoint prefix pages whose grants come from the versioned sharded DNA. Withhold one issuer, duplicate an identity across pages and delay a child certificate. Require disjoint signed coverage, explicit gaps, two independently verified parent sums and one canonical successor. Verify safe refusal on incomplete history before enabling activation. Then run that path on a controlled Holochain network with replicated reviewers, a genuinely disconnected worker, a late independent machine and a mixed Linux and Apple Silicon cohort. Repeat fixed-work and fixed-work-per-participant controls before claiming scaling efficiency.
