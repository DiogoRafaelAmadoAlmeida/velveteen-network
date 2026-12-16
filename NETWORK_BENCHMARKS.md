# Network benchmark report

## Sharded open training

The [local growth trial](evidence/open-prefix-v1/growth.json) expanded from 10 to 15 Holochain conductors on one Linux laptop. The first generation incorporated four updates and the second incorporated nine. Five fresh trainers inherited 497,885 artifact bytes in total. V2 assigned three learners each to Alice, McGuffey and Aesop. All nine trainer intervals intersected for 215.36 ms. All nine learners and four reviewers installed the same approved V2.

| Generation | Accepted / assigned | Work reviews by reviewer | Shared interval for all trainers | At least two groups training | Approved positions | Reading / knowledge loss after |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| V1 | 4 / 4 | 2, 3, 1, 2 | 394.16 ms | 1.120 s | 12,288 | 5.547123 / 5.556467 |
| V2 | 9 / 9 | 5, 3, 5, 5 | 215.36 ms | 1.349 s | 27,648 | 5.520459 / 5.532148 |

The study started at 5.571143 / 5.577799. The 156 optimizer steps covered 39,936 positions in 1,831.912 seconds from sandbox startup through the measurement period, or **78,481 approved positions per hour**. The second round included five staggered conductor launches. First-to-last installation among learners took 41.02 s for V1 and 38.20 s for V2. The [offline audit](evidence/open-prefix-v1/growth-audit.json) reproduced each update's loss pair, both aggregate loss pairs and all checkpoint tensors. This trial and the hosted one used different machines under different loads. The rates cannot establish a causal speedup.

The [hosted growth trial](evidence/open-prefix-v1/hosted-growth.json) on Linux at `8019481` grew from four to six approved updates and from four to six overlapping trainers on the same host. Two new cells received 199,154 V1 artifact bytes in total. V1 and V2 recorded overlapping work in at least two groups for 0.157 and 0.282 seconds respectively. All six trainers recorded Stop. The two generations processed 30,720 approved positions in 922.941 seconds including startup, admission and shutdown waits, or **119,826 approved positions per hour**. Provisioning new cells, discovery, lead times and evaluation dominate this small model. This experiment measured cohort growth inside one lineage. A controlled speed comparison still requires equal workloads and comparable devices.

The [acceptance report](OPEN_TRAINING.md) also covers the [first native prefix](evidence/open-prefix-v1/native.json) with four accepted CPU lessons in four groups on a ten-conductor Linux host. The [continuous Linux trial](evidence/open-prefix-v1/continuous.json) reached V2, with three then four overlapping trainers and four logged Stops. The [offline experiment](evidence/open-prefix-v1/offline-cpu-65.json) incorporated 65 local updates on two training processes and checked all 15 tensors against a flat reference. The [streaming stress test](tests/test_open_schedule.py) processed 10,240 signed synthetic offers without network transfers or learning. These populations cannot be added or used to infer a speedup. The paired runs below used the earlier single-window charter.

## Measured schema 5 training on Linux

[Signed evidence](evidence/parallel-v1/trial.json) and [computed metrics](evidence/parallel-v1/metrics.json) come from one AlmaLinux 10.3 x86_64 laptop reporting an i7-7500U and 15.26 GiB usable RAM. The experiment ran a compact, randomly initialized, one-layer CPU decoder, 128-position context and 12 steps of two windows per update. It used the original synchronization hApp, private loopback Kitsune bootstrap and relay, Holochain 0.7.2, independent signing keys and separately running conductors. The same host also ran other development checks. These are elapsed times under contention. See [the acceptance report](PARALLEL_REPORT.md) for revisions and the [reproduction procedure](PARALLEL_TRAINING.md#reproduce-the-local-checks).

| Generation | Authorized | Incorporated | Work groups | Peak overlapping trainers / groups | Combination levels | Final signatures observed | Approved positions | Round span, s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 9 | 9 | 3, 3, 3 | 8 / 3 | 1 | 4 | 27,648 | 455.86 |
| V2 | 9 | 8 | 3, 3, 2 | 6 / 3 | 1 | 3 | 24,576 | 238.00 |
| V3 | 10 | 10 | 3, 3, 2, 2 | 9 / 4 | 2 | 3 | 30,720 | 160.37 |

Intervals begin at the first completed optimizer step and end at the last. They share one host monotonic clock. The three durations with at least two groups training were 1.238, 2.346 and 2.636 seconds. Nine overlapping processes on a four-thread CPU involve time sharing. The observation establishes concurrency, with no inference about nine simultaneously executing CPU cores. The tenth trainer joined only for V3. Each of the 27 admitted updates had a distinct author within its generation. There were ten unique trainers across the experiment.

| Generation | Allocation, s | Approval from round entry, s | Approval to install, s | Mailbox reads / writes through install | Received payload bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 60.68 / 203.29 | 427.79 / 448.51 | 3.32 / 8.34 | 5,751 / 33 | 4,942,217 |
| V2 | 20.67 / 39.71 | 209.78 / 229.25 | 3.21 / 8.66 | 2,618 / 34 | 4,683,041 |
| V3 | 29.45 / 49.22 | 122.42 / 136.78 | 5.93 / 22.53 | 1,514 / 41 | 6,428,611 |

Timing cells give median and P95 across 14, 14 and 15 process observations. Nearest-rank P99 equals P95 at those sample sizes. The observer made its own post-approval flat comparison before installing. The elapsed spans overlap across actors and generations. Across all rounds 82,944 input positions took 835.48 seconds from first round entry to final installation, or 357,396 positions per hour. Including the sandbox setup and the operator hold, 1,671.72 seconds yields 58.14 approved updates and 178,618 positions per hour.

All work and combination nodes had two independent reconstructions. The four reviewers performed 8, 8 and 14 node computations, plus independent final checks. On V1 one reviewer temporarily observed only one of two signatures while another already observed both. Waiting for the missing view recovered without a second election. The first large trial's native logs also showed SQLite lock contention and transient Iroh connection timeouts. Neither observation isolates a single cause. Total observed mailbox volume was 9,989 reads, 123 writes and 278,336 published bytes including installation acknowledgements. These count application operations only. They exclude profile queries, zome-internal reads, gossip, headers, native relay traffic and failed transfer bytes.

Each trainer received 199,154–298,731 artifact bytes and made 223–671 mailbox reads. Each reviewer received 2,321,064–3,095,712 bytes and made 776–797 reads. The reference observer received 2,332,584 bytes. Total artifact bytes were 16,053,869. Peak sampled training-process RSS was 282.96 MiB. Mean last-step CPU samples were 35.75%, 21.36% and 20.08% of one core. Forked workers share some memory. These are samples, not peak host resource usage. Full disk growth, native wire volume, continuous queue depths and per-stage CPU time remain unmeasured.

V2 deliberately stopped one worker after one of twelve optimizer steps. Seven originals completed, then the standby took the unchanged work ID and published 8.75 seconds after the 120-second lease expired. The abandoned step was wasted. The eight incorporated IDs were unique. One previous worker had two accepted updates, eight had three each and the newcomer had one. There were no duplicate incorporations or rejected published leaves in the verified report. These figures cannot measure the rejection rate of unobserved offers or long-term scheduling fairness.

## Comparing cohorts

The [smaller trial](evidence/parallel-v1/control-four.json) and its [verified measurements](evidence/parallel-v1/control-metrics.json) provide a second observation on the same laptop. The initial populations of 10 and 15 conductors grew by one. Both networks used the same random initialization, public sources, per-update budget, reviewer structure, deliberate single interruption, lease duration and numerical thresholds. Each started with fresh disposable identities. The smaller run used the embedded participant path at `6213f36` after setup began at `3747c9f`. Optional standalone entry point work was in progress in this checkout. Only the larger run included a manual hold during setup. The smaller launcher ran at reduced CPU priority with `nice -n 10`.

| Observed measurement | Four then five trainers | Nine then ten trainers |
| --- | ---: | ---: |
| Peak experiment conductors | 11 | 16 |
| Approved updates by generation | 4, 3, 5 | 9, 8, 10 |
| Overlapping workers by generation | 2, 1, 4 | 8, 6, 9 |
| Overlapping groups by generation | 1, 1, 2 | 3, 3, 4 |
| Approved input positions | 36,864 | 82,944 |
| Setup through completion, s | 1,316.43 | 1,671.72 |
| First round entry through last installation, s | 850.07 | 835.48 |
| Approved updates/h during rounds | 50.82 | 116.34 |
| Approved positions/h during rounds | 156,117 | 357,396 |
| Approved updates/h including setup | 32.82 | 58.14 |
| Approved positions/h including setup | 100,811 | 178,618 |
| Expiry to replacement publication, s | 6.19 | 8.75 |
| Mailbox reads per approved update | 597.9 | 370.0 |
| Artifact bytes received per approved update | 660,923 | 594,588 |
| Reported durable stops | 5 | 10 |

During the rounds the larger cohort delivered **2.29 times** the approved positions per hour. Including setup the ratio was **1.77**. In the smaller run, V1 and V2 took 476.33 and 458.89 seconds with delayed views and SQLite lock messages. In V2 the original workers had no measured optimizer overlap. In V3 two groups overlapped for 0.753 s. All ten reporting actors installed identical V3 weights. Both final losses, 5.492930 and 5.506431, were below their initial values. No stage changed.

These are individual measurements under different contention and propagation conditions. Adding processes on the same four hardware threads added no physical compute. Training work per generation changed with the cohort. There was no randomized order, replication, fixed-work strong-scaling study or independent-host weak-scaling study. The rate ratios describe the two completed trials only. Hosted runs with a different machine, policy pin or startup profile are separate observations. Failed attempts must remain visible alongside successful runs.

Recheck the smaller run against its operator's original digest.

```sh
python scripts/ci/verify_parallel.py evidence/parallel-v1/control-four.json \
  --pin sha256:58ea20d5204238888335f01ca2271207450d5246cbb602129e9828f37e0a79ca
```

## Native platform rehearsals

The [recovery revision workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49870307393) ran on `7623cac` with Python 3.12, CPU Torch, Holochain 0.7.2 and a private native Kitsune network on each host. Each independently began with four workers, four reviewers and two original authorities. A standalone fifth worker entered with an empty registry, verified the original pin and dual endorsement, inherited V2 and contributed to V3. Both ran the same per-update budget and test consent procedure. Both replayed the original Linux evidence, then independently verified their new lineage against the operator’s original policy digest.

| Measurement | [Ubuntu 24.04 x86_64](evidence/parallel-v1/hosted-recovery-linux.json) | [macOS 15 Apple Silicon](evidence/parallel-v1/hosted-recovery-macos.json) |
| --- | ---: | ---: |
| Conductors / measured actors at V3 | 11 / 10 | 11 / 10 |
| Total time, s | 601.51 | 947.35 |
| Round entry through final install, s | 424.29 | 604.66 |
| Approved updates by generation | 4, 3, 5 | 4, 3, 5 |
| Approved input positions | 36,864 | 36,864 |
| Approved positions/h during rounds | 312,785 | 219,481 |
| Peak workers by generation | 1, 2, 5 | 4, 1, 3 |
| Peak groups by generation | 1, 1, 2 | 2, 1, 2 |
| Final certificates, signatures observed | 4, 4, 4 | 3, 3, 3 |
| Expiry to replacement publication, s | 4.69 | 32.32 |
| Inherited V2 artifact bytes | 99,577 | 99,573 |
| Confirmed Stop states | 5 | 5 |

The Linux V3 weight digest was `sha256:efb6c90f7ca444f1f75fba648504136926a7a20269f2320a0a5c55110c90b0ad`. The macOS V3 digest was `sha256:2b7005cd303c9dc6c66e05c4ec7be3ddb2857a46383322d3c809fe57e8940480`. These hosts used different keys, schedules, policy pins and networks. Both converged internally. This comparison measures neither cross-host consensus nor the speed of one operating system relative to the other. See the [complete accounting](PARALLEL_REPORT.md#native-checks) for earlier failures and the shared historical workflow.

## Parallel training with finite review capacity · synthetic

[Paired event results](evidence/parallel-v1/simulation.json) cover 9 offered populations, 3 independent disconnection probabilities and 3 policies. These **81 simulations** generated zero real model updates and contacted no services. Run the scripts from the activated environment with fresh output paths.

```sh
python scripts/ci/parallel_benchmark.py work/new-parallel.json
python scripts/ci/lease_benchmark.py work/new-leases.json
python -m pytest -q tests/test_parallel_benchmark.py tests/test_scheduling.py
```

The simulator took 16.239 seconds wall time and 6.089 CPU seconds on the shared Linux host. The process peaked at 165.07 MiB. These are costs of the harness. All other numbers in this section are synthetic outcomes or input calibration measurements. The [lease rehearsal](WORKLOAD_BALANCING.md#rehearsal-with-heterogeneous-workers) separately runs the actual scheduler on 64 synthetic devices over 128 windows at each dropout rate.

### Paired results and bottlenecks

The fixed seed pairs identical device speed, connectivity, timing and validity draws. The historical comparison models the two original reviewers, eight slots, a 120-second window and a global directory guard. It starts with already authorized workers and three other profiles. At 10,000 workers or more the guard rejects that directory. The two experimental conditions both model finite review capacity. Late admission lets everyone compute and offer before filtering. The early condition reserves bounded review slots before training and uses available standbys. It closes the window with explicit exclusions for uncovered slots.

At 10% disconnection the model produced the following one-window estimates. An inclusion means the simulator accepted a synthetic task. Rates divide that count by modeled time to finality and exclude initial enrollment and checkpoint catch-up. They do not predict sustained network performance.

| Offered workers | Legacy inclusions | Reviewers | Early inclusions | Successful takeovers | Finality, s | Early inclusions/h | Wasted CPU s, late → early |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 8 | 4 | 6 | 0 | 55.0 | 392 | 3.7 → 3.7 |
| 16 | 7 | 4 | 15 | 0 | 120.1 | 450 | 0.9 → 0.9 |
| 32 | 7 | 4 | 23 | 5 | 116.3 | 712 | 5.1 → 3.6 |
| 64 | 8 | 8 | 48 | 4 | 104.3 | 1,657 | 17.0 → 2.2 |
| 100 | 8 | 14 | 81 | 14 | 183.8 | 1,587 | 12.6 → 12.6 |
| 1,000 | 7 | 126 | 745 | 120 | 194.3 | 13,800 | 237.5 → 70.0 |
| 10,000 | Guard | 128 | 747 | 119 | 196.8 | 13,662 | 11,398.6 → 116.8 |
| 100,000 | Guard | 128 | 756 | 133 | 208.0 | 13,085 | 119,295.4 → 96.2 |
| 1,000,000 | Guard | 128 | 744 | 107 | 189.2 | 14,154 | 1,197,942.8 → 90.7 |

Useful synthetic work rose with the modeled reviewer pool, then flattened around 1,000 offered workers. Doubling demand does not double useful output. At one million offers the 128 reviewers have 768 aggregate pending training slots under the assumed queue budget. A single early window at 10% loss leaves 899,070 online workers idle. Its one-window Jain index across online binary inclusions is only 0.0008268. Deferral reduces wasted computation, but cannot provide fair sustained participation without repeated age-based rotation and more review capacity. At 30% and 50% loss the same population filled 733 and 717 slots after filtering, with 243 and 380 successful takeovers. This assumes a substantial waiting pool. The smaller [64-worker trace](evidence/parallel-v1/leases.json) shows what happens when standbys run out.

At 10% loss and one million offers, the largest modeled tree had 256 groups, six combination levels, 132 intermediate operations and ten provider retries. The synthetic review jobs consumed 8,620 reviewer CPU seconds in aggregate. The model charged 308,482,048 bytes for tensor delivery and estimated 4,940 bytes per offered worker including control messages. Individual reviewers and admitted workers bear much higher costs than that average. Excluding training before admission also sometimes *reduced* throughput. At 100 offers and 10% loss, late and early admission both delivered 81 inclusions, but early admission waited longer for reassignment. The simulator tests weak scaling with a changing reviewer pool, then saturation with a fixed one. It does not isolate strong scaling on a fixed amount of genuine training.

### Calibration and limits

- **Enrollment** is a separate cold burst. The model samples the nine [measured grant intervals](evidence/growth-v1/nine-grants.json) from 16.62 to 24.91 seconds as conservative service-time proxies. Up to 16 pools of four issuers serve one applicant at a time per pool with 64 pending, deferring additional requests. Three endorsements are required. A 10% outage adds 60 seconds to one issuer. The next applicant waits for all four to be free. At a million requests, the modeled median, P95 and P99 grant delays were about 10.4, 19.7 and 20.6 days. The result exposes queueing risk. The source drill used a single issuer and did not measure this hypothetical pool topology.
- **Discovery and training** approximate one 16-way hash route with a 16-row bucket, an exponential delay, 150 ms per depth and a 5-second retry for 2% missing records. The CPU samples use [four observed compact step durations](evidence/growth-v1/metrics.json) between 0.051 and 0.258 seconds. Each modeled worker trains 12 steps of two 128-position windows. The 100,352-byte checkpoint and three observed transfer times of 0.581–0.738 seconds proxy one delta. Device speeds multiply transfer rates by 0.25, 1 or 2. Four percent see a 60-second partition and 3% an extra 30-second interruption. A 15-second primary lease and 300 ms handover delay limit the experimental attempts. Workers that disconnect in this model disappear before spending CPU. The separate lease rehearsal includes mid-task losses.
- **Review and reduction** use a two-person work panel, one job at a time per reviewer, a per-window budget of four groups per reviewer pair and a pool of 4–128 reviewers, roughly one per eight workers until saturation. Individual panels can have skewed queues. Jobs run in arrival order subject to reviewer availability and child completion. A temporary outage delays 10% of reviewers for 30 seconds. Each independent review costs 5.495 seconds, estimated from the [prior nine serial reviews](evidence/growth-v1/reviews.json) on a different and larger model. Each group adds 200 ms. Each fanout-three merge costs 200 ms per child and fetches two copies of each double-precision child sum. A 5% provider failure adds 15 seconds. The final panel waits for three of four results. One percent of selected offers fail a synthetic gate and 0.5% are duplicates. A surviving aggregate with two or more valid inputs passes the modeled final quality gate by assumption. Only real evaluations can establish educational retention.
- **Accounting** counts charged control records at 1 KiB each and excludes gossip amplification, relay framing, retries beyond the stated delays, journal growth, checkpoint fanout, host contention and adversarial behavior. Storage per replica reports three retained checkpoint payloads only. The reported percentiles are P50, P95 and P99 within one seeded synthetic run. Queue, latency, throughput, dropout, delay and hardware measurements on independent machines remain necessary. The current native lab uses one bounded allocation page. These simulations extrapolate to many pages. They do not execute the distributed Holochain protocol or authorize a production transition.

## Historical schema 4 baseline

## What the tests measure

Run `python scripts/ci/scale_benchmark.py work/new-scale.json` in the activated environment. Use a fresh output name. The harness makes no network requests and starts no conductor. The [machine-readable results](evidence/growth-v1/scale.json) include wall time, process CPU, peak RSS, the signed replay and 18 population scenarios. The run shared one Linux laptop with other experiments. Timings are observations from one run, not throughput guarantees.

### Synthetic signed V10,000

Two disposable Ed25519 validators signed each of 10,000 synthetic successors under a jointly endorsed schema 4 policy. The fixture reuses a weight digest and fixed loss measurements. No weights were trained. Cold replay checks signatures, continuity, gate structure and cursors. The simulated DHT returns empty pages, so these are local verification timings and requested indexes. They exclude transport, real vote decoding and checkpoint installation.

| Pass | Parent indexes | Page calls | Seconds |
| --- | ---: | ---: | ---: |
| Initial full verification | 10,001 | 834 | 44.27 |
| Same process, unchanged certificates | 25 | 3 | 5.44 |

Building the signed history took 40.38 s. The serialized rows occupied 44,981,550 bytes. Projecting that average gives roughly 450 MB at 100,000 and 4.50 GB at one million. Those depths were **not** signed or replayed. File parsing, hashing, active registry rewrites, journal growth and cold verification remain linear. A restart loses the acceleration. A cached pass rotates twelve older checks per poll, so discovery of newly visible historical conflicts can be delayed. No unsigned DHT checkpoint bypasses genesis verification.

### Synthetic population demand

The fixed random seed produces a one-window load model, in chunks of at most 10,000 rows. It includes 10%, 30% and 50% independent disconnections, three CPU times and three transfer rates, random delay, some 60 s partitions, a 30 s source interruption, invalid and duplicate offers and a hypothetical 120 s deadline. It assumes 20 MiB per successful offered delta, 80 chunk messages, six metadata messages and 2 KiB of metadata per online participant. Projected validation assumes one second per reviewer per offer. This deliberately exposes demand before gating. It does not execute Holochain, model validation, actual sampling, enrollment or optimization.

| Population | Eligible offers at 10% loss | Over eight slots | Stale | First modeled constraint |
| ---: | ---: | ---: | ---: | --- |
| 10 | 8 | 0 | 1 | Availability and deadline |
| 100 | 83 | 75 | 3 | Collection capacity |
| 1,000 | 832 | 824 | 44 | Collection capacity |
| 10,000 | 8,442 | 8,434 | 404 | Collection capacity |
| 100,000 | 84,858 | 84,850 | 3,881 | Collection capacity |
| 1,000,000 | 848,781 | 848,773 | 38,564 | Collection capacity |

At one million the model offers 17.80 TB at 10% loss. At 50% loss it produces 471,326 offers. The fairness index measures uniform random lane demand. The reported percentiles describe independent on-time completions, excluding queueing. The signed-history and simulation process together took 92.50 s wall time, 55.95 s CPU and 282.30 MiB peak RSS.

The first practical change should be admission **before** expensive transfers using sharded, signed collection windows. The real profile read is still global and refuses over 10,000 records. The eight slots and fixed voting pair remain decisive constraints. DHT read/write volume on real networks, queueing under churn, post-failure recovery distributions, long-running storage, provider saturation and actual multi-host committee throughput still require controlled instrumentation.

## Real trial measurements

The [six-conductor trial](evidence/growth-v1/training.json) used five educational peers and one separate registrar. Three workers started via the local dashboard. V1 converged 178.21 seconds after the last start, V2 followed 136.15 seconds later. V3 took a further 384.77 seconds including a validator service interruption and late admission. The late worker took 96.29 seconds from binding to its dashboard start, then 36.01 seconds to publish. The second late peer took 85.16 seconds from binding to convergence. These intervals include setup, polling, Holochain discovery and verification.

[Final local counters](evidence/growth-v1/metrics.json) recorded 100,352 bytes each for three V3 installations, taking 0.738, 0.581 and 0.596 seconds. The latter corresponds to about 164 KiB/s of checkpoint payload. Transfer time covers the receiver's timed download and verification loop. These figures exclude DHT traffic, protocol overhead and earlier downloads. They cannot establish aggregate bandwidth. The two validators activated locally. Last observed training times varied from 0.051 to 0.258 seconds per step on this shared host.

## Lesson distribution after dropout

The paired simulation uses the second trial's charter, 32 synthetic workers, 24 streams and 128 modeled windows of eight distinct worker offers. Fixed worker sizes are 4, 12 or 24 input windows. The same worker choices, synthetic parent labels and random dropout draws are used in each pair. The baseline uses the first hash choice. The second condition calls the actual two-choice selector. Both apply the production maximum-offset rule when simultaneous assignments overlap. There is no model training, validation or network traffic in this simulation.

| Dropout | Jain fairness, first → two | Overlapping windows, first → two | Median rounds to revisit, first → two | Different worker on revisit, two choices | Still waiting at end |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 0.9730 → 0.9994 | 1,160 → 1,372 | 3 → 2 | 63 of 65 | 1 |
| 30% | 0.9649 → 0.9982 | 752 → 856 | 3 → 3 | 165 of 167 | 4 |
| 50% | 0.9377 → 0.9966 | 428 → 488 | 5 → 4 | 209 of 212 | 10 |

Fairness is computed across final stream offsets. A stall begins if every offer on a stream is lost. Repeated losses on that stream count once until it advances. A revisit records the first subsequent completion, using the first listed worker to break ties. The lower median excludes censored stalls. The two-choice scheme balanced stream progress more evenly and increased redundant work in all three pairs. No worker owns an abandoned offset, so a later participant can advance it. The experiment demonstrates neither guaranteed reassignment nor unique text coverage.

Reproduce the paired results with `python scripts/ci/verify_growth.py`. After a new isolated training run, use `python scripts/ci/growth_metrics.py --root work/new-enrollment --output work/new-counters.json` to capture its last local counters and paired simulations. Changing the policy changes the lane hashes.

## Admission measurements

In the [nine-grant experiment](evidence/growth-v1/nine-grants.json), two original validators and one non-voting registrar remained online while nine additional conductors joined sequentially. Every new participant independently discovered the same authorized charter and signed a request. The issuer saw twelve distinct valid profiles at 912.52 seconds. All twelve conductor processes remained alive. The final applicant also verified a nonrenewal notice at 926.58 seconds, after which the test shut down.

For nine samples, median registration-to-policy time was 1.39 seconds. Registration-to-grant ranged from 23.33 to 40.23 seconds. Application-publication-to-grant ranged from 16.62 to 24.91 seconds with a 20.85-second median. The elapsed time from first registration to final proof was 637.57 seconds, including sequential sandbox startup. This measures the test harness and network conditions on one shared CPU host. Nine observations cannot establish steady-state issuance throughput or reliable tail latencies. A separate [turnover attempt](SCALABILITY.md#failure-observed-during-admission) interrupted at the sixth registration. The successful run kept applicants connected, so the two results do not isolate the effect of the retry change.
