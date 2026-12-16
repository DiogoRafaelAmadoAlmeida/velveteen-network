# Network benchmark report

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
