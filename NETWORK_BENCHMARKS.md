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
