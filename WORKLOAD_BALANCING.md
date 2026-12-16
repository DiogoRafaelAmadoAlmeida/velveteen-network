# Assignment leases and workload balancing

## Applying the budget to the open learner

The [open learner](src/velveteen/open_training.py) checks consent and local temperature before publishing. It sizes the next offer using the last measured seconds per step and three quarters of the shorter of the local training timeout and the assignment lease. The configured local step limit remains an upper bound. Without timing history it starts at that limit. The saved per-parent decision survives a split, retry or restart. The optimizer still checks the local memory, storage, temperature and time budgets. This is separate from the richer offline capacity estimator below.

An unavailable worker on this path can leave a signed hole. The next viable generation reserves the unadvanced portion of the lane again. This requires another approved parent and available capacity. The reserve-based, same-generation takeover below was demonstrated in the earlier single-window protocol. The new path does not yet guarantee it. See [the acceptance table](OPEN_TRAINING.md#acceptance-report).

## Eligibility and privacy

A worker first verifies the exact approved parent and a current contribution grant. The [scheduler](src/velveteen/scheduling.py) accepts a local resource budget and returns zero for a stopped, busy, overheated, offline or insufficiently provisioned worker. The caller supplies the measured step duration under its configured CPU allowance, recent availability, model size, memory, storage, bandwidth and time budget. Reserve 20% for jitter, two payload transfers, at least three payloads of storage and the configured tensor working set. Limit the result to the participant's step cap. These are conservative estimates. The existing learner checks actual budgets and cancellation while training.

Only an integer offer, signed membership evidence and parent binding need to travel through Holochain. The experimental sharded offer helper excludes machine specifications, raw temperature readings, browsing history and other telemetry. A higher offer grants no voting rights or extra weight. Each eligible identity can contribute once per approved parent. Approved updates are weighted equally.

The isolated native drill uses fixed 12-step offers and one issuer to make concurrent execution comparable. The private sizing function, signed sharded availability API, adaptive waiting ages and lease extensions are independently tested. These helpers are not a deployed automatic production service.

## Handover and safety

- An authorized [window](PARALLEL_TRAINING.md) freezes ownership, curriculum range and initial expiry. Live observation uses an interval including the start and excluding the deadline. The receiving committee checks the signed assignment and its own time. A claimant's timestamp alone cannot establish timely arrival.
- A holder can receive one certified extension of the original duration before expiry. A local extension proposal alone is ineffective. The fixed-height experiment uses one replacement vote and no renewal. A different deployment must allocate distinct journal slots for each revision and verify the preceding signed window before authorizing a renewal.
- A deterministic replay takes a certified set of timely completions and available, enrolled standbys. Expired incomplete tasks are processed in deadline order, then by decreasing size and stable task ID. Each goes to the smallest sufficient available budget, breaking ties by the signed ranking. Nobody can take a second slot. Earlier independent submissions retain their original provenance.
- Handover preserves the assignment ID, offsets, reader, dimensions and group slot. The next owner gets a fresh deadline and incremented attempt. An old holder reconnecting after takeover cannot complete or claim that slot again. The final window revision must be frozen before signing reduction certificates. Mixing summaries from conflicting assignments fails.
- If a slow worker and its replacement both execute, only the current holder can be included. Input accounting and cursor advancement use certified inclusions. Missing ranges remain available for later work. Only certified results update waiting ages. Operators must retain the signed scheduling evidence when rebuilding local caches.
- An unavailable coordinator can be replaced as a reader of the same authenticated schedule. It cannot change the approved window or create another finalization panel. A partition that prevents the required committee from agreeing suspends the decision. No deadline independently grants approval.

An earlier voter retry after the deadline could attempt to sign an empty receipt set. Its existing journal rejected the conflicting vote even if a valid certificate subsequently became available. The [handover reader](src/velveteen/parallel_window.py) now treats a late voter as a reader only. A signer must have completed at least one full scan during the lease. A scan that first returns after expiry cannot authorize a replacement. A missing quorum waits until the local timeout, with the original journal intact. A receipt records an authorized manifest digest. Later payload verification remains mandatory. A timely claim whose payload disappears can still block the generation.

The [signed handover tests](tests/test_parallel_handover.py) exercise a lost reply, duplicate observations, delayed first reads, inconsistent decisions, changed receipt hashes, replay, stale assignment owners and missing quorum. The clock and Holochain views are scripted. Genuine expiry-to-replacement publication times on Linux were 8.75 s and 6.19 s in the [two accepted trials](NETWORK_BENCHMARKS.md#comparing-cohorts). Those trials predate the late-reader fix.

### Conditional liveness

Within a window, an abandoned assignment is reallocated on the next certified handover if the handover quorum remains available, its members observe the same deadlines and completions, and enough **distinct**, connected, authorized standbys can each run the fixed workload. A certified transition must propagate and the replacement must remain eligible through its own deadline. Under these assumptions the deterministic matching loop handles every expired task for which the remaining standby pool has sufficient capacity. Matching by smallest adequate capacity preserves larger standbys. An entire lost group can be replaced in one decision.

When capacity or agreement is missing, unfilled work can be excluded or the window can stall. A later parent may reoffer uncovered curriculum material, never stale gradients or a previous work ID. With stable eligibility, a positive admission rate and bounded waiting cohorts, ordering by waiting age prioritizes long-deferred offers. Continuous churn, priority manipulation, correlated network failure and unreliable availability invalidate any unconditional fairness or liveness claim. Long-term scheduling across independently administered prefixes remains experimental.

## Rehearsal with heterogeneous workers

Run the following offline from the project root using a fresh output path.

```sh
python scripts/ci/lease_benchmark.py work/new-lease-traces.json
python -m pytest -q tests/test_scheduling.py tests/test_parallel_benchmark.py
```

[Six traces](evidence/parallel-v1/leases.json) used the actual assignment, capacity, claim and replacement functions with **simulated** availability and completion times. Each pair uses the same seed and per-identity traces for 64 identities over 128 synthetic parents, 16 reserves, 8-second leases, 1–3 seconds of signaling delay, three capacity tiers, 2% heat-related deferral and an 8% chance of fourfold slowdown. The comparison combines standby takeover with waiting-age rotation, so it cannot isolate either effect. Both arms issued 5,984 primary assignments. The complete run took 19.397 seconds on a shared Linux host.

| Disconnection probability | Completion without → with handover | Completed by replacements | Longest missed streak, windows | Jain index of completed tasks | Wasted CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 86.53% → 99.50% | 772 | 9 → 5 | 0.99346 → 0.99605 | 3,640 → 4,022 |
| 30% | 67.76% → 90.31% | 1,341 | 14 → 7 | 0.98990 → 0.99340 | 4,551 → 5,149 |
| 50% | 49.16% → 65.22% | 988 | 18 → 12 | 0.98282 → 0.98663 | 5,351 → 5,939 |

Median time from original assignment to reassignment was 10 seconds, with P95 and P99 at 11 seconds, determined by the imposed lease and delay. The 10%, 30% and 50% runs respectively recorded 196, 121 and 41 successful takeovers of tasks whose original worker also ran late. No task was counted twice. Takeovers improved completion and increased wasted CPU seconds. At 50% disconnection most unfilled positions had no available spare. The harness neither ran Holochain nor issued real approvals. Its findings cannot establish physical device behavior, educational quality or sustained throughput.
