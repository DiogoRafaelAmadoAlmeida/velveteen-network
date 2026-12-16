# Parallel educational work on an approved parent

This is an isolated schema 5 experiment. The default learner and schema 1–4 verification remain in force on earlier networks. Only a dual-authorized [committee transition](PROTOCOL_TRANSITIONS.md) can authorize a different approval rule. Training, publication, inclusion and activation are separate events.

## From an offer to a lesson

1. A consenting participant first verifies its active parent, policy and current membership. The experimental Holochain availability index in [scheduling.py](src/velveteen/scheduling.py) accepts a signed offer of 1–100 local steps bound to that exact parent and membership proof. The reader checks the Holochain author against the current keyed profile. It reads a single [bounded discovery page](SHARDED_DISCOVERY.md) at a time. An incomplete page remains pending. Missing rows can reappear in a later scan.
2. Freeze one authorized collection window per identity prefix and parent. Its specification includes the participant step budgets, start and lease duration, batch size, group width, permitted reserves, prior waiting ages, parent and generation, and the previous 24 approved cursors. The window digest commits to this specification. Any participant can reconstruct the same groups and work IDs without receiving training data. An offer, local clock or unconfirmed view of the DHT cannot finalize a window.
3. For each page the scheduler sorts by descending certified waiting age, then by a hash of the domain, parent, generation and identity. The final positions become standby workers if configured. With N selected workers and group width B, a page divides them into ceiling(N/B) groups. It deals ranked identities across these groups in turn. Sizes differ by at most one. A new approved parent permits split, merge and rotation without moving an unfinished update onto incompatible weights.
4. The scheduler assigns each slot the next contiguous range on the least advanced reader lane, breaking ties by a parent-specific digest. Each slot spans steps times batch size context windows. A window hash, group and slot give a stable assignment ID. The owner and attempt number bind the training manifest. A valid replacement retains the exact reader, offsets and work ID. See [lease handling](WORKLOAD_BALANCING.md).
5. The existing learner uses the approved Alice, McGuffey or Aesop split, lesson catalog and chat tokenizer. Training provenance includes the current assignment and membership proof. Validators reconstruct it and check the training dimensions, parent, tokenizer, input count and dataset hash. The existing individual numerical gates, aggregate holdouts, signed baseline, retention and seven-stage promotion tests remain mandatory. No training data or model tensors enter the DHT.
6. Only a certified root can change the active checkpoint. Each new parent invalidates outstanding claims against the prior one. Stop preserves consent state across restarts. An assignment alone cannot start a stopped learner.

## Bounded work and collection policy

The scheduling page admits at most 64 candidate identities, including reserves. Overflow requires subdividing the *identity prefix*, never silently truncating the tail. Groups have a configurable width of 2–16. A final small group can contain a single identity. At least two distinct eligible contributors are required at the root. A group may report exclusions and an empty sum. Group and intermediate certificates are evidence for the reduction, with no independent activation authority.

The local multi-conductor harness in [parallel_window.py](src/velveteen/parallel_window.py) uses one issuer and a single control mailbox for up to 16 work offers, a group width of three and batch size two. It opens collection for the expected cohort, or for a time-bounded smaller cohort once the minimum and reserves are available. The issuer and selected allocation reviewers verify work offers through Holochain. This lab path does not yet orchestrate arbitrary numbers of sharded windows. The separate sharded offer API and multi-page arithmetic are covered by isolated tests. Native end-to-end testing across many independently admitted pages remains necessary.

Workers can train after their own schedule is available. The model uses a common parent and a collection cutoff. It does not rebase delayed gradients. A certified generation can exclude unaccepted work and late workers can offer again against the next parent. Unavailable voters, mismatched views or insufficient valid results can still halt a particular window. The experiment has no always-available global scheduler or asynchronous finality guarantee.

## Curriculum continuity without a roster in the root

Readers retain eight lanes each. A lane can have many independent assignments with different offsets. The numbers refer to virtual windows. Cycling through finite material can repeat text. The 24 cursors summarize coverage and do not limit the number of learners. At the historical schema 3 boundary, per-participant offsets remain in the signed history and cannot be reinterpreted as lane offsets.

For each active lane, a committee reports its reserved start, reserved end and longest contiguous accepted prefix. A merger requires adjacent group ranges on the same schedule, or complete, strictly ordered disjoint prefix pages. Across pages the caller supplies the cumulative reservations of earlier prefixes as a 24-element offset vector. Each merger checks continuity of the allocated ranges. If a middle task is missing, later approved work still counts as training, but the frontier stops at that gap. The next generation can replay material after that gap. Promotion clears the current stage's offsets. The root needs at most 24 lane triples, total windows, total contributors and control digests for progression. The committees retain individual provenance.

A signed count alone cannot show correct computation. [Independent reducers](HIERARCHICAL_AGGREGATION.md) must check the actual tensors, membership, assignment history, quality results and ordered children before signing. Prefix boundaries prevent crossing or reusing an identity in another branch. Proving omission of a hidden offer from an eventually consistent DHT remains impossible without an independent receipt or commitment.

## Reproduce the local checks

Run in the existing activated environment.

```sh
python -m pytest -q tests/test_scheduling.py tests/test_parallel_protocol.py tests/test_parallel_benchmark.py
```

The tests include a real signed CPU lesson after takeover, deterministic resizing, conflicting assignments, historical isolation, stale membership rejection, 51 synthetic work slots with an exclusion, adjacent summary merges and disjoint identity prefixes. These are local tests. See [measured evidence](GROWTH_REPORT.md) for native actors and [population benchmarks](NETWORK_BENCHMARKS.md) for separate simulations. Report simultaneous training only where recorded optimizer-step intervals actually overlap on a common monotonic clock.
