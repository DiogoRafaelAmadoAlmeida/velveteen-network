# Parallel educational work on an approved parent

## Selecting the protocol

For continuous training across a changing number of pages, see [open training](OPEN_TRAINING.md). The separately endorsed prefix protocol signs plans from leaves to root, verifies updates in independent groups and approves one cumulative successor. The 16-offer harness below and its reserve-based handover are a different experimental charter. Earlier signatures still replay under their original rules.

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

The local multi-conductor harness in [parallel_window.py](src/velveteen/parallel_window.py) uses one issuer and a single control mailbox for up to 16 work offers, a group width of three and batch size two. It opens collection for the expected cohort, or for a time-bounded smaller cohort once the minimum and reserves are available. The issuer and selected allocation reviewers verify work offers through Holochain. That single-window path keeps its original limits. The separately signed [open protocol](OPEN_TRAINING.md) orchestrates multiple certified pages over Holochain. Large-scale physical testing remains necessary.

Workers can train after their own schedule is available. The model uses a common parent and a collection cutoff. It does not rebase delayed gradients. A certified generation can exclude unaccepted work and late workers can offer again against the next parent. Unavailable voters, mismatched views or insufficient valid results can still halt a particular window. The experiment has no always-available global scheduler or asynchronous finality guarantee.

## Curriculum continuity without a roster in the root

Readers retain eight lanes each. A lane can have many independent assignments with different offsets. The numbers refer to virtual windows. Cycling through finite material can repeat text. The 24 cursors summarize coverage and do not limit the number of learners. At the historical schema 3 boundary, per-participant offsets remain in the signed history and cannot be reinterpreted as lane offsets.

For each active lane, a committee reports its reserved start, reserved end and longest contiguous accepted prefix. A merger requires adjacent group ranges on the same schedule, or complete, strictly ordered disjoint prefix pages. Across pages the caller supplies the cumulative reservations of earlier prefixes as a 24-element offset vector. Each merger checks continuity of the allocated ranges. If a middle task is missing, later approved work still counts as training, but the frontier stops at that gap. The next generation can replay material after that gap. Promotion clears the current stage's offsets. The root needs at most 24 lane triples, total windows, total contributors and control digests for progression. The committees retain individual provenance.

A signed count alone cannot show correct computation. [Independent reducers](HIERARCHICAL_AGGREGATION.md) must check the actual tensors, membership, assignment history, quality results and ordered children before signing. Prefix boundaries prevent crossing or reusing an identity in another branch. Proving omission of a hidden offer from an eventually consistent DHT remains impossible without an independent receipt or commitment.

## Reproduce the local checks

The manual [native rehearsal](.github/workflows/parallel-lab.yml) runs regression, independently replays the [signed trial](evidence/parallel-v1/trial.json), builds the locked local Kitsune service and runs a smaller private network on each selected runner. Each platform gets a different network and fresh keys. The only approved internet acquisition in training is one serial pass over the three pinned public readers per host. Only sanitized post-run measurements and public signed test evidence may be uploaded. An independent native run on each operating system cannot establish joint cross-platform schema 5 finality.

The private rehearsal requires the existing Python environment, pinned Holochain CLI and runtime, the installed JavaScript client, Rust and the [verified reader cache](INTERNET_EDUCATION.md#reproduce-the-offline-comparison). Set `ALICE` to the prepared Alice split and `READERS` to the directory containing the other two verified splits. Never use pilot identities or directories. Check that the selected ports are free. Use the same checkout in both terminals. The first command builds and starts the official Kitsune bootstrap service and embedded relay on loopback. Iroh adds its own relay path.

```sh
CARGO_PROFILE_DEV_DEBUG=0 cargo build --locked --jobs 2 \
  --manifest-path scripts/ci/local-kitsune/Cargo.toml --target-dir work/private-kitsune
work/private-kitsune/debug/local-kitsune 36598
```

In the second terminal choose a fresh ignored directory. Three rounds exercise the interrupted assignment and late arrival. A shorter one-round run uses the initial cohort only. The optional `--interactive` flag pauses after registration for operator diagnostics and again on exceptions. Use a smaller cohort on a resource-constrained host. The three-round rehearsal needs six original or reviewing conductors, the starting cohort and a late joiner. The single-page limit includes that joiner.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=2
export PYTHONPATH="$PWD/scripts/ci:$PWD/src"
python scripts/ci/run_parallel.py --root work/new-parallel-drill \
  --alice "${ALICE:?}" --readers "${READERS:?}" --port 28520 --bootstrap 36598 \
  --workers 9 --rounds 3
python scripts/ci/verify_parallel.py work/new-parallel-drill/result.json
```

After sandbox shutdown, stop the private bootstrap process in its terminal. The harness shares only immutable seed and public source fixtures, test settings and the public trust pin. It uses keyed profile checks for newly provisioned cells on the original synchronization hApp. A missing write acknowledgment requires exact signed readback. A separately supplied cell still needs the old directory check for prior author use. Each actor runs in its own process with its own local registry, credentials, transfer cache and control. The late worker gets no seed path. Post-run measurement collection is outside the protocol. Preserve the private work tree for diagnosis. Only reviewed public evidence from disposable identities belongs in version control.

With three rounds, pass `--late-mode standalone` to provision an empty late cell and exercise the separate joining command on this same machine. Its only inputs are installation settings, its local token and prepared public material. This form requests named test consent against the new participant's own dashboard. For a manually controlled participant on a second authorized computer, follow [the separate installation procedure](PHYSICAL_NETWORK_TESTING.md#additional-schema-5-acceptance). External mode has no access to the second device's telemetry and cannot establish exact overlap across clocks.

The offline verifier checks assignment history, grant and work signatures, ordered commitments, certified summaries, holdout values, activation, consistent models and measured overlap. Supply `--pin` with an independently obtained original policy digest to reject an unrelated self-consistent experiment. The operator records its local digest in `original-policy.sha256` before delegation. This is for offline replay only. The verifier cannot recompute the omitted tensors or authenticate a host's stopwatch. The reference observer separately executes the flat comparison after approval.

Run in the existing activated environment.

```sh
python -m pytest -q tests/test_scheduling.py tests/test_parallel_protocol.py tests/test_parallel_benchmark.py
```

The tests include a real signed CPU lesson after takeover, deterministic resizing, conflicting assignments, historical isolation, stale membership rejection, 51 synthetic work slots with an exclusion, adjacent summary merges and disjoint identity prefixes. These are local tests. See [measured evidence](GROWTH_REPORT.md) for native actors and [population benchmarks](NETWORK_BENCHMARKS.md) for separate simulations. Report simultaneous training only where recorded optimizer-step intervals actually overlap on a common monotonic clock.
