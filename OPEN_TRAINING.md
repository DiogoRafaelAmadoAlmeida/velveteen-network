# Open-ended simultaneous training

**Current development direction.** [Independent learning](README.md#learn-on-one-computer-and-add-peers) allows one computer to start and more to contribute through Holochain without an admission or approval role. Each device tests updates and merges for itself. The rest of this document preserves the earlier sharded experiment, its charter and measurements. Those results do not measure scaling of the independent learner.

**Experimental, opt-in and separate from the installed pilot.** A generation can now contain a tree of independently certified training groups. Adding contributors changes the signed data and tree shape. It requires no change to a population constant, source file, hApp or running network. The number of groups is discovered anew at each verified parent.

**Measured growth.** One running Holochain network went from four to nine overlapping CPU trainers. Five new identities joined after V1 and all nine updates were approved in V2. A separate hosted network went from four to six. Both results are single-host experiments. They demonstrate growth within an existing lineage. They do not establish sustainable throughput at arbitrary scale.

The original charter, its trust pin, the installed model and the user's consent stay in their own lineage. The [single-window experiment](PARALLEL_REPORT.md) and [earlier growth experiment](GROWTH_REPORT.md) remain reproducible under their original rules. There is no approved production migration. The acceptance table below distinguishes what executes today from what has only been simulated.

## One generation, from the participant's perspective

1. **Keep the same identity.** A new learner verifies the installation pin, two original enrollment endorsements and a separate dual-signed `OPEN_RULES` delegation. Its local key signs a binding to the Holochain author. It starts stopped. A signed local resume record refuses a changed pin, key or conductor. The long-running channel checks the profile periodically and renews it under the same key. An uncertain publication triggers observation of the original write.
2. **Inherit before training.** On consent, a late learner verifies signed successors from the founding policy. It requests a membership lease for the reached generation and fetches only the latest reachable approved weights. Verification includes the parent, quorum, model identity, architecture, tokenizer, curriculum, hashes and loss continuity. A partition can hide a later head. A missing provider delays installation. A local rollback cannot authorize a conflicting successor.
3. **Offer capacity.** An eligible learner publishes a signed step budget against this parent. Applications, author proofs and offers use keyed Holochain indexes. The trial requires three of four issuer signatures. The signed rate budget limits new decisions per period, including renewals. It does not impose a lifetime quota. The [admission guide](OPEN_ADMISSION.md) explains application vetting, duplicate records, missing targets and split races.
4. **Read one path.** A rotating proposer streams the offers in identity order. The first pass checks minimum available capacity. The second partitions prefixes until each leaf fits one group of up to three. Every child commits to its ordered range, reservation offsets and signed parent. A branch combines up to sixteen immediate children. Sparse depths cannot bypass review. Each pair of assigned reviewers independently verifies its leaf offers or its direct child certificates before signing. Independent siblings can receive votes before the parent waits. The learner follows just its certified path and verifies its assignment and exact grant. Late offers wait for a later parent.
5. **Do real work.** Participants can run concurrently over disjoint reservations from one approved model. A local resource or consent check can withhold work. The lab uses the pinned Alice, McGuffey and Aesop splits. Multiple contributors can cover successive windows of one lane. The 24 educational lanes do not cap enrollment. Every submitted update binds the exact work, parent, identity, tokenizer, educational evidence, step count and tensor digest.
6. **Independently verify and combine.** Two work reviewers compare their locally timely receipt sets before locking votes. They independently check actual submitted Safetensors, signatures, assignments, bounds and evaluations. A certified omission reserves a hole and cannot move the corresponding cursor past the gap. A selected pair verifies each page sum. Each branch pair checks the approved layout and every direct child proof, pulls and hashes the FP64 sums, and recomputes the addition. A parent uses actual counts, without giving a small group disproportionate weight. No final voter needs all raw updates.
7. **Approve one successor.** Final voters independently verify the root evidence, reconstruct the candidate from the counted sum, run both holdouts and check retention and progress. Three matching votes from four selected reviewers authorize activation. Each installation independently replays the history and verifies the local checkpoint. Duplicate decisions reuse durable signing journals. Approval requires at least two accepted contributors.
8. **Continue until Stop.** The worker follows the new parent, preserves approved education progress, cools down and offers again. Missing membership and temporary visibility timeouts trigger retries. No target generation is built into the learner. Stop persists and blocks new training. Closing the dashboard leaves the current choice in force. A failed integrity check, unavailable quorum, lost key or missing local resource can suspend progress. Consent never overrides these checks.

## Where the bounds apply

| Resource | Bound and behavior |
| --- | --- |
| Assignment | One path per trainer, one assignment per eligible identity per parent, one to 100 steps per offer. The leaf width is local. The planning fold holds at most 16 immediate summaries per open hexadecimal depth. SHA-256 identities have 64 digits. Integer fields retain safe serialization limits. |
| Discovery | Each call retrieves a bounded page or keyed profile batch. Overflow splits into narrower routes. Missing targets stay pending. Exact-key saturation fails closed. Native link metadata can cost more than the returned bodies. |
| Transfers | Model bytes remain outside the DHT. Holochain remote zome calls and authenticated signals carry bounded chunks. A private local index maps exact content hashes to authorized readers. A ticket identifies the requester for an author-bound membership check. It conveys no permission by itself. |
| Reviewer storage | Raw downloaded deltas are released after local evaluation. A reviewer retires local child sums only after verifying the consuming parent certificate. Remaining sums leave after verified installation. Equal-content sources retain their separate paths. Active and rollback checkpoints are protected. A 512 MiB transfer budget can still backpressure a large model or deep skewed tree. |
| Authorization | Each provider caches 128 recent approved readers and 128 active sender and checkpoint pairs. An evicted member can prove eligibility again. This bounds local cached permissions without closing admission. |
| Control messages | The DHT remains the durable publication path. A bounded cache of 64 signed public records per author can answer authenticated Holochain inventory requests for five minutes after publication. Hints have a two-second local wait, bounded concurrency and rate controls. Every consumer still checks destination, author, role, signatures and commitments. Missing hints fall back to normal discovery. |
| Long-lived state | Checkpoint and transfer caches are bounded. Durable journals, signed history, Holochain storage and audit metadata grow over time. Full history replay still consumes memory and time proportional to the number of generations. No pruning of signing decisions is authorized. |

No participant learns from GitHub, an HTTP peer service, shared storage, a central broker or an alternate transport. The loopback dashboard controls only its local participant. Local conductor interfaces, native Kitsune bootstrap and relay, and approved educational HTTPS acquisition retain their original roles. The harness provisions disposable cells and observes results after execution. It does not deliver another participant's decisions or tensors.

## Operating the isolated network

Use the [Linux installation](https://diogorafaelamadoalmeida.github.io/velveteen-network/) or [Apple Silicon installation](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html). For this experiment follow the [separate sharded setup and join procedure](PHYSICAL_NETWORK_TESTING.md) and [offline material preparation](INTERNET_EDUCATION.md). Keep all keys, tokens and local directories private. Do not select the pilot ports or share its registry.

For a finite native measurement with an already running private Kitsune service on port 36598, a fresh directory, the verified experimental bundle and three locally prepared sources, run

```sh
. .venv/bin/activate
export PYTHONPATH="$PWD/scripts/ci:$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/ci/run_parallel.py --root work/private-open \
  --alice work/readers/alice --readers work/readers --port 28520 --bootstrap 36598 \
  --workers 4 --rounds 2 --open-bundle holochain/experimental/velveteen_sharded_v1.happ
python scripts/ci/open_report.py work/private-open work/open-public.json
python scripts/ci/verify_open.py work/open-public.json --pin "$(cat work/private-open/original-policy.sha256)"
```

This harness deliberately seeks all four offers, uses one trainer per leaf to force branching, opts in disposable learners, checks overlap in each generation and presses Stop after the chosen measurement. The harness's ports, CPU, memory and enrollment settings constrain that machine. The original founders sign the private charter once. The test registrars automatically grant eligible applications. That setting offers no Sybil resistance and must stay confined to authorized tests.

For continuous manual operation, choose a fresh root and use `--rounds 0` with the sharded bundle. Opt in at each printed local dashboard. The initial worker count provisions local cells only. The proposer can proceed with two eligible offers, and additional applicants can arrive after startup. For a separate, already configured cell after V1, follow the [join procedure](PHYSICAL_NETWORK_TESTING.md) with its own local token and independently trusted founding pin. Use `--resume` only with the original identity directory and cell. Watch enrollment, the current assignment and source, optimizer steps, committee approval and installed generation separately. Use **Stop training now** to pause. A stopped learner can still serve previously approved data under its transfer policy.

For a separate machine, the [private external procedure](PHYSICAL_NETWORK_TESTING.md#open-training-across-authorized-computers) accepts preconfigured native Holochain bootstrap and relay URLs with manual consent. This configuration has automated argument checks only. The disposable laboratory launcher uses an in-memory random keystore passphrase. Preserve the running laboratory for a late join. Terminating it is not a restart procedure. The standalone learner requires a separately managed, recoverable local conductor. Never infer that a live installation can be recovered from a disposable fixture.

## Reproducible evidence

### Native Holochain

All conductors in any one row ran on the **same host**. A trainer is counted only when its work was accepted in that generation. Overlap is the maximum number of intersecting intervals between the first and last completed optimizer steps on that host. It measures concurrent work in progress. It does not measure CPU cores in use at one instant or physical computers.

| Trial | Conductors | Accepted by generation | Peak overlaps by generation | Approved input positions |
| --- | ---: | --- | --- | ---: |
| [Linux, first signed prefix](evidence/open-prefix-v1/native.json) | 10 | 4 | 2 | 12,288 |
| [Linux, consecutive approvals](evidence/open-prefix-v1/continuous.json) | 10 | 4, 4 | 3, 4 | 24,576 |
| [Hosted Linux](evidence/open-prefix-v1/hosted-linux.json) | 10 | 4, 4 | 4, 4 | 24,576 |
| [Hosted Apple Silicon](evidence/open-prefix-v1/hosted-macos.json) | 10 | 4, 4 | 4, 4 | 24,576 |
| [Hosted Linux, growth after V1](evidence/open-prefix-v1/hosted-growth.json) | 10 → 12 | 4, 6 | 4, 6 | 30,720 |
| [Local Linux, growth after V1](evidence/open-prefix-v1/growth.json) | 10 → 15 | 4, 9 | 4, 9 | 39,936 |
| [Earlier single-window charter](evidence/parallel-v1/trial.json) | 16 | 9, 8, 10 | up to 9 | 82,944 |

The first run included an internal branch and four distinct training groups. It used the DHT path before the bounded inventory hints. All four learners and all four reviewers installed V1. A dashboard assumption about the old tree stopped the run at V2. Only V1 is claimed. The ephemeral keystore could not be reopened after shutdown. The separate continuous trial used the fix and fresh disposable identities. In that run, all eight reporting actors converged on both checkpoints and all four learners recorded Stop. Both local trials installed the same V1 weight hash.

The continuous measurement took 1,170.511 seconds including provisioning and the operator hold. The second generation's two losses improved from 5.547123 to 5.520084 and 5.556467 to 5.531718. No curriculum promotion or language proficiency is claimed. A late reviewer installed V1 about 247 seconds after the first reviewer. The newer retry path checks for a certified successor after an unavailable root transfer so it can synchronize without voting on unseen tensors.

The [hosted workflow](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49885926479) passed on both platforms at `aacf773`. Each runner tested its own independent network, executed the 24-identity offline reference and verified a complete two-generation report against its own founding pin. These two published files contain post-run metrics only. Distinct networks can assign different lessons and produce different weights.

The [hosted growth trial](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/actions/runs/49893850576) at `8019481` published a replayable signed history. Two new Holochain cells joined after the first approval. They each received 99,577 bytes and installed the exact V1 weights. The original four and both newcomers contributed to V2. All six trainer intervals intersected. Four reviewers and six learners reported identical V2 weights and education, and all six learners recorded Stop. Both losses improved again, from 5.547123 to 5.519951 and 5.556467 to 5.532022. Replaying the downloaded history locally reproduced the runner's metrics byte for byte. The runner retained its pin before delegation. The downloaded copy of the pin came from that same workflow.

The [larger local trial](evidence/open-prefix-v1/growth.json) used `--workers 4 --rounds 2 --open-joiners 5`. It began at `8019481` with registration and polling changes in the working tree subsequently recorded in `7f1e270`. This was a development run. No running cell was restarted or reconfigured to grow the cohort. The five newcomers each received 99,577 bytes for V1 without access to the initial weights. All nine completed 12 optimizer steps from V1. Their intervals shared 215.36 ms. The work panels evaluated 5, 3, 5 and 5 individual updates respectively, two reviews per update. All nine trainers and all four reviewers installed the same V2. The operator reopened nine saved Stop preferences after shutdown. The compact model stayed at its initial curriculum stage.

The [post-run numerical check](evidence/open-prefix-v1/growth-audit.json) authenticated all 13 inclusion paths and signed updates. It reproduced 13 individual and two aggregate pairs of loss measurements. The independent flat sum matched the installed weights in all 15 tensors at both generations. The published check records those local results. The [public replay](scripts/ci/verify_open.py) below needs no private artifacts.

```sh
python scripts/ci/verify_open.py evidence/open-prefix-v1/native.json \
  --pin sha256:b320feecc0e8ff98f92bd93f89e51a1289efbd9fa3cf3aa243692ca18af3aef0
python scripts/ci/verify_open.py evidence/open-prefix-v1/continuous.json \
  --pin sha256:5e4d3dc081a8eac4ecdb91e41a6dd09060c81d2f555cae2c8008f4ec3de64405
python scripts/ci/verify_open.py evidence/open-prefix-v1/hosted-growth.json \
  --pin sha256:94ef8b28f269b9eea4a0a85d122cfb05eeb56d8172b67d679d27072ca9576b55
python scripts/ci/verify_open.py evidence/open-prefix-v1/growth.json \
  --pin sha256:ef4f951d70cc11d56b40b7cca49812f28bc6f5a3d780db38a8e9e2e3251e20b1
```

The verifier reconstructs the original policy and authority, checks both delegations, then replays the root layout, result proofs, progression and final certificates against every exact parent. Signatures attest to the aggregate. Timings, local installation, host identity, Stop and transfer observations are consistency checks on reported measurements. Replaying a report cannot reconstruct every historical tensor or independently repeat evaluations on unavailable bytes. A trusted pin must come from the original installation for security outside these examples.

### Real CPU learning with simulated committees

These are independent single-generation, offline experiments with a pool of **two** one-thread CPU training processes. Each identity trained from the same seed within its trial and signed its own actual update. A local harness played each reviewer role, recomputed the required decisions, installed the quorum-approved candidate and checked a separate flat FP64 sum of the signed leaves. Each trial matched all 15 FP32 tensors byte for byte and improved both holdout losses. No Holochain transfer, network throughput or independent device count can be inferred from these experiments.

| Identities | Groups | Optimizer steps | Input positions | Loss targets | Largest concurrent training count |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [24](evidence/open-prefix-v1/offline-cpu.json) | 18 | 288 | 73,728 | 56,938 | 2 |
| [32](evidence/open-prefix-v1/offline-cpu-32.json) | 26 | 384 | 98,304 | 74,329 | 2 |
| [65](evidence/open-prefix-v1/offline-cpu-65.json) | 51 | 780 | 199,680 | 149,933 | 2 |

The 32 and 65 runs used the same executable with different CLI inputs. The largest exceeded the generic 64-entry scheduling page, reused all 24 lanes with checked offsets and never placed more than three learners in one leaf. Its largest reported worker RSS was 331.36 MiB. The harness deliberately retains every audit bundle until the independent comparison. Its total disk use scales with the experiment. Fresh random identities change group shape and source assignments. Timing under concurrent laptop workloads is unsuitable for a speedup comparison.

```sh
for count in 24 32 65; do
  python scripts/ci/open_cpu.py --alice work/readers/alice --readers work/readers \
    --contributors "$count" --processes 2
done
```

### Simulations and failure checks

- The [scheduler stress test](tests/test_open_schedule.py) streamed 10,240 signed synthetic offers into 1,280 scheduling pages and 3,840 groups. Its generic test page width was eight. The observed Python allocation peak for the measured scheduler region was 70,571 bytes at 256 offers and 74,632 at 10,240. Peak live fold payloads were 18 and 35. These figures exclude process baseline, conductor storage and model memory.
- A [scripted delivery test](tests/test_open_allocation.py) certified a 17-worker plan with four real signing keys and deferred an eighteenth applicant arriving after the snapshot. Another [nested review test](tests/test_open_review.py) executed real optimizer steps on synthetic lessons with four reviewers, simulated transport and verified activation after incremental cleanup.
- The [transfer tests](tests/test_open_transfer.py) streamed 220 sums totalling 901,120 bytes through a 262,144-byte cache per endpoint. The 8,000-reader sweep checked eviction and reauthorization while retaining one active reader. These tests exercise local bounds without starting 8,000 peers.
- [Open admission](OPEN_ADMISSION.md) includes a 30,848-row synthetic routing test. The [older million-participant simulation](NETWORK_BENCHMARKS.md#parallel-training-with-finite-review-capacity--synthetic) models queue demand. The 10,000-height replay uses synthetic signed decisions. None of these measured training by that population.
- The [continuous loop test](tests/test_open_training.py) advanced 257 mocked parents before Stop. It checks control flow, distinct from measured model generations.

## Independent local receipts

A final signature authenticates a root. A learner can additionally follow the digest of its own receipt through the work result, its page and each ancestor to that exact installed root. Reviewers publish the ordered hashes of their direct children through existing Holochain result messages. The committed digest was already part of the signed record. The local verifier rejects a missing level, altered sibling order, another learner's work, a different contribution or a different root. It never needs a sibling tensor. If a necessary record is unavailable, the dashboard displays no verified receipt. This is separate from network approval and from a rejection. A missing proof grants no new authority.

For the private rehearsal, verify one locally retained proof against the authenticated post-run report using

```sh
python scripts/ci/verify_open.py work/open-public.json --pin "${PIN:?}" \
  --receipt "${LOCAL_INCLUSION_JSON:?}" --agent "${LOCAL_AGENT_ID:?}"
```

The learner stores its own `inclusion.json` in the matching parent directory under its local `rounds/`. Keep that file private. The earlier V1 and two-generation reports predate this optional feature. Assignment totals on the dashboard come from a certified plan. A live reachability sample counts the local node and recently reached peers separately. Neither counter establishes how many CPUs are currently executing.

### Recompute a private trial after shutdown

The [numerical audit](scripts/ci/open_reference.py) runs offline on the same operator's retained disposable test outputs. It has no role in approval or distribution. Do not copy files between participants to run it. After ending the finite trial and producing its report, run

```sh
python scripts/ci/open_reference.py work/private-open work/open-public.json \
  --pin "$(cat work/private-open/original-policy.sha256)"
```

The audit starts from the original pin and authenticated public history. It requires a local inclusion path for each observed update, verifies the membership lease and the actual signed Safetensors against that receipt, replays both individual loss checks and recomputes a flat FP64 sum in author order. It applies the mean to the verified parent, compares every FP32 tensor byte for byte with the certified candidate and repeats both aggregate loss checks. It fails on missing retained inputs. Run it before deleting or pruning the test outputs. Its file index and total retained inputs grow with the measurement. It does not publish private receipts, reproduce optimizer execution or establish device independence.

## Graceful growth and failure boundaries

The finite growth test adds `--open-joiners 2` or another positive test count to the two-round native command. The first cohort trains normally. A founding observer replays V1 from its own Holochain view before the new cells are provisioned. Each arriving learner starts with no checkpoint or registry and receives no seed model path. It must enroll, verify the approved prefix, pull V1 through its own conductor and install the matching checkpoint before it can train on V2. The harness requires an increase in incorporated work, positive transfers, identity continuity, overlap and final convergence. The finite target is a test assertion. Normal manual operation has no expected participant count.

In continuous mode the proposer measures the first sweep and budgets time for publication and certification. If publication consumes the available lead, it can enlarge the planning interval and try again before signing a root. No already pinned reservation is replaced. Once an assignment is certified the trainer has a finite 600-second lease. Assigned reviewers observe all their groups before downloading deltas in reduction order. A private, temporary index holds one metadata row per locally assigned owner, with a small SQLite cache and no tensors. A late retrieval must match the timely observed author, assignment, digest and independent receipt intersection. Loss of one early worker must not itself consume the observation opportunity for every later group. Local storage failure or a missing quorum can still suspend review.

The [observation tests](tests/test_open_observations.py) check delayed arrivals, a missing first group, changed signed data, author changes, an expired boundary read, an insufficient local store and Stop. These use scripted delivery. They do not prove liveness under arbitrary partitions. In particular, reviewers must see the certified plan and each eligible submission in time. A participant joining after a plan is pinned cannot rewrite that parent. After a successful installation, retention runs even during catch-up or a Stop immediately after activation.

One [interrupted growth attempt](evidence/open-prefix-v1/interrupted-v1.json) stopped during the first keyed lookup of a new cell. All four original trainers had installed V1. An [offline audit](evidence/open-prefix-v1/interrupted-audit.json) verified all four inclusion paths, reproduced the individual and aggregate loss pairs, and matched 15 of 15 tensors. Replay the public history with the original pin `sha256:ae6c0290f57e23eca8d97c4b62ac53d7578757dbab9af2babb52eaa3e6bc9be7`. No V2, newcomer or Stop result is claimed for this attempt. The laboratory now staggers late sandbox creation on the shared host. It checks an empty keyed route, publishes only once and confirms its exact signed binding even if the acknowledgement is lost. Cold profile reads have bounded retries.

The Holochain bridge returns at most 1,024 records for a keyed profile request. If historical renewals saturate a batch, callers divide the identities and retry complete smaller reads. A single saturated identity still fails closed. A future Holochain index should separate renewal periods with authenticated current and previous bindings. Truncating arbitrary profile histories could hide conflicting authors. Similarly, a nonstandard large work committee can exceed the 16 KiB envelope when two complete proofs accompany a final ballot. Such a charter needs separately addressed signed evidence before use. The demonstrated two-signature work proofs fit. Neither threshold is a global contributor count.

## Acceptance report

Each answer refers to the experimental open charter unless an earlier lineage is explicitly named.

| # | Question | Classification and answer |
| ---: | --- | --- |
| 1 | Can participants enroll without a predefined global roster? | **Implemented and experimentally verified.** Signed applications and grants route by identity. Issuers are separately authorized and rate limited. Automatic eligibility is suitable only for private tests. |
| 2 | Can a growing number train simultaneously without a fixed global training limit? | **Implemented but awaiting physical verification.** The protocol has no fixed number of training pages, participants per generation or generations to run. The verified tree expands without a new code constant. Actual concurrent capacity depends on review and propagation times. Sustained horizontal scaling remains open. |
| 3 | Does the eight-contribution rule apply? | **Implemented and experimentally verified.** No. Older protocols retain their original bounds. One open root has accepted 65 signed local updates. |
| 4 | How many genuine contributions were incorporated in one generation? | **Implemented and experimentally verified.** Nine over Holochain on the open charter, ten on the earlier single-window charter and 65 CPU-trained updates with simulated committees offline. |
| 5 | What is the greatest observed simultaneous training count? | **Implemented and experimentally verified.** Nine overlapping optimizer intervals in nine open groups. The earlier trial reached nine in four groups. The hosted open cohort grew from four to six overlapping trainers. Each measurement used a shared host. |
| 6 | How many simultaneous genuine conductors? | **Implemented and experimentally verified.** Fifteen on the open charter and sixteen in the earlier Linux trial. A conductor is distinct from a trainer and from a physical machine. |
| 7 | What is the greatest simulated population? | **Experimentally simulated.** One million in the older queue model. Separate sharded tests used 30,848 routing rows and 10,240 signed synthetic offers. |
| 8 | Can independent committees approve under an authorized policy? | **Implemented and experimentally verified.** Two founding approvals authorize the experimental rule. Independent work and reduction panels certify the tree. Three final votes out of four authorize a successor. |
| 9 | Are the two founders still mandatory for every generation? | **Implemented and experimentally verified.** No. They delegate at the untouched experimental seed. They retain their mandatory roles on older lineages. |
| 10 | Is hierarchical aggregation distributed? | **Implemented and experimentally verified.** Separate Holochain identities and processes exchange certified child sums. The processors share a host. No dedicated computer must download every raw leaf. A small or imbalanced trial can still assign one reviewer all groups. |
| 11 | Do parallel training groups operate? | **Implemented and experimentally verified.** Independent groups trained over disjoint reservations from one parent. Approval still synchronizes at a common root. |
| 12 | Is abandoned work automatically reassigned? | **Partially implemented.** The earlier single-window experiment demonstrated same-generation takeover. Open trees retain gaps for subsequent scheduling and exclude unconfirmed updates. No unconditional same-parent reassignment or eventual progress guarantee is claimed. |
| 13 | Can a newcomer inherit accumulated intelligence and progress? | **Implemented and experimentally verified.** Five fresh learners on the local network and two on the hosted network independently enrolled, verified V1 and contributed to V2 alongside all original trainers. A late learner also inherited V2 and contributed to V3 in the earlier native trial. |
| 14 | Does adding participants increase measured useful throughput? | **Partially implemented.** The [earlier paired measurement](NETWORK_BENCHMARKS.md#comparing-cohorts) observed 2.29 times the approved position rate during rounds and 1.77 times including setup. Workload and timing differed. There is no controlled open-protocol speedup or linear scaling result. |
| 15 | Is participant communication exclusively Holochain? | **Implemented and experimentally verified.** All participant authorization, work, votes, checkpoint and transfer operations in this path use Holochain. No alternate participant service or external coordination mechanism was added. |
| 16 | Was this demonstrated across independent physical computers? | **Blocked.** No authorized independent hardware pair was available for this open network. The Linux and Apple Silicon jobs used separate private networks. The [physical procedure](PHYSICAL_NETWORK_TESTING.md) remains an acceptance gate. |
| 17 | Which bottlenecks remain? | **Partially implemented.** One rotating proposer streams the full capacity view. Reviewers traverse the layout and retain local metadata. A charter has a finite pool of up to 128 reviewers and 64 issuers. Two-person panels require both reviewers. Deadlines, selective omission, simultaneous publication, issuer rates, hot DHT links, full history replay, local storage and finite course material all constrain useful growth. |
| 18 | What comes next? | **Remaining future work.** Run the same growing charter on independent authorized devices with controlled dropout. Measure approved targets per second, time to catch up, bytes, missed deadlines and worst reviewer load. Then shard proposal preparation and reviewer dispatch within Holochain, test safe panel replacement, and validate bounded authenticated history reuse before proposing any live transition. |

### Broader milestone

| Area | Classification and evidence |
| --- | --- |
| Cumulative intelligence | **Implemented and experimentally verified.** Consecutive open approvals reached V2. The earlier [V3 educational runs](GROWTH_REPORT.md) and [nine consecutive trained generations](PROGRESS.md#nine-trained-generations-on-independent-linux-conductors) used different protocols. V101 followed 100 synthetic ancestors. The [10,000-decision replay](PARALLEL_REPORT.md#revisions-and-evidence) was entirely synthetic. |
| Internet education | **Partially implemented.** [Alice, McGuffey and Aesop](INTERNET_EDUCATION.md) were downloaded from individually approved Project Gutenberg sources and verified. The open rehearsals provisioned these public splits before training. The [earlier late join](GROWTH_REPORT.md) acquired McGuffey on demand. A general multilingual catalog, peer redistribution and permission for arbitrary websites are outside this evidence. |
| Workload and retention | **Partially implemented.** Signed step offers use local measurements and thermal checks. Deterministic offsets separate work on a reused lane. The test jobs requested the same 12 steps. The [capacity, dropout and takeover results](WORKLOAD_BALANCING.md) concern separate tests. No sustained fairness or standby guarantee is established. |
| Language development | **Partially implemented.** Both open holdout losses improved. The [language measurements](LANGUAGE_DEVELOPMENT.md) still show weak exact answers. The experiments establish no promotion, conversation, instruction-following or Portuguese proficiency. Independent evaluation prompts and thresholds were preserved. |
| Recovery, consent and compatibility | **Implemented and covered by automated tests** for persistent Stop, local key binding, verified history, tamper rejection, interrupted retrieval and rollback. See [earlier recovery measurements](PARALLEL_REPORT.md#failure-boundaries). **Partially implemented** for operation under outages. Leases, unavailable signers, missing payloads and unrecoverable disposable keystores can halt progress. No live charter replacement has been authorized. |
| Security and governance | **Partially implemented.** A training lease grants no voting rights. Final safety assumes durable decisions and at most one faulty signer among four. Each two-person work panel requires both members. Predictable selection, omitted offers, collusion, correlated outages and multiple identities per operator remain risks. Private automatic admission is unsuitable for an untrusted public network. |
