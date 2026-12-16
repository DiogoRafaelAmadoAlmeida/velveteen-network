# Counted aggregation experiment

## Schema 5 experiment

### Original single-page rule set

[Reduction](src/velveteen/parallel_reduction.py) checks eligible authors, parent, model configuration, tokenizer, provenance, assignment, freshness, norm, finite tensors and two independent holdouts. It uses one approved update per distinct scheduled identity. The two work reviewers fetch each permitted delta through Holochain, evaluate it and sign the digest of the same ordered evidence, sum and coverage. Assignment slots have one owner at a time. A certified replacement invalidates the former claim. Missing certification cannot advance the cursor.

[Intermediate reviewers](src/velveteen/parallel_network.py) verify the child position and certificate, retrieve a matching Safetensors payload, recompute its tensor digest and add up to three complete child sums in order. Neighboring ranges must cover disjoint slots of the same schedule with contiguous lane offsets. A node commits to ordered child digests. Both reviewers repeat the computation. A leaf or subtree hash alone cannot establish numerical correctness. Safety relies on the explicitly stated [panel fault model](PROTOCOL_TRANSITIONS.md). Unavailable required reviewers can stall a node.

For G groups the tree adds ceiling(log base 3 of G) combination levels, zero for one group. Every final voter reconstructs the parent plus the float64 root sum divided once by its approved count, casts to the parent type, then independently tests the candidate and retention. Three matching votes out of four are needed. A final voter needs the root and a valid certificate. The small pool means a voter can also hold one or more lower-level jobs. The fixed pool's total per-member workload grows with demand.

The optional audit actor has no vote. After finality it fetches all approved leaves over Holochain to compare the flat reference weight hash. This costs linear work and bandwidth, separate from the approval path. The default flat routine allows 16 inputs for a local comparison. This audit limit and the single-page lab issuer apply to the original rehearsal. Neither changes historical two-to-eight eligibility.

The [provider recovery tests](tests/test_parallel_recovery.py) hold the original certificate and tensor commitment fixed. After a temporary timeout, a reader tries other certified providers before retrying unavailable sources. There are at most three passes, with one and two seconds of backoff and a bounded retry window. Per-request transfer timeouts still apply. A malformed reference, corrupted sum or invalid certificate never substitutes for the requested child. These fault injections use scripted responses and real Safetensors files.

### Combining disjoint prefix pages

The [prefix verifier](src/velveteen/prefix_reduction.py) checks a signed layout and separately signed result for each branch. Each of up to 16 direct children must match its declared prefix, reserved offsets and approved input commitment. The parent can stream child tensors without fetching remote contributor identities. A branch signature alone has no checkpoint authority. The original single-page charter cannot activate a prefix result.

The [prefix exchange](src/velveteen/prefix_exchange.py) carries already certified layouts, results and immutable payload references in signed Holochain records. A selected child reviewer permits the immediate parent panel to retrieve its verified Safetensors sum through Holochain. The reader checks the layout quorum and exact child hash before pulling any bytes. It checks the resulting tensor digest and dimensions, waits for missing children and rejects malformed proofs. The existing per-record, mailbox and transfer budgets apply. An oversized proof is refused. No censor or timeout may redefine the expected children. The exchange has no vote, checkpoint installation or migration method.

The [transport tests](tests/test_prefix_exchange.py) use scripted zome responses, real signatures and local test tensors. The [replicated admission test](tests/test_shard_schedule_integration.py) also checks two independently admitted pages through signed prefix arithmetic with one issuer absent. Withholding one child prevents completion. The recovered sum is exact. These tests cover the exchange in isolation.

The [open-prefix path](OPEN_TRAINING.md) adds signed multi-page allocation and a distinct [activation verifier](src/velveteen/open_registry.py). Each leaf contains one group of one to three assignments. A branch combines up to 16 immediate children in prefix order, including unary branches along shared identity prefixes. A page with no accepted work contributes zero and reserves its ranges. The cursor stops at the first gap in each lane. The root needs at least two accepted identities across all pages. Finalizers divide the ordered float64 sum once by that count.

Each reviewer can discard verified transient pulls after use and retire local child sums after checking the consuming branch's certificate. A missing child, incompatible reservation, failed tensor check or exhausted transfer budget blocks progress. A compact root bounds the immediate proof size. The proposer and reviewers still traverse the tree, and audit records and signing journals grow with work.

The synthetic test has 17 disjoint pages, 32 groups, 77 granted identities and one excluded page. Its 76 accepted fixture updates produced exactly the flat float64 sum. The summaries accounted for 304 windows across 24 lanes while preserving the cursor gap. These are arithmetic and authentication checks. No participant trained in this fixture.

## Earlier local experiment

The default path verifies bounded ordering metadata, loads one signed Safetensors delta at a time in signing-ID order, checks compatibility, norm, finite values and uniqueness, and accumulates the same float64 flat sum as before. Tensor memory no longer scales with the number of loaded leaf files. Round metadata and files are still proportional to selected contributions.

The [experimental reducer](src/velveteen/reduction.py) takes preverified, ordered leaves. Each child contributes its **sum** and count. The root divides by the total contributor count exactly once. It adds the result to the parent in float64 and casts once to the parent dtype. Fanout is 2–16. Incomplete groups carry forward without padding. A commitment covers each leaf's parent, tokenizer, architecture, agent, signed contribution ID and tensor digest. Internal nodes commit to ordered children, summed tensors and counts. Replaying all verified leaves checks the tree. A root hash alone cannot establish that the sums or individual updates were valid.

For K leaves, fanout b and tensor bytes M, live sums need O(b M log_b K) space with O(K) audit metadata. Addition is deterministic for fixed ordering and topology. Different floating-point groupings need not be bit identical. The numerical fixture requires absolute error ≤ 1e-12 in float64 with zero relative tolerance. Checkpoint identity still requires an exact canonical weight hash. No approximate match activates weights.

The [offline study](evidence/growth-v1/readers.json) fed three eligible 12-step deltas to a flat reference and binary groups of two and one. Maximum final tensor difference was zero. Hashes, eligible counts and all four holdout scores agreed. Tests cover 37 leaves, unequal subtrees, duplicate IDs, wrong parents and altered commitments. The experimental round method is deliberately rejected by the ordinary approval path. Those earlier local experiments did not distribute intermediate sums, measure network traffic or test remote aggregator replacement.
