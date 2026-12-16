# Authority and history in isolated schema 5 experiments

The live pilot remains on its original protocol. This experiment uses disposable keys, independent registries and a new network seed. Never call the delegation routine with a live validator key. It permanently spends a successor decision in that key's journal.

## What changes at the boundary

| Protocol | Approval | Permitted history |
| --- | --- | --- |
| 1 | Original pair | Two original contributors |
| 2 | Original pair | Registered contributors, two to eight per generation subject to the pinned limit |
| 3 | Original pair | Roster-bound education and signed cursors under the same round limit |
| 4 | Original pair | Signed enrollment epochs and reader streams under the same round limit |
| Shadow review v1 | Advisory only | No generation authority |
| 5 single page | Two original endorsements once, then scheduled committees | `RULES`, single-page root certificate and final vote quorum |
| 5 open prefixes | Two original endorsements once, then scheduled committees | `OPEN_RULES`, root layout and result certificates and final vote quorum |

A schema 5 charter embeds the digest of the complete prior policy, exact approved model ID, height, digest of the prior education state, reduction rules, eligible review keys, sizes, quorums and fault bounds. The experimental registry pins the [reduction rules](src/velveteen/parallel_reduction.py) and accepts the schema 4 seed boundary. The lower-level [authority verifier](src/velveteen/authority.py) also checks an established transition parent after the caller has verified its legacy history. Migrating an installed nonzero registry remains outside the lab service.

The [open-prefix rehearsal](OPEN_TRAINING.md) starts from a fresh seed with explicitly endorsed sharded enrollment. The operator selects [OpenRegistry](src/velveteen/open_registry.py) and independently pins the original schema 3 policy digest. Its delegated rules and the original single-page rules reject each other's charters and manifests. A common schema number does not grant compatibility. Never switch modes by changing a registry file or reusing an existing validator decision.

Each validator first verifies its own pinned history and active weights. Each signs the same charter under a distinct transition domain. The local journal takes an exclusive lock, rejects a parent with prior work or approval and requires any previous schema 4 transition in that slot to match the supplied policy. It stores the delegation **in the old approval slot**. An older round worker will encounter a different decision there if it tries to approve an ordinary successor. Tests race delegation against a legacy approval. Exactly one wins, and retries recover the same choice.

[Holochain policy discovery](src/velveteen/parallel_network.py) starts from the original trusted policy digest, verifies the enrollment change and requires both original keys on one delegation. Conflicting signed endorsements halt discovery. There is no unilateral fallback, manual certificate exchange, timer-driven replacement or automatic migration. Split endorsements may block progress indefinitely. Changing the eligible pool outside the signed schedule would require another explicit handover protocol.

## Decisions and recovery

1. Reconstruct the approved parent from its original policy and certificates. Verify its canonical weight hash, architecture, tokenizer and curriculum. Keep pre-transition signatures and the original checkpoint.
2. Select reviewers using the [committee schedule](DISTRIBUTED_VALIDATION.md#schema-5-committee-authority). Require independent reconstruction of assigned work and intermediate sums. A stage certificate only applies to its exact position and digest.
3. Finalizers verify the root certificate, calculate the candidate and check the independent holdouts and educational transition. The final statement fixes the complete public manifest. Alternative sufficient signer subsets cannot change the manifest or canonical model ID.
4. Verify the selected quorum and evidence again before installing any weights. The [isolated registry](src/velveteen/parallel_registry.py) replays the full suffix, rejects a manifest fork or truncated history and checks the requested local checkpoint. It keeps the prior active model available. The next committee derives its authority from this predecessor and the signed schedule.
5. After interruption restore the original key, adjacent journal, immutable policy and verified history. Never delete or replace a signing decision. A local rollback for inspection cannot authorize a different successor. A conflicting certificate is evidence of a fault bound or key protection failure. Preserve both proofs, stop advancement and investigate.

Both experimental registries replay the complete signed history and keep current and rollback checkpoint references. A new open participant verifies each visible successor from the trusted anchor and requests only the latest required weights. Withheld newer certificates can leave it behind. The legacy 256-generation check applies only to policies without round rules. The open registry loads the full archive, so memory, disk and verification cost grow with history. Committee heights must be nonnegative and below 2⁶³.

## Optional authenticated history summaries

Full replay remains the default. A separate experimental capability requires both validators to include `summaries=True` at proposal time. A reader also needs an independently verified legacy prefix through the named anchor. The [history module](src/velveteen/authority_history.py) maintains an ordered forest of completed binary trees over the canonical schema 5 manifests. The SHA-256 domains for leaves, branches, forest commitments, final ballots and history attestations are separate. A signature subset cannot change a leaf. Storage for the frontier is logarithmic in generation count. Archive operators retain the full signed records.

After at least two committee generations, a quorum of the last finalizers may separately attest the verified forest, policy, height and last two manifest digests. Each signer must have replayed the full suffix and can attest one root at that height. A fresh reader checks the bit pattern of the earlier frontier, appends the two disclosed manifests, verifies this second quorum and the ordinary final certificate, and invokes the required evidence verifier with the root certificate. A snapshot has a 64 KiB local parsing budget. It is not a DHT payload. The current lab registry uses full replay and does not distribute these snapshots. Any future transfer must use bounded Holochain remote calls.

A snapshot reader **cannot vote** until it has replayed and matched the full suffix. It can verify individual archived manifests with logarithmic inclusion paths. A proof of membership alone does not verify a tensor calculation or establish latest available height. Snapshot trust depends on an honest intersection of the authorized finalizers and preservation of the historical archive. A first-time reader cannot detect withholding of newer generations from a single view. A snapshot cannot replace an already loaded history, overwrite weights, or authorize a rollback.

### Reproduce the offline measurement

Run from the checkout with the existing environment activated.

```sh
python -m pytest tests/test_authority.py tests/test_experimental_validation.py tests/test_enrollment.py
nice -n 15 python scripts/ci/benchmark_authority.py --depth 10000
```

The [recorded Linux run](evidence/parallel-v1/authority-history.json) used six disposable review keys, rotating four-member panels and three signatures per synthetic manifest. The 10,000-record archive occupied 17,109,106 bytes. Generating fixtures took 43.30 seconds. Streaming full verification took 78.03 seconds. Verifying a 3,577-byte snapshot took 6.49 milliseconds. Building and checking the proof for V5,000 took 4.79 seconds including archive reads. The proof contained 13 sibling hashes. Timings are a single observation on a shared machine and exclude transport, training, numerical evaluation, installing weights and per-ballot journal writes. The fixture checks synthetic state transitions. No real model advanced and no conductor was used.
