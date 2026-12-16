# Open admission on the isolated sharded DNA

This experiment connects [Holochain prefix discovery](SHARDED_DISCOVERY.md) with signed availability and bounded training pages. It requires the experimental sharded hApp, a locally pinned network policy verified by `SyncPolicy.parse`, and the verified current parent. The caller must enforce consent and verify the parent lineage before polling. No step installs a new hApp, changes the live pilot or grants validator authority.

## Joining and renewing

Bind a disposable signing identity to the local conductor with `discovery.register(client, key)`. Refresh its signed profile before expiry. Use the same key and local signing records across restarts. The client can opt in to persistent discovery and profile reads with `discovery_session=True` and checkpoint operations with `checkpoint_sync=True`. The two discovery capabilities and the checkpoint capability use separate credentials and bridge processes. The profile session admits only `profiles-by-id`. All participant communication uses Holochain.

Call `open_admission.request(client, parent, policy, key)` with the enrollment policy from `network.education`. It checks the signed charter, exact transition anchor and generation, looks up the designated signatures, and returns a verified epoch proof or `None`. Without a quorum it looks up the exact application route and invokes `coordination.apply` only for an absent application. A known missing target yields `Pending`. Recheck after propagation. A failed write is never silently replayed by the bridge. Do not treat an empty response as proof that an application has never existed.

On approval, publish a signed step budget using `scheduling.publish_offer(client, parent, policy, key, proof, steps, control=control)` under local training consent. Reuse the same offer for that parent. A late fourth signature can change which three shares sort first. Once an authenticated offer is visible, polling preserves its exact valid proof across restarts. The offer still binds the parent, steps, applicant and Holochain author. Renew membership at the next authorized epoch. Never pre-sign future epochs.

## Registrar polling and safety

`Registrar(client, policy, key)` defaults to inspection only. Call `step(parent)` repeatedly on each independent registrar. The result includes the primary, current and next cursor, eligible and newly granted identities, pending status, local refusals and rate pressure. The registrar visits one physical bucket or filtered range per step, plus bounded keyed checks for the applicants on that page. It rotates across designated primary addresses including its own. Each address has its own cursor. A linked but missing target blocks all grants from that page for this sweep. The registrar then continues with the next range and revisits the missing page on wrap. Starting a new epoch resets traversal. Restarting a registrar restarts its scan and retains durable decisions.

Only disposable tests may explicitly select `test_only_auto_grant=True`. Without an additional callback that mode accepts every valid, uniquely bound, non-authority request assigned to that registrar under the enrollment charter. Use `vet=approved_identity` to apply further local eligibility rules. The callable receives one applicant ID and must return the Boolean `True` for approval. Keep reviewers and other restricted roles out of training. This setting offers no Sybil resistance. For real participants, vet applicants independently and retain the standard manual authorization controls.

Four designated registrars require three distinct signatures. One can be unavailable, including the primary. A refusal quorum prevents future grants under the assumptions in the [replication table](SHARDED_DISCOVERY.md#authority-failover-and-admission). Earlier grants expire at their authorized epoch boundary. Keep each protected SQLite journal beside its original issuer key. A restart, local rollback or missing DHT result must never erase a grant or refusal.

### Admission throughput

Every sharded charter signs a rolling admission period. Each registrar may issue at most `grants_per_issuer` new shares per `issuance_period_seconds`. Renewals use the same budget. Duplicate decisions reuse the original proof. The elapsed rate counters are pruned without removing the durable grant decisions. Thus there is no lifetime population quota or fixed grant count per enrollment epoch on this path. Historical charters without a signed period retain their original per-epoch rule.

For example, four registrars each budgeted for 256 shares per hour can issue 256 complete grants per hour if all four sign every application. With a single registrar offline the remaining three must all sign. More independent registrar sets can increase capacity under balanced assignments. Throughput also depends on propagation delay, applicant vetting, contention, skew and competing renewals. Provision for the busiest primary and the expected time between epoch boundaries. For a new isolated charter, choose a sustainable signed rate, enough distinct vetted issuers and a suitable epoch length. Changing an active charter requires an authorized transition. A local configuration override cannot change the signed limits.

## Streaming offers

`offer_pages(client, parent, policy)` yields sorted, nonempty pairs of a hexadecimal identity prefix and a dictionary keyed by participant ID. Each value contains only the verified `steps` and `lease`. Feed the iterator directly into `open_schedule.books`. Do not collect every page into a list. A hierarchy may certify an allocation only after the iterator finishes successfully. Discard a partial proposal on `Pending` and repeat the sweep. An applicant appearing behind the cursor may be discovered on a later pass. No sweep proves that all eligible applicants have been seen.

* Each physical read uses `scheduling.read_offers` with the Holochain address and tag query. The original eight entries of a split bucket remain on its base. The traversal partitions them among logical descendants while it reads physical children.
* A saturated base requires narrower tag queries on that base in addition to visiting its physical children. A logical union above 16 identities subdivides again without querying nonexistent physical children. A saturated exact key fails closed. Each recursion path has at most 64 hexadecimal digits and retains bounded pages at each depth. There is no global participant list.
* An exact duplicate at two levels contributes once. Conflicting visible records for one identity fail closed. A known missing target raises `Pending`. Invalid or unbound offers cannot enter the schedule. The conductor's native link metadata cost and the worst case for a hot identity remain subject to the [documented Holochain limits](SHARDED_DISCOVERY.md#query-and-consistency-model).
* Reviewers call `verify_offer(client, parent, policy, agent, expected)` on each assigned identity, where `expected` contains exactly the proposed steps and lease. The verifier follows the exact route, checks the grant, offer signature, parent and unique live publisher binding, and returns `True`. A missing target, offer or unique live binding yields `Pending`. Invalid or mismatched evidence cannot authorize work. No transfer or promotion is implied by availability alone.

## Reproducing the offline checks

```sh
. .venv/bin/activate
python -m pytest -q tests/test_open_admission.py tests/test_shard_schedule_integration.py
npm test --prefix holochain/client
```

The Python checks use scripted Holochain views, disposable signing keys and real issuer journals. They exercise a six-issuer charter with one of four designated registrars unavailable, rate limiting across restart, nonrenewal, delayed links, cross-level conflicts, late signatures and exact assignment verification. A separate routing fixture streams 30,848 synthetic rows after substituting the signature-verification boundary. The prefix reduction test uses synthetic arithmetic vectors. These checks do not measure simultaneous training or cross-device throughput.

### Local bridge measurement

On 16 December 2026 a single disposable Linux conductor ran the experimental hApp identified in the [discovery evidence](evidence/parallel-v1/discovery.json) on a fresh isolated DNA seed. Other sandbox workloads were running on the same host. After the initial grant setup, three alternating lookups of the same keyed profile took the following times in seconds.

| Local bridge mode | First | Second | Third | Median |
| --- | ---: | ---: | ---: | ---: |
| New Node process for each call | 4.5210 | 4.3328 | 2.9443 | 4.3328 |
| Reused authenticated profile session | 0.0806 | 0.0470 | 0.0387 | 0.0470 |

The same conductor also published and read a synthetic discovery record and a generation vote using distinct signing grants. Three separate bridge processes and three scoped credential files were observed. The read-only session refused a write command before dispatch, then reconnected for the next read. The trial stopped its conductor. These measurements reflect local bridge overhead only. No second participant, model, training or cross-network transfer was involved.
