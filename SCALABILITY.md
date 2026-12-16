# Growth experiments and protocol boundaries

## Open prefix activation

The [opt-in path](OPEN_TRAINING.md) carries a changing number of child commitments into one certified root. The eight-update legacy limit and 16-offer single window do not apply. Admission uses a signed rolling rate. A trainer reads one path. A work committee checks one group at a time and branch committees combine only their own direct children. Completed subtrees leave the local transfer cache once both consumers have certified the parent. There is still a full capacity sweep per proposal, postorder traversal by reviewers, a fixed trust pool per charter, finite collection time and full signed history replay. These constrain throughput and failure recovery. The historical audits below concern their named lineages.

## What changed after the growth baseline

The [16-conductor trial](NETWORK_BENCHMARKS.md#measured-schema-5-training-on-linux) measured 27 approved updates across three generations. There were 9,989 mailbox reads for 123 application writes. On V1 two observers briefly saw different signer counts on one group. They converged without weakening the two-signature requirement. Investigate bounded polling backoff with a signed, targeted Holochain wake-up signal and a periodic indexed read as a fallback. A signal can prompt a read but cannot supply proof of finality by itself.

The [prefix index](SHARDED_DISCOVERY.md) bounds retrieved entry bodies inside a separate coordinator and handles split races and missing targets. The underlying link count may still exchange link metadata proportional to a hot bucket. Issuers can share a sharded application address with threshold authorization. Keep the existing hApps pinned. Do not copy the new DNA into an existing installation.

The [single-page schema 5 trial](PARALLEL_TRAINING.md) separates educational work from final approval. Each group has up to three members. A deterministic tree uses up to three children per intermediate job. The original authority signs the transition once. A selected pair still needs to reconstruct each local sum. Idle workers, weak device availability, saturated control mailboxes and a limited pool of reviewers can dominate wall time. One bounded trial window accepts up to 16 offers. This limit is independent of the historical eight-update rule.

Use the [paired simulations](NETWORK_BENCHMARKS.md) to compare admission before and after training on identical demand and failure draws. To measure strong scaling, fix eligible input positions, policy, reader offsets and hardware class and vary participating hosts. To measure weak scaling, keep inputs per host fixed and expand the review pool in proportion. Collect several paired runs before drawing a throughput conclusion. Separate cold bootstrap, grant and catch-up time from productive training, review, finality and replication.

The next Holochain work is to authorize and coordinate multiple disjoint prefix windows, preserve a common view of missing and delayed branches, partition hot control mailboxes, and supply independently checked continuation proofs for newly available reviewers. Threshold failure must leave the parent active. Native link iteration, per-epoch time buckets, more independent holders and bounded request queues are avenues for investigation within Holochain. No alternative peer channel is authorized.

## Audit before changes · main 7e10e38

The existing Linux baseline passed 70 tests with one native Mac skip. Three dashboard tests require permission to open loopback sockets. Both signatures and educational transitions verified through V3 with 21,504 approved inputs. The earlier real four-conductor trial used a reserved fourth ID. The 0/70 development result makes answer prediction and retention important independent outcomes.

| Operation | Baseline cost and failure mode | Decision |
| --- | --- | --- |
| Education and consent | One durable worker per registry. Schema 3 strides over a signed 2–8 member roster. Growing that list changes everyone's samples, cursor meaning and consent digest. | Preserve v1 byte conventions. Require both pinned validators to authorize a new epoch on an exact parent. Keep consent local and off on new registries. |
| Admission | A Holochain profile binds keys but cannot establish independence. Requiring a roster entry blocks unknown learners. | Issue limited, domain-separated contributor leases under sharded delegations. Check a portable proof at training, publication, selection, signing and replay. No new approval rights. |
| Assignment | Per-agent cursors would cost O(N) space per certificate and exceed the 16 KiB vote. | Use fixed virtual streams and signed offsets independent of enrollment. Prefer underused shards. Keep legacy cursors in historical evidence. |
| Acquisition | Alice is pinned, Wizard reserved. HTTP handling allows same-host redirects. Cache size and endpoint behavior need explicit checks. | Pin each raw and prepared identity, restrict transport and bound preparation. Separate offline evaluation from training. |
| Discovery | Each peer lists profiles and parent contributions. O(N) scans can produce O(N²) aggregate traffic. A saturated vote index must fail closed. | Use keyed proofs and bounded provider samples. Ultimately change the DNA to page and shard profile, contribution and vote indexes. No load tests on public services. |
| Transfer and history | Resumable chunks, failover among 16 and rolling weights already exist. Full history is reread, verified and queried on each poll. O(G) per poll and O(G²) over sequential growth. | Preserve conflict checks. Measure streaming replay and incremental tip polling. A verified anchor still needs a trust policy and recovery path. |
| Rounds | Two validators evaluate every eligible delta, intersect inventories, rebuild a flat float64 sum and recheck all holdouts. Memory O(K × model bytes), traffic O(K × model bytes) per validator. | Keep the 2–8 round limit and two signatures. Compare count-weighted reduction with the flat reference separately. No automatic committee activation. |
| Recovery | Stop, checkpoint rollback, optimizer/RNG recovery and key-adjacent signing locks exist. Journals and audit history grow. Partitions can prevent quorum. | Preserve immutable decisions and prior checkpoints. Halt on disagreement. Never prune trust evidence as a cache optimization. |

N denotes participants, K accepted updates and G generations. Neither signed enrollment nor sharding establishes Sybil resistance. Model deltas and public metadata can leak information.

## Implementation order

1. Preserve and verify prior evidence. Measure local tests and acquisition feasibility.
2. Build the catalog, signed change boundary and portable admission proofs, then deterministic assignments. Exercise the original worker and independent validation gates.
3. Test accelerated history checks and provider recovery. Measure isolated signed histories separately from synthetic populations.
4. Compare hierarchical reduction and rotating review quorums in an experimental namespace. Keep live approval unchanged.
5. Exercise real CPU lessons and isolated conductors, document measurements, limitations, platform setup and the next reproducible step.

These decisions authorize no migration. Use disposable keys, separate registries, an isolated network seed and previously unused paths and ports. No experiment may write to the existing pilot or read the retired exam.

## Holochain limits and next experiment

The current hApp supports small control records without a DNA replacement. [Admission](DYNAMIC_ENROLLMENT.md) uses 16 partitions per registrar per epoch and one lookup per granted identity. Retries reuse a signature and avoid republishing an already visible identical record. A mailbox rejects 128 or more returned rows. The envelope budget is 16 KiB. Floods can therefore deny service even when no invalid signature is accepted. Sixteen partitions are an interim bound, not a population guarantee. Untrusted profiles still require a broad read with a 10,000-record safety guard. Sampling 16 providers or probes limits fanout only after that read. A partition or slow DHT dependency can delay otherwise valid endorsements.

The [signed-history test](NETWORK_BENCHMARKS.md) reduces repeated queries by verifying cached rows and polling the tip plus rotating historical pages. Keep full verification on cold start. A compact signed anchor needs independently verifiable ancestry, conflict challenges, rollback semantics and explicit authorization. Operators must retain signing decisions. No transport change removes this trust requirement.

The next isolated hApp experiment should implement paged DHT link indexes by epoch and hash prefix, and bounded admission windows before large transfers. Bind each page to its index and reject gaps, conflicting authors and truncated responses. Compare independent Holochain conductors with the same seed across gaps, duplicate links, partition healing and adversarial saturation. Measure bytes, queue lengths, read latency, retry load, memory and disk per actor. Test compatibility of the coordinator update before any rollout. Preserve native bootstrap, relay and conductors. All interparticipant messages, including retries, remain on Holochain.

### Failure observed during admission

In a sequential Holochain drill, five new applicants obtained grants and then disconnected. The sixth registration encountered a native Iroh “peer is marked unresponsive” error during a DHT link read. The harness closed its disposable conductors. No grant was counted for the interrupted attempt. This occurred before the roster size could be tested independently of churn.

Profile and control-index reads now retry at most twice after one- and two-second delays for this specific routing error or an Iroh connection timeout. Invalid tokens, malformed records and conflicting signatures remain errors. No publication is retried by this helper. The bounded delay cannot guarantee recovery during a partition. Run the same drill with `--keep-online` to separate population from departure behavior. Re-test high churn with paged, keyed Holochain lookups before deployment.

### Keyed identity lookup within the existing DNA

The [coordinator](holochain/dna/zomes/coordinator/velveteen_coordinator/src/lib.rs) already writes both a per-ID path and a global directory. The old bridge exposed only `get_all_peer_profiles`. The updated [bridge](holochain/client/bridge.mjs) calls `get_peer_profiles` for the local signer or for verified applicants. It creates a separate local read-only grant for that function, preserving existing signing permissions. The packaged hApp stays unchanged.

An issuer verifies the request domain, issuer, participant signature, shard and epoch before a lookup. It deduplicates IDs, requests batches of at most 16 and verifies the returned author binding. A targeted grant queries only the issuer and the intended applicant's profiles. Conflicting authors are ineligible. A mismatched index or more than 1,024 returned records in a batch fails closed. The cap applies after the native lookup. The coordinator can still retrieve a long per-ID history. Ordinary peer registration, broad discovery and presence sampling still depend on the global directory. This change only reduces the scope of governance and admission reads.

The [keyed lookup drill](evidence/growth-v1/keyed.json) completed in 177.75 seconds on four isolated conductors. Each had a separate owner-only profile credential and retained its original service credential. Both endorsements, the application, the verified grant and nonrenewal propagated through Holochain. This confirms compatibility with the packaged hApp. Timing differences from earlier runs do not establish an efficiency gain. The twelve-conductor trial used the previous global read.
