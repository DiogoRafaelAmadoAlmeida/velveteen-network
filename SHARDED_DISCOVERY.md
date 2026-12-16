# Experimental Holochain discovery v1

The prefix index is a separate DNA for isolated networks. It adds a coordinator, an integrity-checked entry and link type, and a dedicated local signing grant. The existing packaged network, learning and synchronization hApps keep their original hashes. The standard peer still uses its existing discovery functions. Selecting an index in a new enrollment charter does not migrate a running conductor or substitute a new validator policy.

## Query and consistency model

A logical application address commits to the policy digest, epoch and primary registrar. The key is the applicant's SHA-256 identity. A reader starts at hexadecimal prefix `0` and stores the returned cursor separately for each logical address. Prefixes `0` through `f` are the first level of a tree. Each physical base is derived from both the logical address and prefix. The full digest after `sha256:` is the Holochain link tag. The integrity zome checks that the key matches the prefix, the link points to a valid immutable action, and the linked item's author, address and routing tag agree. A valid routing link alone confers no membership.

* Each write checks the current cell. At eight visible links, later writers descend by one more nibble, preserving prior entries in place. A concurrent split at dispatch returns backpressure. Recheck before retrying. An uncertain write is never silently replayed.
* Each read queries a single physical base and tag prefix inside the coordinator. It counts links first and retrieves at most 16 linked entry bodies of at most 4,096 bytes each. A count above 16 returns an overflow flag before any body fetch. A count/fetch race above 16 also returns overflow. The next cursor subdivides the tag range on that same base, then visits the physical child buckets. An overloaded exact 256-bit key fails closed. No population directory is downloaded or sliced in the bridge.
* Sorting and identity deduplication apply to the bounded page. Equal keys with inconsistent content or authors fail closed. A link whose target is unavailable or a count larger than the visible link set leaves the cursor pending. The caller must retry that page. Truncated and misrouted responses are rejected. An issuer rechecks the exact branch, including its ancestors, before signing.
* A persistent client caches up to 32 nonempty, fully retrieved pages. The coordinator compares the exact sorted set of link action hashes before skipping entry reads. A same-size replacement does not match. Negative results are never cached as proof of absence. Read-only retries use the existing bounded transient routing retry helper.
* Sweep the tree repeatedly. A cursor is a traversal position, never a proof of completeness or a total order over concurrent authors. A record appearing behind a cursor becomes visible on a later pass after propagation. Use separate retry queues for persistently missing branches. An issuer's SQLite journal makes duplicate grants idempotent and enforces the signed rate budget.

Holochain 0.7.2 has no native `LIMIT` on `LinkQuery`. Its `count_links` implementation can exchange matching action hashes and materialize matching link metadata inside the conductor. The application bounds entry retrieval and avoids broad directory queries. It **cannot guarantee a constant byte bound inside the conductor** for maliciously concentrated writes, very large disconnected bursts, or a hot per-agent profile history. The split threshold is an honest-writer policy, not a DHT-wide atomic counter. Deliberate key squatting can deny service. Investigate authenticated per-writer rate limits, additional time partitions and native bounded link iteration before any public deployment. No alternate participant transport is authorized.

## Authority, failover and admission

Both original validators sign the exact charter including `prefix_index_v1`. Each issuer has a local journal. Issuance alone grants no generation vote. The identity hash selects a primary in the sorted ring and either zero, two or three following registrars, wrapping at the end. Every designated registrar reads the primary's shared **Holochain** address and independently vets the same signed and author-bound application. No primary process is required for a replica to read that address. The set stays fixed across epochs so waiting for a rotation cannot bypass a journaled refusal.

| Signed replica count | Required signatures | Offline tolerance | Assumption for refusal to block future grants |
| --- | --- | --- | --- |
| 1 | 1 | 0 | Honest designated issuer |
| 3 | 2 | 1 | All three follow the journal protocol |
| 4 | 3 | 1 | At most one equivocating issuer |

A refusal is effective for future unsigned epochs after a refusal quorum has journaled the decision. Already issued proofs remain valid until their epoch ends. A refusal quorum and any future grant quorum must intersect in an honest signer under the table's assumptions. Do not pre-sign future epochs. Each registrar must verify the active parent before selecting the generation. Refusal notices are evidence of local decisions. An incomplete view cannot establish that a refusal does not exist. Replays across networks or epochs, duplicate signers and insufficient proofs are rejected. Additional issuers increase capacity, subject to overlapping replica sets, their individual budgets and vetting. Neither admission nor hardware grants voting power. Key grinding and Sybil attacks remain possible.

The same prefix index supports separate parent-bound provider and contribution announcements. `authorized_page` checks the epoch proof, author binding and identifier before returning at most the configured number of transfer candidates. This is a prefilter. Consumers still need the exact signed manifest, tensor checks, independent evaluation and proper transfer authority. The earlier [single-page schema 5 trial](PARALLEL_TRAINING.md) uses the packaged synchronization hApp. The standard peer loop remains unchanged.

The [open-prefix rehearsal](OPEN_TRAINING.md) combines the sharded hApp with separately authorized committee training. The proposer sweeps signed capacity offers, checks author bindings and leases, and subdivides the visible offers into smaller work pages. Incomplete linked targets require another sweep. An applicant reads its certified path, while reviewers check child commitments. Discovery alone cannot certify an allocation or establish that all peers were visible.

While the DHT propagates, a bound author can also return a recently published signed control row through the existing Holochain inventory signal. The optional cache holds up to 64 rows of at most 16,384 bytes each for five minutes. A separate rate-limited queue serves these public hints. A miss or timeout returns no evidence. Checkpoint and artifact access remains separately authorized.

An [open checkpoint provider](src/velveteen/open_transfer.py) caches up to 128 recently verified Holochain authors and separately tracks up to 128 active author and model pairs. Eviction removes the cached permission. A requester can supply a fresh inventory ticket for verification against its author binding and eligibility at the requested checkpoint. The ticket is a lookup hint and cannot authorize a private training update.

The [admission and scheduling integration tests](tests/test_shard_schedule_integration.py) exercise a real dual-endorsed 3-of-4 issuer policy with its primary absent. Two workers reserve 14 windows. Delayed or duplicate pages cannot manufacture eligibility. Late workers preserve prior reservations, and nested prefix reuse is rejected. The tests script the Holochain view and perform no training or activation. The single-issuer native discovery measurement below is a separate experiment.

## Measured single-host rehearsal

On 16 December 2026 three isolated Linux conductors ran the experimental hApp over a private Kitsune bootstrap and Iroh relay. One applicant posted a request and verified the issuer's lease 42.851 seconds later. The duplicate grant was suppressed. The proof applied at generation 31 and expired at 32. The third conductor verified an authorized provider. Nine synthetic announcements from that same applicant filled one physical bucket and its first populated child. The observer initially saw empty pages. It later read eight parent entries and one child entry, 121.033 seconds after the final announcement. The applicant then observed the issuer's signed nonrenewal. Total elapsed time including startup was 476.623 seconds.

Other lab conductors were starting on the same host. Logs included transient SQLite lock errors and gossip timeouts. The elapsed times describe one run under that load. An earlier attempt ended before enrollment because a relay URL already included the path that Iroh appends. Both native services now receive the loopback base URL. There was no training, cross-device test or live multi-issuer failover in this rehearsal. The larger index and quorum tests use simulated views.

The [reviewed public evidence](evidence/parallel-v1/discovery.json) records the exact runner digest and the revision containing it, plus the hApp digest. The runner was launched from a working tree. At that revision it recorded observation of nonrenewal. Its public signed decision was recovered after shutdown from the disposable issuer's durable record. The current runner includes this receipt from the applicant's Holochain view. The offline check verifies the two endorsements, grant, expiration and signed refusal. It checks consistency of the observations but cannot authenticate timings or reconstruct traffic.

```sh
. .venv/bin/activate
python scripts/ci/verify_discovery.py
```

## Isolated build, verification and rollback

Use the repository's [Holochain build prerequisites](holochain/README.md), Python environment and installed Node dependencies. Use fresh output directories under ignored `work/`. Test the legacy and opt-in feature sets separately. Do not pack over any tracked manifest or bundle.

```sh
. .venv/bin/activate
cargo test --locked --workspace
cargo test --locked --workspace --features sharded-v1
python -m pytest -q tests/test_sharded_discovery.py tests/test_enrollment.py
python scripts/ci/build_discovery.py work/discovery-build
```

For the isolated native trial, run the private Kitsune launcher in a separate terminal. This uses Holochain's own loopback bootstrap and embedded Iroh relay. Pick unused ports. The trial refuses an existing output directory and stops only the sandboxes it starts.

```sh
cargo run --locked --manifest-path scripts/ci/local-kitsune/Cargo.toml -- 36598
```

```sh
. .venv/bin/activate
python scripts/ci/run_discovery.py --bootstrap 36598 --port 35500 --root work/discovery-run --bundle work/discovery-build/velveteen_sharded_v1.happ
python scripts/ci/verify_discovery.py work/discovery-run/result.json
```

Stop the temporary launcher after all isolated trials using it have finished. The trial uses a random network seed, one issuer, one applicant and one observer. Two disposable original signatures form the local bootstrap trust fixture. The extra nine test records are synthetic announcements by one writer. They are never counted as nine participants, applications or learning updates.

For rollback, stop only the experimental cells and keep their tokens, authority journals and caches separate. Verify the three packaged hApp hashes and replay the original signed evidence. Resume the original installation using its unchanged seed, credentials, policy and verified registry. There is no cross-DNA migration of signed history in this drill. Never run two lineages with the same authority keys or use rollback to bypass a signing decision.

## Operator commands for a new isolated charter

Use an isolated installation of the sharded hApp, a fresh local token and a signing identity created for this test network. Do not point these commands at the pilot. Follow the [validator rehearsal](DYNAMIC_ENROLLMENT.md#explicit-validator-transition-rehearsal) with the signed option `--prefix-replicas 4` and at least four distinct `--issuer` arguments, or `--prefix-replicas 1` for the single-issuer drill. Bind every identity on its own conductor. The commands below assume the example local ports 8906 and 8907 and existing isolated paths.

```sh
python scripts/enroll.py bind-sharded --key "${KEY:?}" --token "${TOKEN:?}"
python scripts/enroll.py request --policy "${POLICY:?}" --generation "${G:?}" --key "$KEY" --token "$TOKEN"
```

Each designated issuer sweeps each assigned primary from cursor `0`, passing the returned `next_cursor` on the following call. Reset the cursor for a new epoch. Independently vet each returned identity before granting. The applicant verifies the collected proof on its own conductor. `revoke` records one issuer's nonrenewal decision. Use distinct issuers to reach the applicable threshold.

```sh
python scripts/enroll.py pending --policy "${POLICY:?}" --generation "${G:?}" --primary "${PRIMARY:?}" --cursor "${CURSOR:-0}" --key "${ISSUER_KEY:?}" --token "${TOKEN:?}"
python scripts/enroll.py grant --policy "$POLICY" --generation "$G" --agent "${AGENT:?}" --key "$ISSUER_KEY" --token "$TOKEN"
```

```sh
python scripts/enroll.py verify --policy "${POLICY:?}" --generation "${G:?}" --agent "${AGENT:?}" --token "${TOKEN:?}"
```
