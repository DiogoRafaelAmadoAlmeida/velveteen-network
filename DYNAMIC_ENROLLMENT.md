# Join an existing educational network

Schema 4 is experimental. The existing pilot has **not** migrated. A network must already have approved the transition below. Enrollment gives a participant permission to submit learning updates. The two original voters retain exclusive power to approve generations. There is no public enrollment server.

For the isolated [prefix-index experiment](SHARDED_DISCOVERY.md), both validators must explicitly endorse the index version and registrar replica count. Its new DNA supports paged admission, keyed registration and threshold grants. The commands below describe the historical packaged hApp. Do not mix the two cells, tokens, signing decisions or registries.

The separate [open-prefix rehearsal](OPEN_TRAINING.md) adds an explicit schema 5 delegation to the signed enrollment transition. Its private lab uses three signatures from four designated registrars for a lease. The same keys can review work only through the separate committee charter. Automatic grants are limited to the disposable test setup. A lease never starts the optimizer or guarantees a slot.

## New participant

1. Complete steps 01 and 05 on [Linux](https://diogorafaelamadoalmeida.github.io/velveteen-network/#install-linux) or [Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#install-macos). Use the installation's trusted network settings, including the existing educational network seed and original schema 3 policy pin `PIN`. A trust pin is the SHA-256 digest of the canonical policy, prefixed with `sha256:`. An arbitrary peer or DHT search cannot authenticate a first trust root. If your installation lacks a trusted pin, stop before joining.
2. Follow [first installation](CONTINUOUS_EDUCATION.md#first-installation-only). Create and bind a fresh local identity with `velveteen peer join`, then prepare the two holdouts. Skip **Validator setup**. Never reuse the pilot directory. Keep the token, key and journals on this machine.
3. Discover the signed transition via the local Holochain app. The command checks the pin and both original signatures, then creates a local policy cache without overwriting an existing file. Retry after gossip if either signature is missing. All network commands default to local conductor ports 8906 and 8907. Override with `--admin-port` and `--app-port` if needed.

```sh
. .venv/bin/activate
E=artifacts/education
velveteen identity show --key "$E/agent.ed25519"
python scripts/enroll.py discover --pin "${PIN:?}" --token "$E/app.token" --output "$E/policy.json"
```

4. [Start the services](CONTINUOUS_EDUCATION.md#start-the-services). Leave training off. After V0, the peer verifies signed history, fetches the latest approved checkpoint through Holochain remote calls and inherits the signed curriculum. Check the generation, model ID and approved input count. A stale network view can hide a newer generation. At V0 a local verified seed is required. Set `G` to the verified **parent** generation and `AGENT` to the public ID shown above.
5. In another activated terminal with the same local settings, publish the signed request. The result names the assigned issuer. No request or grant files are exchanged.

```sh
E=artifacts/education
python scripts/enroll.py request --policy "$E/policy.json" --generation "${G:?}" --key "$E/agent.ed25519" --token "$E/app.token"
```

6. After the [issuer](#designated-issuer) accepts the request, verify the grant. Allow time for DHT propagation. The worker discovers the same proof automatically.

```sh
python scripts/enroll.py verify --policy "$E/policy.json" --generation "${G:?}" --agent "${AGENT:?}" --token "$E/app.token"
```

7. Review [the reader catalog and privacy implications](INTERNET_EDUCATION.md). Connect Holochain in the local dashboard, accept sharing and click **Train Velveteen now**. Expand **Training activity and retention**. A local publication counts toward progress only after incorporation into a generation signed by both validators. **Stop training now** persists across restarts. Wait for confirmation before resuming.
8. The default lease covers 32 parent generations in aligned epochs measured from the transition. Repeat steps 5–6 at renewal. Missing proof pauses training while synchronization continues. Never create a replacement identity to renew.

## Designated issuer

Use a distinct registered non-voting key and the issuer's own conductor and cache. Discover the authorized policy as above. Set `ISSUER_KEY` to the local path of that key. Inspect all 16 application partitions at the current epoch. Each request must match a unique signed profile, its Holochain author, assigned issuer, network and epoch. The first keyed lookup creates a separate local mode-600 signing credential ending in `.profiles-v1.token`, limited to the existing profile read function. Keep it private with the original credentials.

```sh
E=artifacts/education
for shard in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
do
  python scripts/enroll.py pending --policy "$E/policy.json" --generation "${G:?}" --key "${ISSUER_KEY:?}" --token "$E/app.token" --shard "$shard"
done
```

Apply your network's vetting rules. Select an eligible `AGENT` from the verified results. This operation signs and posts one grant through Holochain. Retrying the same application reuses the journaled proof.

```sh
python scripts/enroll.py grant --policy "$E/policy.json" --generation "${G:?}" --key "${ISSUER_KEY:?}" --token "$E/app.token" --agent "${AGENT:?}"
```

To stop future renewals, publish a signed notice. An already issued lease remains valid through its epoch. A compromised key may remain usable until expiry. The journal has no automatic reinstatement procedure.

```sh
python scripts/enroll.py revoke --policy "$E/policy.json" --generation "${G:?}" --key "${ISSUER_KEY:?}" --token "$E/app.token" --agent "${AGENT:?}"
```

## Explicit validator transition rehearsal

Use an isolated, fully verified network. Stop learners at a common approved parent **before** any child submission or inventory. Preserve the old directories, journals and policies. Each original validator independently constructs the proposal from local settings and Holochain-bound registrar IDs. Set `R` to the original registry, `VKEY` to the original local validator key and `T` to a new directory. Repeat `--issuer` for several registrars. The pin command reads the original registry. Proposal and inspection files stay local.

```sh
E=artifacts/education
mkdir -p "${T:?}"
python scripts/enroll.py pin --registry "${R:?}"
python scripts/enroll.py propose --registry "$R" --issuer "${ISSUER:?}" --duration 32 --quota 256 --rate-seconds 3600 > "$T/change.json"
python scripts/enroll.py inspect --proposal "$T/change.json"
```

Review every field, especially the original pin, parent, generation, catalog, issuers and limits. Set `DIGEST` to the inspected proposal digest only after approval. Each validator posts its endorsement. Discover and stage only after both are visible.

```sh
python scripts/enroll.py endorse --registry "$R" --proposal "$T/change.json" --digest "${DIGEST:?}" --key "${VKEY:?}" --token "$E/app.token"
python scripts/enroll.py discover --pin "${PIN:?}" --token "$E/app.token" --output "$T/policy.json"
python scripts/enroll.py stage --registry "$R" --policy "$T/policy.json" --destination "$T/active.json"
```

Use new registry, cache, shared, incoming, rounds, material, status and policy paths for the new service. Reuse the enrolled app, identity and adjacent journals on each validator. Staging references the existing immutable active checkpoint, so retain its storage. Verify the digest and active model before fresh consent. Never run old and new workers concurrently. Old schema 3 clients can verify only through the activation parent. This upgrade requires coordination once. Later admissions leave existing policies unchanged.

Before signing, leave an unwanted proposal unused. After endorsement, the key journal prevents a competing transition or an incompatible child approval on that parent. Keep old data for local inspection or rollback. There is no automatic downgrade, alternate charter or rescue vote. A split endorsement requires recovery. Never erase a journal to resolve it.

## Authority and limits

Issuer selection hashes the original policy and participant ID over a sorted list of 1–64 non-voting issuer IDs. The adjacent `.enrollment.sqlite3` journal serializes duplicate requests and enforces a rolling issuance budget, by default 256 grants per hour per issuer. Preserve it with the key. A dishonest issuer could overissue or disregard a refusal. Key grinding and multiple real-world identities remain possible. Older charters without a signed time period keep their original per-epoch quota.

The original schema 3 roster of two to eight identities remains part of the trust history. New schema 4 leases do not extend that list. Schema 4 still accepts at most eight updates per approved generation. The open experiment has no fixed total contributor roster. Its one-to-three-person work pages can split across many prefixes, while issuance budgets, expiry, saturated keys, finite collection time and available reviewers limit participation. Renewals also consume issuance capacity. See [scalability](SCALABILITY.md).

In the original schema 4 flow the signed lease travels within the dataset source string and approved education evidence. Both validators reconstruct assignments. Control records cannot count as generation votes. Saturation fails closed. Initial trust, independent vetting, grant issuance and renewals still require operator involvement.

## Test boundary

[Nine new contributors](evidence/growth-v1/nine-grants.json) each verified an independent grant on an unchanged policy with twelve live conductors on one machine. [Measurements and the failed churn run](NETWORK_BENCHMARKS.md#admission-measurements) distinguish concurrent profile visibility from training throughput. A separate [five-peer training trial](evidence/growth-v1/training.json) exercised a fresh late grant, actual internet acquisition, validator recovery and approved V3 inheritance.
