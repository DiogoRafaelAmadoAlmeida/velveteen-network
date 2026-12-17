# Independent-device rehearsal

**Physical acceptance is outstanding.** Local conductors, CI runners and owner-authorized devices are three different environments. A localhost run on two laptops with no common Holochain network also fails to establish an exchange. Record a separate result for physical devices on distinct internet connections.

## Prepare each machine

1. Confirm the owner has authorized this test on this device. Use a fresh private workspace, independent installation and locally held identity. Keep any pilot registry, seed, keys, journals, sandbox, data, ports and service configuration intact.
2. Follow steps 01 and 05 on [Linux x86_64](https://diogorafaelamadoalmeida.github.io/velveteen-network/#install-linux) or [native Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#install-macos). Use a native arm64 shell on the Mac. Install the same approved revision on both. Use the existing environment when already installed.
3. In the repository, choose a new path below the ignored `work/` directory on each device. The [preflight](scripts/physical_preflight.py) checks for an unused path and creates nothing. The default 4 GiB free-space threshold is a local check. Set `--min-disk-mib` for the expected checkpoint cache, model copies, optimizer state and sandbox growth.

```sh
. .venv/bin/activate
git rev-parse HEAD
git status --short --branch
python scripts/physical_preflight.py --destination work/physical-rehearsal
python scripts/ci/verify_education_evidence.py
python scripts/ci/verify_growth.py
```

The check reports the platform class, locked runtime, executable versions, local client, bundle hash, path and storage checks. It does not disclose machine identifiers, dimensions of the host, app IDs or credentials. Add `--expect linux-x86_64` or `--expect macos-arm64` to enforce a target. By default it checks the packaged synchronization hApp. For an explicitly authorized alternate test bundle supply both `--happ` and its previously reviewed `--sha256`. A self-computed digest of an unknown file cannot authenticate it.

An optional check uses the installed local Holochain admin client to confirm an exact enabled app on an **isolated** conductor. Supply the intended sandbox's admin port and ID. This only inspects the enabled app list. No identity, token or cell is created. The destination remains an unused scratch location.

```sh
python scripts/physical_preflight.py --destination work/next-rehearsal \
  --admin-port "${TEST_ADMIN_PORT:?}" --app-id "${TEST_APP_ID:?}"
```

## Run the available educational lifecycle

Use the [service guide](CONTINUOUS_EDUCATION.md) and [enrollment guide](DYNAMIC_ENROLLMENT.md) with the authorized isolated educational network's settings. Keep the approved original policy pin, native Holochain bootstrap and relay configuration and network seed fixed. Use independent local storage and loopback ports. Do not copy identity files, grants, training bundles, checkpoint directories or registries between devices. The app interface, admin interface and dashboard remain on each device's loopback address.

Start an authorized network and let the existing workers approve at least two genuine learning generations. On a new machine create a new local identity, bind it with Holochain, verify both policy endorsements and request enrollment. Confirm the newest **observed** approved model, educational stage and cursors have been inherited. The joining learner must start from that model without replaying earlier training. Confirm publisher consent before choosing **Train Velveteen now**. Keep the services running while refreshing and closing the browser. Confirm that work is published and incorporated under the policy in force.

Verify the selected local model after each checkpoint, using the local policy and registry from this machine. `PIN` is the trusted original schema 3 policy digest. `MINIMUM` is the earliest approved height expected at this observation. Use zero only for an intentional seed check.

```sh
python scripts/verify_device.py --policy "${LOCAL_POLICY:?}" --registry "${LOCAL_REGISTRY:?}" \
  --pin "${PIN:?}" --minimum "${MINIMUM:?}"
```

The [device verifier](scripts/verify_device.py) reads local files only. It accepts canonical schema 3 or 4 policies and schema 5 `ParallelRegistry.export()` policies discovered locally under the same trust root. It checks signatures through the selected tip, curriculum transitions and the actual checkpoint weights. It refuses incompatible policies, a stale selection below the specified height, and a rollback behind local signed history. The file budgets are 64 KiB for the policy and 128 MiB for this diagnostic's local registry. It cannot establish DHT completeness or prove independently owned hardware. Compare generation, parent, model ID, canonical weight hash, policy digest, educational digest and approved inputs. Per-host checkpoint IDs can differ. Keep local observations private unless specifically cleared for a report.

## Join an open training trial

The [open training host](OPEN_TRAINING.md) can use a private loopback Kitsune port or an authorized private Holochain bootstrap and Iroh relay. Only the same-host network has been exercised. The experimental registrars automatically verify the structure and author binding of applications from disposable participants. They cannot establish that each key represents a different person. Use only a controlled test network. Keep the network seed private and never reuse a pilot identity. The later three-round exercise uses the older synchronization hApp.

1. Complete steps 01 and 05 on the chosen platform. Follow the [isolated build instructions](SHARDED_DISCOVERY.md#isolated-build-verification-and-rollback) and [prepare the three offline readers](INTERNET_EDUCATION.md#prepare-offline-readers-for-open-training). In the activated project environment, check the exact sharded bundle expected by [the host](scripts/ci/run_parallel.py). Stop on any failed check.

```sh
python scripts/physical_preflight.py --destination work/open-learner \
  --happ work/discovery-build/velveteen_sharded_v1.happ \
  --sha256 7e7da381c8f1531a8a5d3b552bc1cc23472b61c97211a81595199f6dc377264e
```

2. Use a running trial started with `--open-bundle` and `--rounds 0`. The original trainers must opt in on their own dashboards. Wait for the first certified generation, V1 or later. Keep the founders’ original schema 3 policy digest (`PIN`, including `sha256:`), trial network seed (`NETWORK_SEED`) and native Kitsune port (`KITSUNE_PORT`) from trusted local setup. The policy pin authenticates the founding authority. The network seed selects the DNA network. Never import another participant’s token, key, policy files, assignments, registry or weights.

3. On this same host use a separate Holochain terminal in the project root. Choose unused ports and a fresh `work/open-cell`. The bootstrap and relay use the same local Kitsune base URL. Iroh adds its relay path. Leave this new conductor running.

```sh
. .venv/bin/activate
project="$PWD"
native="http://127.0.0.1:${KITSUNE_PORT:?}/"
mkdir -p work
mkdir -m 700 work/open-cell && cd work/open-cell && mkdir conductors && \
hc sandbox --force-admin-ports=28630 generate \
  --app-id velveteen_network --network-seed "${NETWORK_SEED:?}" \
  --root "$PWD/conductors" --directories local --run=28631 --in-process-lair \
  "$project/work/discovery-build/velveteen_sharded_v1.happ" network \
  --bootstrap "$native" quic "$native"
```

4. In a separate terminal at the project root, activate the environment and set `PIN`, `ALICE` and `READERS` as above. First check that the app list contains `velveteen_network enabled`. Only then issue its local token and run the [standalone trainer](scripts/ci/join_open.py). The launcher creates the private `work/open-learner` directory itself. It checks the original policy pin and both endorsements through Holochain before binding a new signing identity. This registration publishes a signed public profile. Training starts disabled.

```sh
. .venv/bin/activate
node holochain/client/check-apps.mjs 28630
velveteen peer issue-token --admin-url ws://127.0.0.1:28630 --app-id velveteen_network \
  --app-port 28631 --output work/open-cell/app.token
python scripts/ci/join_open.py --root work/open-learner \
  --admin-port 28630 --app-port 28631 --token work/open-cell/app.token \
  --pin "${PIN:?}" --dashboard-port 8031 --alice "${ALICE:?}" --readers "${READERS:?}"
```

5. Open [this trainer’s dashboard](http://127.0.0.1:8031/), review sharing and choose **Train Velveteen now**. The trainer verifies the visible signed history, obtains a [three-of-four grant](OPEN_ADMISSION.md) and requests the latest observed approved checkpoint through Holochain. Keep an authorized provider online. A pending grant, incomplete history or missing provider can delay progress. Open **Training activity and retention**. Check **Model proof** and the installed generation. When assigned, follow **Work ID**, **Local steps** and **Approval**. A submitted update awaits committee review. The incorporated count describes the whole generation. Attributing an update to this trainer also requires its signed group decision and inclusion in the certified tree.
6. Choose **Stop training now** to pause. Closing a tab or interrupting the process preserves the last saved consent. To restart, keep the same conductor, local key, journals and material. Repeat only the `python scripts/ci/join_open.py` command with `--resume` added. Renew an expired local token for the same app if needed. A different conductor author or trust pin fails the resume check.

The [published V1 record](evidence/open-prefix-v1/native.json) covers ten Linux conductors on one host. A [later growth trial](evidence/open-prefix-v1/hosted-growth.json) added two new learners after V1 and verified their participation in V2. Use the [pinned replay commands](OPEN_TRAINING.md#native-holochain). Without a trusted original policy digest, replay trusts the report's own policy. These records cannot verify a new learner, sustained operation or an independent computer. Record those outcomes separately.

### Open training across authorized computers

This procedure awaits a physical test. Every operator needs step 1 above and the same verified experimental bundle. Configure a new private Holochain network seed of the form `parallel-` followed by 32 random lower-case hex digits. Set `BOOTSTRAP` and `RELAY` to the approved native HTTPS base URLs, each ending with a slash. They go only to Holochain. Keep the dashboard and local conductor interfaces bound to loopback. Do not copy model files, messages, credentials, registries or participant directories between computers.

On the host, activate the project environment, set `ALICE` and `READERS` to the verified local paths and run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=2
export PYTHONPATH="$PWD/scripts/ci:$PWD/src"
python scripts/ci/run_parallel.py --root work/open-physical-host --port 28520 \
  --alice "${ALICE:?}" --readers "${READERS:?}" --workers 2 --rounds 0 \
  --open-bundle holochain/experimental/velveteen_sharded_v1.happ \
  --late-mode external --native-bootstrap "${BOOTSTRAP:?}" --native-relay "${RELAY:?}" \
  --network-seed "${NETWORK_SEED:?}"
```

The host provides two initial learners, the founders and four reviewers. Each learner starts stopped. Opt in on both local dashboards and wait for V1. Establish the original trust pin independently on each joining device. On each additional machine follow step 3 above, omitting the `native=` line and replacing the final arguments with `--bootstrap "${BOOTSTRAP:?}" quic "${RELAY:?}"`. Follow steps 4–6 on that same machine. The external trial has no population target and requires manual consent. A learner that misses a signed plan can offer work for a later generation.

Check the inherited checkpoint and curriculum, personal inclusion proof at a later approved generation, identical certified hashes on both machines and persistent Stop. Record timings separately per machine. A shared generation alone cannot establish overlapping optimizer work across independent clocks. Repeat with another fresh learner while keeping the same network active. All four reviewers still run on the initial host. Independent reviewer deployment and recovery after losing the host remain separate gates.

## Additional schema 5 acceptance

The [host](scripts/ci/run_parallel.py) supports an external late participant and a [standalone device](scripts/ci/join_parallel.py) supports the V2-to-V3 exercise. A same-host rehearsal uses `--late-mode standalone` with the [local instructions](PARALLEL_TRAINING.md#reproduce-the-local-checks). It starts an unregistered conductor for the newcomer. The participant command independently authenticates the pinned policy and dual-signed charter, creates the local identity, verifies its Holochain profile and obtains all cumulative learning through Holochain.

The following two-device procedure is for an explicitly authorized test network only. Do not run it on the live pilot or point a load trial at public development services. It requires two authorized installations and reachable, operator-controlled native Holochain bootstrap and Iroh relay infrastructure. Keep the network seed and original trust pin in the trusted installation configuration. Never send a lease, identity, committee decision, checkpoint or assignment through a separate channel. This procedure tests a remote contributor. All reviewers remain on the host. A later test must distribute the reviewer roles as well.

1. On both machines use the same reviewed checkout, environment and pinned synchronization hApp. Run the preflight above. Prepare the [three verified local readers](INTERNET_EDUCATION.md#reproduce-the-offline-comparison). Set `ALICE` to the prepared Alice directory and `READERS` to the parent of the other prepared reader directories. Use the same newly provisioned private test seed, formatted as `parallel-` followed by 32 random lower-case hex digits. Set `BOOTSTRAP` and `RELAY` to the approved native HTTPS base URLs, each ending in a slash.
2. On the first machine run the host below. Both original validators must delegate using Holochain. The host displays the original policy digest for checking against the test installation's trust settings. Keep the host running throughout. There is a bounded collection window for the new participant, so have the second operator ready.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=2
export PYTHONPATH="$PWD/scripts/ci:$PWD/src"
python scripts/ci/run_parallel.py --root work/physical-host --port 28520 \
  --alice "${ALICE:?}" --readers "${READERS:?}" --workers 4 --rounds 3 \
  --late-mode external --native-bootstrap "${BOOTSTRAP:?}" --native-relay "${RELAY:?}" \
  --network-seed "${NETWORK_SEED:?}"
```

3. On the authorized second machine use a new isolated conductor terminal. Leave this command running. Do not reuse the identity from a previous rehearsal.

```sh
. .venv/bin/activate
project="$PWD"
mkdir -p work
mkdir -m 700 work/physical-cell
cd work/physical-cell
mkdir conductors
hc sandbox --force-admin-ports=28620 generate \
  --app-id velveteen_network --network-seed "${NETWORK_SEED:?}" \
  --root "$PWD/conductors" --directories local --run=28621 --in-process-lair \
  "$project/holochain/happ/velveteen_sync.happ" network \
  --bootstrap "${BOOTSTRAP:?}" quic "${RELAY:?}"
```

4. On that same second machine use another terminal in the checkout. Activate the existing virtual environment, set `PIN` to the independently trusted original policy digest and use the local app token only. The launcher's one author-freshness check still scans the old hApp's profile index. Subsequent identity checks use keyed lookups. A missing profile in an incomplete view alone cannot establish global uniqueness.

```sh
velveteen peer issue-token --admin-url ws://127.0.0.1:28620 --app-id velveteen_network \
  --app-port 28621 --output work/physical-cell/app.token
python scripts/ci/join_parallel.py --root work/physical-learner \
  --admin-port 28620 --app-port 28621 --token work/physical-cell/app.token \
  --pin "${PIN:?}" --dashboard-port 8030 --alice "${ALICE:?}" --readers "${READERS:?}"
```

5. Wait for the trusted V2 metadata and the dashboard address. Open the local dashboard at `http://127.0.0.1:8030/`, review what is shared and choose **Train Velveteen now**. Check membership and the V2 installation before the first optimizer step. Use **Stop training now** to cancel. The launcher will not request fresh consent on its own. A cancellation can prevent V3 or leave the window waiting. The disposable exercise ends with verified V3 and durable Stop. This command has a finite horizon and requires a fresh workspace for a different rehearsal.
6. On the host, require a verified V3 containing exactly one new external contributor. The host writes only local observations in `host-observations.json`. It must never read the other computer's measurement or use a local wall clock to claim simultaneous remote execution. Confirm the second machine independently reports V2 inheritance, signed publication, V3 installation and Stop. Preserve local evidence and shutdown only the test services. Keep physical acceptance open until the exercises below have been documented across independent devices.

| Exercise | Evidence needed on authorized devices |
| --- | --- |
| Join during collection | Original policy pin, two endorsements, independent Holochain admission and first inherited generation. No seed or history reset. |
| Train and reduce | Observer-verified overlap across groups, distinct eligible authors, signed receipts for at least nine genuine updates and remote sums reconstructed by independent reviewers. |
| Finalize | Matching root and final certificates, independent holdout gates, approved curriculum progression, exact canonical IDs and model weights on all observers. |
| Lose a device | Stop only the disposable worker after its lease begins. Observe expiration, a certified new owner, exactly one incorporation and a single cursor advance. Restore the original and reject stale publication. |
| Interrupt delivery | Interrupt a checkpoint pull and a temporary reviewer. Resume from verified chunks on an authorized alternate provider. Wait if quorum is lost. No timeout grants alternative finality. |
| Reconnect and stop | Miss several approvals, recover only the required weights and verified state, then resume eligible training. Confirm **Stop training now** persists after restart and permits ordinary sync and inference. |
| Separate connections | Repeat with independent access networks. Preserve native Holochain routing. Verify that neither dashboard nor admin ports were exposed. |

Monotonic timestamps only compare directly within one clock domain. For distinct machines use a common Holochain observer of signed start/end events with bounded timing uncertainty, or independently calibrated intervals whose uncertainty still leaves real overlap. Record the observation method, count, duration, revision, software versions, roles, disagreements and censored attempts. Never include a private key, app token, passphrase, raw log, learner dataset, private evaluation material or identifying host path. End the trial by stopping its isolated services and retaining only authorized recovery state.
