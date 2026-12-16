# Independent-device rehearsal

**Physical acceptance is outstanding.** Local conductors, CI runners and owner-authorized devices are three different environments. A localhost run on two laptops with no common Holochain network also fails to establish an exchange. Record a separate result for physical devices on distinct internet connections.

## Prepare each machine

1. Confirm the owner has authorized this test on this device. Use a fresh private workspace, independent installation and locally held identity. Keep any pilot registry, seed, keys, journals, sandbox, data, ports and service configuration intact.
2. Follow step 01 on [Linux x86_64](https://diogorafaelamadoalmeida.github.io/velveteen-network/#install-linux) or [native Apple Silicon](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#install-macos). Use a native arm64 shell on the Mac. Install the same approved revision on both. Use the existing environment when already installed.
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

## Additional schema 5 acceptance

The [schema 5 harness](scripts/ci/run_parallel.py) provisions a **single host** with disposable actors. It cannot by itself run this independent-device procedure. Do not point it at either physical pilot. A distributed deployment needs the authorized test network, a per-device launcher and the explicit [committee transition](PROTOCOL_TRANSITIONS.md). Until that configuration is available on independently authorized hosts, mark this category blocked. A successful schema 4 run establishes only schema 4 behavior.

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
