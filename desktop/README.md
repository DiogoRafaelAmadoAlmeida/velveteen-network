# Velveteen Network desktop alpha

Version 0.1.16-alpha keeps [network retention](../MODEL_PARALLEL.md#network-retention) goals across updates and brief disconnections. A refusal stays linked to the revision that failed. [Upgrade active readers first](../MODEL_PARALLEL.md#safe-upgrade-on-linux-and-macos), then the computer catching up. Back up each workspace separately with the app closed. Leave the lagging computer connected so it can check newer models independently.

[Linux downloads](https://diogorafaelamadoalmeida.github.io/velveteen-network/) · [Apple Silicon download](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html) · [Release and SHA-256 checksums](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/tag/v0.1.16-alpha)

The Linux and macOS apps open in their own window. Every conversation uses **Online chat** with the shared model. **Use public text only.** You decide whether to join each time you launch the app. You can compare [**Network generation** and **Local generation**](#run-one-model-across-computers) without starting the book reader.

## Install and open

Allow several GB of free space for the app, installer and saved checkpoints. The model, evaluation data, Python, PyTorch, Node.js, Holochain 0.7.2, transfer and synchronization hApps and matching client ship together. No external browser or command line is required. A new workspace needs internet access for the first book. This small research model can produce incoherent replies.

- **Linux x86_64** requires a graphical desktop with glibc 2.34 or newer. Open the `.deb` on Ubuntu or Debian, or the `.rpm` on Fedora, in the system software installer. Choose **Install**, approve the system prompt and open **Velveteen Network** from Applications. Your package manager may fetch missing system libraries and ask you to confirm a locally downloaded package.
- **Apple Silicon** requires macOS 14 or newer. Open the `.dmg`, drag **Velveteen Network** onto **Applications**, eject the image and launch the app from Applications. **Gatekeeper may block first launch.** The app is ad-hoc signed and has no Apple notarization. Check that you trust the source and review [Apple’s guidance for downloaded apps](https://support.apple.com/en-us/102445). Leave system security protections enabled.

**Upgrading from an earlier alpha?** Quit Velveteen Network and keep a private backup of the [whole workspace](#keep-your-workspace-safe). Install the new Linux package over the existing one or replace the Mac app in Applications. Reopen it under the same user account to keep your identity, selected model and signed history. Earlier local training workspaces stay on disk. The shared model has its own identity and history. Velveteen never automatically publishes your earlier local checkpoints.

## Run one model across computers

1. Review the disclosure each time you open the app. **Join Velveteen Network** publishes a signed profile and connects you to the shared model through Holochain. Choose **Quit** to leave without joining.
2. **Use public text only.** Other participants can see intermediate values and gradients that may reveal prompts or training text. Velveteen excludes chat messages from training. While connected, your computer contributes memory, storage and CPU time, including computation for other readers. Choose **Disconnect and quit** or close the app to stop participating. Copies of weights and signed records can remain on other computers.
3. Press **Enter** or choose **Send prompt** to send. Press **Shift+Enter** for a new line. Before each reply, Velveteen checks for updates to the [shared model](../MODEL_PARALLEL.md). It verifies signatures, checks the weights and tests the model on separate passages. Chat uses the latest fully verified generation available. For versions in the same generation, it prefers lower loss on those passages, then more layers, then the smaller revision ID. Each reply stays on one revision.
4. If no other computers are online, yours can still answer using the saved shared layers or the packaged checkpoint on first use. All layers must be available and fit in memory. Other computers can reconnect automatically, so keep using public text even when you’re alone.
5. With **model sharding**, each computer above the previous peak can add one trainable layer if space permits. New layers preserve predictions initially. Extra capacity can also keep backup copies. Slow connections can delay every token.

**Network generation** shows the highest generation in the shared model’s signed history that this computer has verified. **Local generation** identifies the model selected here for chat, even when other computers run some of its layers. If you see **Network generation 12** and **Local generation 11**, your computer has checked the newer history but cannot yet reach or verify all the weights for generation 12. Discovery takes time. Disconnected computers can see different values.

A new computer starts at **0** with the packaged seed. Leave both computers connected to the same network while the new one discovers a peer and checks its signed history. You can leave training off. A reachable peer can supply that history even when it lacks some weights. If the connection drops, Velveteen can reuse verified records while the app stays open.

Upgrade all participating computers and keep each existing workspace. After joining, allow time for **Synchronizing…** to clear and compare the local and network generation counters. One active reader can supply lessons to the group. Multiple active readers can take turns proposing lessons. A missed reply can leave an offline computer in the count for up to 75 seconds.

## Train on public books

**Mixed curriculum.** Choose **Train** and leave **Include six other subjects** checked to alternate book passages with mathematics, science, Python, languages, dialogue and reasoning, and dated contemporary knowledge. These [bundled lessons](../INTERNET_EDUCATION.md#mixed-curriculum) use original public examples and sourced facts. Your book resumes at the saved passage. Uncheck the option for books only. Once enabled, the additional performance checks remain in place.

The book reader starts off. To let this computer download books, choose **Train**, review the notice and confirm. **Stop training** turns off this reader. The computer can still help others train while connected. Learning can continue if another reader is active and every layer is available. If all readers stop, new lessons pause.

Velveteen looks for new English books on PGLAF’s Project Gutenberg mirror over HTTPS. It rechecks the machine-readable catalog daily while training, skips duplicates and [screens each book’s metadata](../INTERNET_EDUCATION.md) for U.S. public domain status. Check your local rights before downloading. Historical texts can contain bias. The mirror can see your IP address, requested books and request times.

The reader works through one book at a time in short passages. It revisits previously sampled books from the beginning and saves its position after each decision. It checks reserved passages separately without training on them. You can stop and resume in the same workspace.

**Book progress** advances even when Velveteen rejects an update. The **Accepted updates** counter shows how many attempts improved the model on a separate test. Watch **Learning rate** to see how the reader adjusts the size of each update. See [how reading and learning work](../INTERNET_EDUCATION.md#reading-progress-and-chat).

The next round starts as soon as any upload and required checks finish. There is no routine cooldown, so your CPU may stay busy. During outages, the reader reuses verified cached books or retries later. Bundled lessons can continue during retries. It never falls back to the CC0 sample. Training can also pause if memory, storage or a required layer is unavailable.

## Set this computer’s limits

Under **This computer**, select a value and choose **Apply** beside it. The app remembers the two limits separately. Neither setting reserves space in advance.

- **Cached weights in RAM** controls how much model data stays ready in memory. Choose in 2 GiB steps up to this computer’s maximum. A 16 GiB computer offers 2, 4, 6, 8, 10, 12, 14 and 16 GiB. If the detected maximum is between steps, it appears as the last choice. Velveteen keeps your current allowance until you change it. Computation, the operating system and other apps need additional RAM.
- **Weights on disk** covers saved model shards, backups and temporary training weights. The largest choice includes space already used by those weights plus available space on that drive, rounded down to whole GiB. Keep space free for books, signed history, Holochain and other files.

To make room for a new update, select **Review disk limit** and increase the disk allowance. Changing 8 GiB to 16 GiB leaves RAM unchanged. A waiting reader can resume when there is room. An idle reader stays off. Choose **Stop training** before changing RAM or reducing the disk limit. A smaller limit must still fit existing weights.

**Freed since launch** shows separate totals for discarded temporary weights and superseded solo weights. When both the reader and worker run this update, rejected attempts release their temporary weights automatically. Older clients may still save rejected weights. The published v0.1.16-alpha keeps every previously saved weight, including unclassified files that might be peer backups. Check **Pool backups** before leaving. A remaining computer needs access to a complete copy of every layer to continue alone.

**Solo weight cleanup is automatic.** After a new solo update is saved and verified, Velveteen permanently removes weights it can identify as belonging only to the previous solo version. It keeps the seed, selected weights, signed history, reading progress, peer replicas and existing archives. This applies to new installations and upgrades even if cleanup was previously off. You can’t restore deleted versions from the signed history alone.

## Learning Health

**Shared learning** shows this computer’s book or unit, completed lessons since launch and work it performs for other readers. It also shows each connected computer’s last reported progress. [See how progress is counted](../MODEL_PARALLEL.md#how-progress-is-counted).

In v0.1.16-alpha, **Online · Catch-up** means computers on the current revision can keep training while others verify it. The connected count includes computers catching up. The layer map covers the computers using the current revision. Upgrade each participant in place to see when a peer is checking weights, retrying, waiting for disk space or keeping its earlier model after a failed check. See [asynchronous catch-up](../MODEL_PARALLEL.md#asynchronous-catch-up).

**Learning Health → Network progress** shows verified updates and signed reports of attempts, accepted steps, active training time and improvement. Other participants can retain and relay these totals after you disconnect. Reports start with the first lesson on v0.1.13-alpha or later. Upgrading again keeps those totals. Detailed reading positions stay local.

Open [Adaptive reading](../MODEL_PARALLEL.md#adaptive-reading) inside Learning Health to see the last step’s context and the loss reduction per hour for recent books and subjects. The reader uses a small share of training time for retries and spaced review. These steps can improve the model while the book progress counter stays in place.

Expand **Learning Health** above chat to inspect the last 30 model updates, training efficiency on this computer and subject checks for the selected weights. The panel explains each measurement and reports [automatic layer tests](../MODEL_PARALLEL.md#automatic-layer-tests) after sustained slow progress. The test runs during training. Stop training also cancels it. Only a passing test can trigger expansion from a plateau. The app can show earlier evaluation scores from your history. Timing measurements start with the first attempt on a version that records them.

## Legacy browser workflows

The [command-line installation](../README.md#learn-on-one-computer-and-add-peers) retains an independent local learner. For automatic discovery, add `--internet-education --discover-books` to `velveteen serve` with `--evolution-dir`. Using `--internet-education` alone with `--evolution-dir` keeps the original three books.

For local experts, add `--experts` to that server command. To exchange experts, also add `--experts` to `velveteen peer run --open-network --evolution`. This peer automatically caches and serves verified expert files while running. Keep the flags on restart. These commands apply only to the separate browser workflow.

## Keep your workspace safe

Desktop uses its own profile. It does not import an existing command-line or pilot installation. To keep using such an installation, follow the [Linux restart guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/#restart) or [Mac restart guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#restart).

| Platform | Default workspace |
| --- | --- |
| Linux | `~/.config/Velveteen Network/workspace` or `$XDG_CONFIG_HOME/Velveteen Network/workspace` |
| macOS | `~/Library/Application Support/Velveteen Network/workspace` |

The workspace includes private signing material and the conductor’s generated local passphrase. The shared model keeps its identity, Holochain installation, saved layers and signed history under `workspace/parallel`. Include this subdirectory in backups. Anyone with access to these files may be able to use your identity. Close the app before a private backup. Keep the whole directory together, protect it with disk encryption and avoid running copies of one identity on different machines. Each additional computer should create its own workspace.

To remove the app, use the Linux software installer or move the Mac app to the Trash. The workspace is separate from the application files. Keep it to retain your progress.

### Restore full weights before a downgrade

The v0.1.17-alpha source [permanently removes superseded shared weights](../MODEL_PARALLEL.md#distributed-weight-cleanup) after local verification. Joining starts this process. **Current model copies** describes redundancy across active participants. The shared store keeps no historical rollback copies. Older software can read the remaining full current layers and original signed history but cannot use the new local measurements. Downgrading cannot recover retired weights.

The command below applies **only** to leftover `.vd1` files from the earlier unpublished compression preview. A regular upgrade from v0.1.16-alpha needs no manual conversion. To expand surviving preview files before downgrading, allow enough free space and disk limit for their full representations plus one temporary layer. Quit the app and stop any separate readers. From the updated checkout with its Python dependencies installed, choose the correct path for your account.

Linux

```bash
workspace="${XDG_CONFIG_HOME:-$HOME/.config}/Velveteen Network/workspace"
```

macOS

```bash
workspace="$HOME/Library/Application Support/Velveteen Network/workspace"
```

On either platform run

```bash
PYTHONPATH=src .venv/bin/python -m velveteen.weight_archive --restore "$workspace"
```

The command takes the workspace locks, reconstructs one layer at a time and verifies the durable full file before removing its compressed representation. It leaves the selection, identity, signed records and retention settings untouched. If interrupted or out of space, keep both formats and retry with the updated code. Resolve any integrity or lock errors before continuing. Only reopen the workspace in old software after a successful restore. Check the revision and all seven subject scores again.

## Building and testing a release

The [native build workflow](../.github/workflows/desktop-alpha.yml) runs by manual dispatch on Ubuntu x86_64 and macOS arm64. It builds with the desktop lockfile and packages a fresh payload from pinned public inputs. It does not publish releases.

- [build_payload.py](build_payload.py) checks the released seed, prepared datasets, runtimes, client and both pinned hApps. [package.py](package.py) builds the Linux installers or signs and packages the Mac application on its native platform.
- [app/main.cjs](app/main.cjs) opens the existing dashboard in a sandboxed Electron window. [runtime.py](runtime.py) owns the local services. Only the supervisor’s own children are stopped on exit.
- The GUI test opens the installed app in a disposable profile. The [runtime test](runtime_smoke.py) uses the installed payload and a private loopback network. Separate compatibility checks exercise earlier local learning and transfer workflows. The [three-participant drill](../scripts/ci/run_model_parallel.py) checks layer placement, distributed inference and training, and recovery from a stopped conductor on the same host. Two more isolated installations then train one shared model, disconnect the first conductor, advance the model on the survivor and verify convergence on return. A separate disposable reader checks the six bundled subjects, seven retention scores, automatic solo cleanup and saved Learning Health measurements across a restart. It also exercises longer context and runs a real layer comparison after a simulated plateau.
- For a release, review the successful run on both platforms. Include its URL and the exact version in `desktop/releases/<version>.md`. Dispatch the [draft workflow](../.github/workflows/desktop-draft.yml) from main with that build’s run ID and full commit hash. The [staging check](stage_release.py) verifies the workflow origin and archived assets, compares the Linux packages and checks the bundled project files. It stages the original installers and SHA256SUMS in an unpublished prerelease at the tested commit.
- Compare all four draft asset names, sizes and digests against the workflow and check the target commit before publishing. Verify the public tag, downloads and checksum file before deploying the onboarding pages. The build and draft workflows never publish a release automatically.

Hosted window tests do not simulate macOS download quarantine, a graphical package manager’s trust prompts or participation from independent households.
