# Velveteen Network desktop alpha

[Linux downloads](https://diogorafaelamadoalmeida.github.io/velveteen-network/) · [Apple Silicon download](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html) · [Release and SHA-256 checksums](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/tag/v0.1.4-alpha)

## Install and open

Allow several GB of free space for the app, installer and saved checkpoints. The model, evaluation data, Python, PyTorch, Node.js, Holochain 0.7.2, transfer and synchronization hApps and matching client ship together. Local chat works offline. You can also [run one model across computers](#run-one-model-across-computers). The first training session needs internet access to obtain a verified book.

- **Linux x86_64** requires a graphical desktop with glibc 2.34 or newer. Open the `.deb` on Ubuntu or Debian, or the `.rpm` on Fedora, in the system software installer. Choose **Install**, approve the system prompt and open **Velveteen Network** from Applications. Your package manager may fetch missing system libraries and ask you to confirm a locally downloaded package.
- **Apple Silicon** requires macOS 14 or newer. Open the `.dmg`, drag **Velveteen Network** onto **Applications**, eject the image and launch the app from Applications. **Gatekeeper may block first launch.** The app is ad-hoc signed and has no Apple notarization. Check that you trust the source and review [Apple’s guidance for downloaded apps](https://support.apple.com/en-us/102445). Leave system security protections enabled.

**Upgrading from an earlier alpha?** Quit Velveteen Network and keep a private backup of the [whole workspace](#keep-your-workspace-safe). Install the new Linux package over the existing one or replace the Mac app in Applications. Reopen it under the same user account to keep your identity, selected model and signed history. Leave the workspace in place. The update starts with training and peer sharing off.

## Your first local session

The **Local learning storage limit** starts at 2 GiB. If training pauses for storage, stop the session, check free space and select 4 or 8 GiB if appropriate. This preference lasts until the local service restarts. No saved models are removed. A separate 512 MiB store can fill and pause publication while local training continues.

1. **Chat offline.** The app opens with training and peer sharing off every time. A new workspace starts at the same verified step-20 checkpoint as the command-line guide. This small research model can produce incoherent text. Opening the app and chatting do not request books.
2. **Review the source.** Velveteen automatically finds new English books in the machine-readable catalog on PGLAF’s Project Gutenberg mirror. It skips duplicates and looks for metadata listing U.S. public domain status and a single credited creator who died before 1930. Check your local rights before downloading. Historical texts can contain bias. Review the [sources, terms and verification checks](../INTERNET_EDUCATION.md).
3. **Start a session.** Each time you want to train, select the consent box and choose **Train Velveteen now**. Velveteen contacts `gutenberg.pglaf.org` over HTTPS and rechecks the catalog daily while training. The mirror can see your IP address, requested books and request times. In this local mode your prompts and signing keys stay on this computer.
4. **Follow progress.** Your CPU samples passages from one book per round. A round may cover only part of the book. The dashboard shows the title, round, number of new books tried and download or cache status. Velveteen saves each download’s SHA-256 hash locally and verifies the book before reuse. During outages it uses verified cached books or waits and retries. It never falls back to the CC0 sample.
5. **Check the result.** Chat uses the latest model that passes local evaluation on separate data. A completed round can leave the model unchanged. Open **Verified generation history** to see which book contributed to an accepted local training update. Choose **Stop training now** or close the app to end the session.

### Mixture of Experts

Each computer runs the complete decoder, which predicts the next piece of text (a token). An [expert](../EXPERTS.md) is a small neural network that adjusts that prediction. You can train experts without joining a network. Velveteen checks each expert and the combination for improvement on separate text. The dashboard shows how many came from this computer and how many came from peers. Chat runs entirely on your computer with up to eight selected experts and uses up to two per token.

Desktop enables `--experts` by default for local learning and update sharing. For a separate [command-line installation](../README.md#learn-on-one-computer-and-add-peers), add `--experts` to `velveteen serve` with `--evolution-dir`. To exchange experts, also add `--experts` to `velveteen peer run --open-network --evolution`. This peer automatically caches and serves verified expert files while running. Keep the flags on restart.

Desktop enables book discovery by default once you consent. In a source installation, use `--internet-education --discover-books` with `--evolution-dir` to enable the same mode. Using `--internet-education` alone with `--evolution-dir` keeps the original three books.

## Optional Holochain sharing

**Connect to Holochain** asks for confirmation before publishing a signed profile. While connected, the app automatically stores and serves verified expert files, even when training is off. More peers can offer new experts and keep copies available when the original trainer goes offline. Faster learning and better replies are not guaranteed.

The app can publish your new experts and model updates only if you consent to train while connected. Signed updates can include earlier offline learning and reveal information about training data. All communication between participants uses Holochain. Book downloads work independently of peer connectivity.

Choose **Disconnect Holochain** to stop peer exchange. Switching modes closes the current conversation and stops training. Previously shared records can remain on the network. Book discovery works with or without update sharing.

Closing the window stops the desktop services. Training history and model selection persist. Chat transcripts are temporary and do not become training data.

## Run one model across computers

**Distributed model** is a separate, opt-in mode for [splitting a decoder across computers](../MODEL_PARALLEL.md). Model sharding lets each computer store and run part of the same model. Every participant can choose which session to start or join. The app keeps the original local decoder and expert selections in place.

**Review what you share.** Confirming **Join distributed model** publishes a separate signed public profile. All communication between participants goes through Holochain. Your computer converts each prompt into numbers. The starter receives those numbers when you join a session. Other computers may store layers and process intermediate values and gradients that reveal information about prompts, books or other training material. Keep sensitive text out of distributed chat and join only people you trust. Your computer can process requests and help train another participant’s model even when your own training is off.

1. **Start on one computer.** Select **Distributed model**, review the disclosure and choose **Start a model**. The first session loads the packaged checkpoint. Anyone on the distributed network can discover and join it. Choose how much memory to contribute for weights. Computation needs additional working memory. You can chat on this computer alone. Keep it online so others can reach the session.
2. **Join from another computer.** Open **Distributed model** on that computer, wait for sessions to appear and compare the full session ID with the starter’s identity. Choose **Join session** and confirm. Your computer contributes CPU time, memory and storage. Once connected, both computers can chat with the same model.
3. **Choose whether to learn.** Only the starter can initiate training. Choose **Train Velveteen** there to discover and download books from the mirror. The computers work on their assigned layers. Choose **Stop training** to end the run and keep the session open. The book source, privacy and local rights guidance above also applies here.
4. **Leave the session.** Choose **Change session** to switch sessions, or **Return to local mode** to disconnect. You can also close the app. This stops local participation. Other participants may retain shared data. Keep a reachable copy of every layer and the starter online for the session to continue.

**How growth works.** If capacity permits, the model can add one trainable layer for each participating computer above the previous peak. For example, growing from two computers to three can add a layer. Returning to three after a disconnect does not add another. New layers preserve predictions initially. Training can change them. Larger models need more memory, storage and computation, and slow connections can delay every generated token.

## Keep your workspace safe

Desktop uses its own profile. It does not import an existing command-line or pilot installation. To keep using such an installation, follow the [Linux restart guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/#restart) or [Mac restart guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#restart).

| Platform | Default workspace |
| --- | --- |
| Linux | `~/.config/Velveteen Network/workspace` or `$XDG_CONFIG_HOME/Velveteen Network/workspace` |
| macOS | `~/Library/Application Support/Velveteen Network/workspace` |

This directory contains your saved experts, signed selection history, private signing material and, after connection, the conductor data and its generated local passphrase. The optional distributed mode keeps its own identity, Holochain installation, saved model layers and history under `workspace/parallel`. Include this subdirectory in backups. Anyone with access to these files may be able to use your identity. Close the app before a private backup. Keep the whole directory together, protect it with disk encryption and avoid running copies of one identity on different machines. Each additional computer should create its own workspace.

To remove the app, use the Linux software installer or move the Mac app to the Trash. The workspace is separate from the application files. Keep it to retain your progress.

## Building and testing a release

The [native build workflow](../.github/workflows/desktop-alpha.yml) runs by manual dispatch on Ubuntu x86_64 and macOS arm64. It builds with the desktop lockfile and packages a fresh payload from pinned public inputs. It does not publish releases.

- [build_payload.py](build_payload.py) checks the released seed, prepared datasets, runtimes, client and both pinned hApps. [package.py](package.py) builds the Linux installers or signs and packages the Mac application on its native platform.
- [app/main.cjs](app/main.cjs) opens the existing dashboard in a sandboxed Electron window. [runtime.py](runtime.py) owns the local services. Only the supervisor’s own children are stopped on exit.
- The GUI test starts the installed app in a disposable profile, verifies a streamed response, checks the consent box, presses Train and observes a verified book download before stopping. The [runtime test](runtime_smoke.py) uses the installed payload, the approved book mirror and a private loopback network. It checks that the previous consent is rejected, the learner trains on at least three new editions, chat selects an improvement and discovery continues after restart. It also checks Holochain publication, identity continuity, reconnection and shutdown. Switching into distributed mode checks initialization, chat, identity isolation and restoration after returning to local mode. The [three-participant drill](../scripts/ci/run_model_parallel.py) checks layer placement, distributed inference and training, and recovery from a stopped conductor on the same host.
- For release, use the artifacts of one successful run at the intended commit. Compare release asset names, sizes and SHA-256 digests to the tested files, tag that commit, and verify public downloads before deploying the onboarding pages.

Hosted window tests do not simulate macOS download quarantine, a graphical package manager’s trust prompts or participation from independent households.
