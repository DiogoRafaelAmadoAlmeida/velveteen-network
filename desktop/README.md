# Velveteen Network desktop alpha

[Linux downloads](https://diogorafaelamadoalmeida.github.io/velveteen-network/) · [Apple Silicon download](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html) · [Release and SHA-256 checksums](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/tag/v0.1.2-alpha)

## Install and open

Allow several GB of free space for the app, installer and saved checkpoints. The model, evaluation data, Python, PyTorch, Node.js, Holochain 0.7.2, matching hApp and client ship together. Chat works offline. The first training session needs internet access to obtain a verified book.

- **Linux x86_64** requires a graphical desktop with glibc 2.34 or newer. Open the `.deb` on Ubuntu or Debian, or the `.rpm` on Fedora, in the system software installer. Choose **Install**, approve the system prompt and open **Velveteen Network** from Applications. Your package manager may fetch missing system libraries and ask you to confirm a locally downloaded package.
- **Apple Silicon** requires macOS 14 or newer. Open the `.dmg`, drag **Velveteen Network** onto **Applications**, eject the image and launch the app from Applications. **Gatekeeper may block first launch.** The app is ad-hoc signed and has no Apple notarization. Check that you trust the source and review [Apple’s guidance for downloaded apps](https://support.apple.com/en-us/102445). Leave system security protections enabled.

**Upgrading from an earlier alpha?** Quit Velveteen Network and keep a private backup of the [whole workspace](#keep-your-workspace-safe). Install the new Linux package over the existing one or replace the Mac app in Applications. Reopen it under the same user account to keep your identity, selected model and signed history. Leave the workspace in place. The update starts with training and peer sharing off.

## Your first session

The **Local learning storage limit** starts at 2 GiB. If training pauses for storage, stop the session, check free space and select 4 or 8 GiB if appropriate. This preference lasts until the local service restarts. No saved models are removed. A separate 512 MiB store can fill and pause publication while local training continues.

1. **Chat offline.** The app opens with training and peer sharing off every time. A new workspace starts at the same verified step-20 checkpoint as the command-line guide. This small research model can produce incoherent text. Opening the app and chatting do not request books.
2. **Review the source.** Velveteen automatically finds new English books in the machine-readable catalog on PGLAF’s Project Gutenberg mirror. It skips duplicates and looks for metadata listing U.S. public domain status and a single credited creator who died before 1930. Check your local rights before downloading. Historical texts can contain bias. Review the [sources, terms and verification checks](../INTERNET_EDUCATION.md).
3. **Start a session.** Each time you want to train, select the consent box and choose **Train Velveteen now**. Velveteen contacts `gutenberg.pglaf.org` over HTTPS and rechecks the catalog daily while training. The mirror can see your IP address, requested books and request times. Your prompts and signing keys stay on this computer.
4. **Follow progress.** Your CPU samples passages from one book per round. A round may cover only part of the book. The dashboard shows the title, round, number of new books tried and download or cache status. Velveteen saves each download’s SHA-256 hash locally and verifies the book before reuse. During outages it uses verified cached books or waits and retries. It never falls back to the CC0 sample.
5. **Check the result.** Chat uses the latest model that passes local evaluation on separate data. A completed round can leave the model unchanged. Open **Verified generation history** to see which book contributed to an accepted local training update. Choose **Stop training now** or close the app to end the session.

Desktop enables book discovery by default once you consent. For a separate [command-line installation](../README.md#learn-on-one-computer-and-add-peers), use `--internet-education --discover-books` with `--evolution-dir` to enable the same mode. Using `--internet-education` alone with `--evolution-dir` keeps the original three books.

## Optional Holochain sharing

**Connect to Holochain** asks for confirmation before publishing a signed profile. If you then start training, signed model updates can include earlier offline learning and reveal training information. All communication between participants uses Holochain. Book downloads work independently of peer connectivity.

Choose **Disconnect Holochain** to stop peer exchange. Switching modes closes the current conversation and stops training. Previously shared records can remain on the network. Book discovery works in either mode.

Closing the window stops the desktop services. Training history and model selection persist. Chat transcripts are temporary and do not become training data.

## Keep your workspace safe

Desktop uses its own profile. It does not import an existing command-line or pilot installation. To keep using such an installation, follow the [Linux restart guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/#restart) or [Mac restart guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html#restart).

| Platform | Default workspace |
| --- | --- |
| Linux | `~/.config/Velveteen Network/workspace` or `$XDG_CONFIG_HOME/Velveteen Network/workspace` |
| macOS | `~/Library/Application Support/Velveteen Network/workspace` |

This directory contains private signing material and, after connection, the conductor data and its generated local passphrase. Anyone with access to these files may be able to use your identity. Close the app before a private backup. Keep the whole directory together, protect it with disk encryption and avoid running copies of one identity on different machines. Each additional computer should create its own workspace.

To remove the app, use the Linux software installer or move the Mac app to the Trash. The workspace is separate from the application files. Keep it to retain your progress.

## Building and testing a release

The [native build workflow](../.github/workflows/desktop-alpha.yml) runs by manual dispatch on Ubuntu x86_64 and macOS arm64. It builds with the desktop lockfile and packages a fresh payload from pinned public inputs. It does not publish releases.

- [build_payload.py](build_payload.py) checks the released seed, prepared datasets, runtimes, client and hApp. [package.py](package.py) builds the Linux installers or signs and packages the Mac application on its native platform.
- [app/main.cjs](app/main.cjs) opens the existing dashboard in a sandboxed Electron window. [runtime.py](runtime.py) owns the local services. Only the supervisor’s own children are stopped on exit.
- The GUI test starts the installed app in a disposable profile, verifies a streamed response, checks the consent box, presses Train and observes a verified book download before stopping. The [runtime test](runtime_smoke.py) uses the installed payload, the approved book mirror and a private loopback network. It checks that the previous consent is rejected, the learner trains on at least three new editions, chat selects an improvement and discovery continues after restart. It also checks Holochain publication, identity continuity, reconnection and shutdown.
- For release, use the artifacts of one successful run at the intended commit. Compare release asset names, sizes and SHA-256 digests to the tested files, tag that commit, and verify public downloads before deploying the onboarding pages.

Hosted window tests do not simulate macOS download quarantine, a graphical package manager’s trust prompts or participation from independent households.
