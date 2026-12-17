# Velveteen Network desktop alpha

[Linux downloads](https://diogorafaelamadoalmeida.github.io/velveteen-network/) · [Apple Silicon download](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html) · [Release and SHA-256 checksums](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/tag/v0.1.1-alpha)

## Install and open

Allow several GB of free space for the app, installer and saved checkpoints. The model, evaluation data, Python, PyTorch, Node.js, Holochain 0.7.2, matching hApp and client ship together. Chat works offline. The first training session needs internet access to obtain a verified book.

- **Linux x86_64** requires a graphical desktop with glibc 2.34 or newer. Open the `.deb` on Ubuntu or Debian, or the `.rpm` on Fedora, in the system software installer. Choose **Install**, approve the system prompt and open **Velveteen Network** from Applications. Your package manager may fetch missing system libraries and ask you to confirm a locally downloaded package.
- **Apple Silicon** requires macOS 14 or newer. Open the `.dmg`, drag **Velveteen Network** onto **Applications**, eject the image and launch the app from Applications. **Gatekeeper may block first launch.** The app is ad-hoc signed and has no Apple notarization. Check that you trust the source and review [Apple’s guidance for downloaded apps](https://support.apple.com/en-us/102445). Leave system security protections enabled.

**Upgrading from the first alpha?** Quit Velveteen Network and keep a private backup of the [whole workspace](#keep-your-workspace-safe). Install the new Linux package over the existing one or replace the Mac app in Applications. Reopen it under the same user account to keep your identity, selected model and signed history. Leave the workspace in place. The update starts with training and peer sharing off.

## Your first session

1. **Chat offline.** The app opens with training and peer sharing off every time. A new workspace starts at the same verified step-20 checkpoint as the command-line guide. This small research model can produce incoherent text. Opening the app and chatting do not request books.
2. **Choose whether to train.** Review the consent, select the box and choose **Train Velveteen now**. Each training session checks the Project Gutenberg mirror at `gutenberg.pglaf.org` over HTTPS, even with a full cache. The mirror can see your IP address, the requested books and request times. Your prompts and signing keys stay on this computer.
3. **Follow progress.** Your CPU trains on verified copies of *Alice’s Adventures in Wonderland*, *McGuffey’s Second Eclectic Reader* and *Three hundred Aesop’s fables* in rotation. Velveteen downloads missing books as needed and shows the book, round and cache status. If the mirror is unavailable, verified cached books remain usable. If none are available, training waits and retries automatically. It never falls back to the CC0 sample. Review the [sources, terms and verification checks](../INTERNET_EDUCATION.md).
4. **Check the result.** Chat uses the latest model that passes local evaluation on separate data. A completed round can leave the model unchanged. Open **Verified generation history** to see which book contributed to an accepted local training update. Choose **Stop training now** to end the session.

## Optional Holochain sharing

**Connect to Holochain** asks for confirmation before publishing a signed profile. If you then start training, signed model updates can include earlier offline learning and reveal training information. All communication between participants uses Holochain. Book downloads work independently of peer connectivity.

Choose **Disconnect Holochain** to stop peer exchange. Switching modes closes the current conversation and stops training. Previously shared records can remain on the network. A new training session still checks the book mirror.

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
- The GUI test starts the installed app in a disposable profile, verifies a streamed response, checks the consent box, presses Train and observes a verified book download before stopping. The [runtime test](runtime_smoke.py) uses the installed payload, the approved book mirror and a private loopback network. It checks all three books, chat selection, cached training, Holochain publication, identity continuity, reconnection and shutdown.
- For release, use the artifacts of one successful run at the intended commit. Compare release asset names, sizes and SHA-256 digests to the tested files, tag that commit, and verify public downloads before deploying the onboarding pages.

Hosted window tests do not simulate macOS download quarantine, a graphical package manager’s trust prompts or participation from independent households.
