# Velveteen Network desktop alpha

[Linux downloads](https://diogorafaelamadoalmeida.github.io/velveteen-network/) · [Apple Silicon download](https://diogorafaelamadoalmeida.github.io/velveteen-network/macos.html) · [Release and SHA-256 checksums](https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/tag/v0.1.0-alpha)

## Install and open

Allow several GB of free space for the app, installer and saved checkpoints. The model, datasets, Python, PyTorch, Node.js, Holochain 0.7.2, matching hApp and client ship together.

- **Linux x86_64** requires a graphical desktop with glibc 2.34 or newer. Open the `.deb` on Ubuntu or Debian, or the `.rpm` on Fedora, in the system software installer. Choose **Install**, approve the system prompt and open **Velveteen Network** from Applications. Your package manager may fetch missing system libraries and ask you to confirm a locally downloaded package.
- **Apple Silicon** requires macOS 14 or newer. Open the `.dmg`, drag **Velveteen Network** onto **Applications**, eject the image and launch the app from Applications. **Gatekeeper may block first launch.** The app is ad-hoc signed and has no Apple notarization. Check that you trust the source and review [Apple’s guidance for downloaded apps](https://support.apple.com/en-us/102445). Leave system security protections enabled.

## Your first session

1. Ask a question in the chat window. The bundled research model is small and can produce incoherent text. It starts from the same verified step-20 checkpoint as the command-line guide.
2. To learn on this computer, review the training consent and select **Train Velveteen now**. The app uses the bundled sample and evaluates proposed improvements on separate data. Chat uses the latest model accepted on this computer. Some training sessions leave the previous model selected.
3. For optional sharing, choose **Connect to Holochain** and review the confirmation. Connecting publishes a signed profile and enables peer exchange. If you then start training, signed updates can include earlier offline learning and reveal training information. Participant communication uses Holochain exclusively. Public test infrastructure and other online peers may be unavailable.
4. Choose **Work offline** to disconnect. Switching modes closes the current conversation and stops training. Previously shared records can remain on the network. The app always opens offline with training off.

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
- The GUI test starts the installed app with a disposable profile and verifies a streamed chat response. The [runtime test](runtime_smoke.py) uses the installed payload and a private loopback network to check learning, checkpoint selection, Holochain registration, reconnection, identity continuity and shutdown.
- For release, use the artifacts of one successful run at the intended commit. Compare release asset names, sizes and SHA-256 digests to the tested files, tag that commit, and verify public downloads before deploying the onboarding pages.

Hosted window tests do not simulate macOS download quarantine, a graphical package manager’s trust prompts or participation from independent households.
