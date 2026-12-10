# Velveteen Network

Velveteen is an open research project for building a small decentralized language model from random initialization and studying how independently operated devices can evolve compatible model branches. A Holochain hApp coordinates provenance, peer identity bindings, and contribution metadata; an HTTPS peer service transfers signed update bundles directly between opted-in agents. No pretrained model, pretrained weights, hosted model API, Ollama, or llama.cpp is used.

The first implementation is a CPU-first research prototype. It contains an independently trained byte-level BPE tokenizer, a hand-written decoder-only Transformer in PyTorch, a local next-token training loop, safe tensor checkpoints, and a reproducible dataset preparation command. The first run uses a small original CC0 text fixture to validate the pipeline; it is not evidence of useful general language ability.

**Pilot onboarding:** [open the public join guide](https://diogorafaelamadoalmeida.github.io/velveteen-network/). The dashboard and Holochain credentials stay local to each participant's computer. The guide is public, but the current contribution sync endpoint is private to the project's Tailscale network; ask the project owner for tailnet access before attempting to join or upload updates.

## Current status

The local Phase 1 proof of concept, browser dashboard/API, local signed contributions, and Holochain peer transport are implemented. The dashboard can train a signed update on the participant's own machine and upload it to the shared HTTPS peer endpoint after explicit consent. `velveteen peer join` binds a local Ed25519 signing identity to the local Holochain agent and shared endpoint; private keys and app tokens remain on that machine. A public onboarding page and downloadable seed checkpoint are available, but this remains a technical research pilot rather than a one-click install: participants must set up a Holochain conductor and the matching hApp, use the pilot Holochain network, and configure local dataset and API paths. A same-host smoke round completed with two temporary conductors; operation between separate machines remains unverified. The pilot peer endpoint is available only within the project's Tailscale tailnet. The tiny seeded model is an experiment and will not perform like a modern chatbot. See PROGRESS.md for measured results and remaining work.

## Quick start

Requirements: Python 3.12 or newer, a C/C++ runtime supported by PyTorch, and the CPU PyTorch wheel and its runtime dependencies.

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.lock
    python -m pip install -e .

Prepare the bundled original fixture:

    velveteen prepare-dataset data/examples/seed.txt data/processed/seed --source "Velveteen original seed fixture" --license CC0-1.0

Train the tokenizer and a small randomly initialized model:

    velveteen train --dataset data/processed/seed --output artifacts/seed-run --steps 20 --vocab-size 320

Generate a short sample:

    velveteen generate --run artifacts/seed-run --prompt "Velveteen Network"

## Local dashboard and API

Start the browser dashboard with the local checkpoint:

    velveteen serve --run artifacts/seed-run --port 8000

Open <http://127.0.0.1:8000>. Stop the server with Ctrl-C. The server verifies and loads the checkpoint at startup, binds only to `127.0.0.1`, and uses Python's standard-library HTTP server; no additional package is required. Prompts are processed locally. The conversation transcript stays in browser memory and is not saved by the server.

To connect the dashboard to Holochain, install the matching hApp on the local conductor and issue an app token. Start the dashboard with a local identity file path (it can be created by the dashboard), the local conductor settings, and a prepared dataset:

    velveteen peer issue-token --admin-url ws://127.0.0.1:8888 --app-id velveteen_network --output artifacts/holochain.token
    velveteen serve --run artifacts/seed-run --contribute-dataset data/processed/my-data --identity artifacts/agents/my-agent.ed25519 --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --peer-endpoint-url https://localhost-0.tail023305.ts.net:8443

In the dashboard, click **Create identity & connect**. If the configured identity file does not exist, the local server creates a mode-600 Ed25519 key. The button then connects to the local Holochain app and publishes the profile to the shared endpoint. No private key or app token is sent to the browser. The HTTPS certificate is verified with the system CA store; `velveteen peer join --tls-fingerprint ...` is available for endpoints using a certificate without a trusted CA. The Holochain profile may take up to the peer polling interval to appear at the upload service.

The dashboard action trains from the configured prepared dataset and the loaded checkpoint on the local CPU, then uploads a signed Safetensors delta and publishes public dataset/training metadata. The user must check the sharing consent box before starting. Raw dataset text is not uploaded; model updates may still reveal information about training data. Uploaded updates remain separate for review and are not automatically aggregated into a global model. This action is available only when the dashboard was started with all contribution settings.

The conversation panel shows **Nodes connected**: this peer service plus trusted peers in closed mode, or discovered peer services in open mode, that answered an authenticated status request and are using the same base checkpoint. Participants who use only the shared hub are not counted as separately reachable peer services. The number does not count all Holochain profiles or indicate that optimizer steps are running. The peer service writes this status to `artifacts/peer-node/network-status.json`; the dashboard reads that same path by default. If you choose another path, pass it to both `velveteen peer run --network-status-file ...` and `velveteen serve --network-status-file ...`.

The dashboard offers a chat-style view, but the model is only trained for next-token prediction, not conversation. Its short smoke-training run can produce incoherent replies. The browser sends the recent transcript with each request; generation uses only the last tokens that fit the checkpoint's context window. Starting a new conversation clears the browser transcript.

The JSON API is served from the same origin:

- `GET /api` lists endpoints and limits.
- `GET /api/health` reports the loaded checkpoint, model configuration, and `network.connected_nodes` (`0` when the peer node is offline or its status expires).
- `POST /api/chat` accepts `{"message":"...","history":[]}` and returns a generated `reply`.
- `POST /api/generate` accepts `{"prompt":"..."}` and returns generated `text`.
- `GET /api/peer` reports whether the configured local Holochain app has a joined peer profile.
- `POST /api/peer/join` creates or loads the configured local signing key and publishes its Holochain-bound peer profile after an explicit dashboard action.
- `GET /api/training` reports contribution setup and local training status.
- `POST /api/training` starts local training only when sent `{"confirm_share":true}`.

Generation options such as `max_new_tokens`, `temperature`, `top_k`, `top_p`, and `seed` are optional on both POST endpoints. Request sizes and token counts are bounded. The server does not enable CORS or listen on a network interface.

## Collaborative training prototype

The local collaboration workflow lets each agent fine-tune the same parent checkpoint on a prepared local dataset, export a signed Safetensors delta bundle, and let an aggregator combine compatible updates.

Create an Ed25519 identity on each participant machine. Keep the private key private and share only the displayed agent ID:

    velveteen identity create --output artifacts/agents/agent-a.ed25519
    velveteen identity show --key artifacts/agents/agent-a.ed25519

Each participant starts from the same base checkpoint and uses a prepared dataset with source and license metadata:

    velveteen contribute --base-run artifacts/seed-run --dataset data/processed/agent-a --identity artifacts/agents/agent-a.ed25519 --output artifacts/contributions/agent-a --name agent-a --steps 10 --seed 41

Exchange the complete contribution directory, which contains `manifest.json` and `update.safetensors`. The manifest signature binds the public-key identity, parent checkpoint, model configuration, tokenizer, dataset provenance hashes, training metadata, and delta hash. Treat update bundles as potentially sensitive: model updates can reveal information about their training data.

The aggregator verifies each signature, requires an explicit `--trusted-agent` allowlist, checks parent/config/tokenizer compatibility and tensor bounds, computes a deterministic uniform mean, then evaluates the candidate against a prepared validation dataset. It writes a new checkpoint branch without overwriting the parent:

    velveteen aggregate --base-run artifacts/seed-run --contribution artifacts/contributions/agent-a --contribution artifacts/contributions/agent-b --trusted-agent AGENT_A_FULL_ID --trusted-agent AGENT_B_FULL_ID --evaluation-dataset data/processed/holdout --output artifacts/rounds/round-0001

Replace the two example allowlist values with the full agent IDs printed by `velveteen identity show` for the corresponding keys.

By default, aggregation rejects a candidate whose validation loss regresses by more than 2% relative to the parent. Passing the gate is not proof of general improvement, safety, or resistance to poisoning.

## Holochain peer transport

Peer transport requires a running Holochain 0.7.2 conductor with the Velveteen hApp installed on every participant, plus Node.js 20 or newer. All participants must use the same hApp/DNA and the same Holochain bootstrap and relay services. The DHT carries public peer endpoints, TLS fingerprints, signed identity bindings, and contribution metadata. Model update files stay outside Holochain and travel over HTTPS. Pilot joiners can point their profiles to the shared upload/download endpoint, so they do not have to open an inbound port on their own machines. A same-host smoke round with two independent conductors completed discovery, signed HTTPS transfer, and aggregation; operation across separate machines and production Holochain infrastructure remain unverified.

Build the hApp and install the Node bridge dependency:

    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown --offline
    hc dna pack holochain/dna
    hc app pack holochain/happ
    npm ci --prefix holochain/client

Install the resulting `holochain/happ/velveteen_network.happ` on each conductor and enable its app and admin WebSocket interfaces. Then issue an app token; use the actual WebSocket URLs configured for that conductor:

    velveteen peer issue-token --admin-url ws://127.0.0.1:8888 --app-id velveteen_network --output artifacts/holochain.token

Create an HTTPS certificate and key for a stable hostname or IP address that other participants can reach. A self-signed certificate is acceptable because the profile publishes its SHA-256 fingerprint and downloaders pin it:

    openssl req -x509 -newkey rsa:3072 -nodes -keyout artifacts/peer.key -out artifacts/peer.crt -days 365 -subj "/CN=your-reachable-hostname"

Create an Ed25519 agent identity and share its displayed ID with the participants who should be trusted:

    velveteen identity create --output artifacts/agents/agent-a.ed25519
    velveteen identity show --key artifacts/agents/agent-a.ed25519

Start the peer service. Replace the URL and trust IDs with addresses and IDs for your network. The first run publishes the identity binding; the service refreshes expiring profile entries and polls for updates. In the default closed mode, the node only accepts agent IDs supplied with `--trusted-agent`. You may omit that option while waiting for collaborators; the node publishes its profile but rejects peer requests until trusted IDs are configured:

    velveteen peer run --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --bind 0.0.0.0 --port 8443 --advertise-url https://your-reachable-hostname:8443 --tls-certificate artifacts/peer.crt --tls-private-key artifacts/peer.key --identity artifacts/agents/agent-a.ed25519 --base-run artifacts/seed-run --shared-dir artifacts/peer-shared --incoming-dir artifacts/peer-incoming --trusted-agent sha256:PEER_AGENT_ID

For an experimental open-membership peer, omit `--trusted-agent` and add `--open-network`:

    velveteen peer run --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --bind 0.0.0.0 --port 8443 --advertise-url https://your-reachable-hostname:8443 --tls-certificate artifacts/peer.crt --tls-private-key artifacts/peer.key --identity artifacts/agents/agent-a.ed25519 --base-run artifacts/seed-run --shared-dir artifacts/peer-shared --incoming-dir artifacts/peer-incoming --open-network

Open mode accepts signed requests from any valid peer profile returned by this Holochain DHT and automatically downloads compatible contributions for local review. It does not merge or adopt updates; aggregation still requires explicit agent IDs and local evaluation. The service caps active requests at 64, times out idle sockets after 30 seconds, limits each signed peer to 120 requests per minute, and caps incoming downloads per cycle and on disk. Contribution metadata and published peer profiles are public, and model updates may reveal information about their training data. Only enable open mode when you intend to share these artifacts and can operate the public endpoint safely. This experimental mode is not a one-click join service. The completed two-conductor smoke round used closed mode on one host; public open joining across separate machines remains unverified.

To join the shared HTTPS endpoint without hosting a peer server on every volunteer machine, install the same hApp and create a local signing identity, then publish its profile:

    velveteen identity create --output artifacts/agents/my-agent.ed25519
    velveteen peer join --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --identity artifacts/agents/my-agent.ed25519 --endpoint-url https://localhost-0.tail023305.ts.net:8443

The host peer must be running in `--open-network` mode. Uploading requires a discovered Holochain profile and a contribution with the same parent checkpoint as the hub. The hub validates the signature, content ID, agent identity, parent checkpoint, and transfer bounds before storing the update. It serves the content-addressed update to other joined agents. Profile discovery can lag by one peer polling interval.

The peer service serves an authenticated `/v1/status` endpoint and writes the dashboard's live node count to `artifacts/peer-node/network-status.json` by default. A peer counts only if it responds over its Holochain-published, certificate-pinned HTTPS endpoint and reports the same base checkpoint. In closed mode, the count only includes allowlisted peers; in open mode, it checks all discovered peer profiles.

The shared pilot host runs in `--open-network` mode. Keep its process running; volunteer machines using the shared endpoint do not need an inbound HTTPS port. Operators who run their own peer service must keep that process running and make its advertised HTTPS port reachable.

After training a contribution from the common base checkpoint, upload the signed files to the HTTPS endpoint in the local Holochain profile, then publish metadata:

    velveteen contribute --base-run artifacts/seed-run --dataset data/processed/agent-a --identity artifacts/agents/agent-a.ed25519 --output artifacts/contributions/agent-a --name agent-a --steps 10 --seed 41
    velveteen peer publish --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --bundle artifacts/contributions/agent-a --base-run artifacts/seed-run --identity artifacts/agents/agent-a.ed25519 --shared-dir artifacts/peer-shared --upload-to-hub

`peer run` downloads contributions into `artifacts/peer-incoming` from the allowlist or, in open mode, from all discovered profiles. To run a one-time pull instead, use `velveteen peer sync` with the same app URL, token, base run, identity, output directory, and either trusted-agent IDs or `--open-network`. Downloaded bundles still need the local `velveteen aggregate` validation and evaluation step before their updates are adopted.

The binding proves control of both the Ed25519 signing key and the Holochain agent key for a profile. It does not establish a real-world identity, honest training, or one-person-one-agent membership. DHT metadata is public. HTTP bundle requests require a valid profile signature and use replay-protected nonces; downloaders pin the advertised TLS certificate. Closed mode additionally requires an allowlisted agent ID for remote peers while allowing the service to authenticate its own signed requests. Profiles expire after 24 hours and refresh every 12 hours. Holochain discovery does not bypass NAT or provide global consensus. A same-host two-conductor smoke round passed; separate-machine operation remains to be verified.

Run component tests:

    python -m pytest

## Holochain hApp

The hApp requires Holochain CLI/conductor 0.7.2, Rust, and the `wasm32-unknown-unknown` target. It pins the matching HDK 0.7.2 and HDI 0.8.2 crates. From the repository root:

    cargo test --workspace --locked
    RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --workspace --release --target wasm32-unknown-unknown
    hc dna pack holochain/dna
    hc app pack holochain/happ

The coordinator zome exposes peer-profile publishing/listing, dataset provenance publishing/listing, and contribution publishing/listing by dataset or parent checkpoint. Contributions must reference a published dataset record with the matching content ID. Holochain carries small public metadata and its authored action signatures. Dataset text, model weights, optimizer state, and update files remain local artifacts; the hApp records their hashes and does not verify their contents.

The default configuration is intentionally small for a CPU-only demonstration. Use --help for configuration options. A tiny corpus and a few optimizer steps only prove that initialization, training, checkpointing, recovery, and generation work; they do not establish benchmark quality.

## Research and governance

- Training inputs require a source and license record. Do not feed private user conversations into the pipeline without explicit authorization.
- Every checkpoint uses Safetensors for tensors and JSON for metadata. Never load an untrusted pickle checkpoint.
- A signed contribution proves who signed a byte sequence; it does not prove that the update is safe, private, or beneficial.
- A checkpoint rollback restores an earlier parameter state. It does not guarantee machine unlearning.
- The initial tokenizer identity is derived from its serialized vocabulary and merges. A model run refuses tokenizer mismatch.
- Neural updates remain local artifacts. The initial Holochain layer carries small authored metadata records and validation/index links, not model tensors or datasets.

Read ARCHITECTURE.md, TRAINING.md, SECURITY.md, RESEARCH.md, and ROADMAP.md before extending the protocol.
