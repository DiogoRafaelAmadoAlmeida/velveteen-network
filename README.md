# Velveteen Network

Velveteen is an open research project for building a small decentralized language model from random initialization and studying how independently operated devices can evolve compatible model branches. A Holochain hApp coordinates provenance, peer identity bindings, and contribution metadata; an HTTPS peer service transfers signed update bundles directly between opted-in agents. No pretrained model, pretrained weights, hosted model API, Ollama, or llama.cpp is used.

The first implementation is a CPU-first research prototype. It contains an independently trained byte-level BPE tokenizer, a hand-written decoder-only Transformer in PyTorch, a local next-token training loop, safe tensor checkpoints, and a reproducible dataset preparation command. The first run uses a small original CC0 text fixture to validate the pipeline; it is not evidence of useful general language ability.

## Current status

The local Phase 1 proof of concept, browser dashboard/API, local contribution aggregation, and Holochain peer transport are implemented. Peer profiles bind a Holochain-authored identity to a locally held Ed25519 key with a proof signed by both identities. Closed peer mode uses an explicit trust allowlist. An experimental `--open-network` mode accepts signed requests from every valid, discoverable Holochain peer profile and downloads their contributions for local review. A public pilot peer endpoint is now reachable through Tailscale Funnel, but a true click-to-join experience is not ready yet: the project still needs production-grade shared Holochain bootstrap/relay infrastructure, a packaged one-step installer/onboarding flow, and a live multi-conductor demonstration. The tiny seeded model is an experiment and will not perform like a modern chatbot. See PROGRESS.md for measured results and unfinished items.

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

The conversation panel shows **Nodes connected**: this machine plus trusted peers in closed mode, or discovered peers in open mode, that answered an authenticated status request and are using the same base checkpoint for contribution exchange. The peer service writes this status to `artifacts/peer-node/network-status.json`; the dashboard reads that same path by default. If you choose another path, pass it to both `velveteen peer run --network-status-file ...` and `velveteen serve --network-status-file ...`. The count is refreshed on the peer service's polling interval and does not indicate that optimizer steps are running at that exact moment.

The dashboard offers a chat-style view, but the model is only trained for next-token prediction, not conversation. Its short smoke-training run can produce incoherent replies. The browser sends the recent transcript with each request; generation uses only the last tokens that fit the checkpoint's context window. Starting a new conversation clears the browser transcript.

The JSON API is served from the same origin:

- `GET /api` lists endpoints and limits.
- `GET /api/health` reports the loaded checkpoint, model configuration, and `network.connected_nodes` (`0` when the peer node is offline or its status expires).
- `POST /api/chat` accepts `{"message":"...","history":[]}` and returns a generated `reply`.
- `POST /api/generate` accepts `{"prompt":"..."}` and returns generated `text`.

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

Peer transport requires a running Holochain 0.7.2 conductor with the Velveteen hApp installed on every participant, plus Node.js 20 or newer. All participants must use the same hApp/DNA and the same Holochain bootstrap and relay services. The DHT carries public peer endpoints, TLS fingerprints, signed identity bindings, and contribution metadata. Model update files stay outside Holochain and are served directly over HTTPS. Each peer must be reachable at its advertised address.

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

Open mode accepts signed requests from any valid peer profile returned by this Holochain DHT and automatically downloads compatible contributions for local review. It does not merge or adopt updates; aggregation still requires explicit agent IDs and local evaluation. The service caps active requests at 64, times out idle sockets after 30 seconds, limits each signed peer to 120 requests per minute, and caps incoming downloads per cycle and on disk. Contribution metadata and published peer profiles are public, and model updates may reveal information about their training data. Only enable open mode when you intend to share these artifacts and can operate the public endpoint safely. This experimental mode is not a one-click join service and has not been demonstrated across two conductors.

The peer service serves an authenticated `/v1/status` endpoint and writes the dashboard's live node count to `artifacts/peer-node/network-status.json` by default. A peer counts only if it responds over its Holochain-published, certificate-pinned HTTPS endpoint and reports the same base checkpoint. In closed mode, the count only includes allowlisted peers; in open mode, it checks all discovered peer profiles.

Repeat on each participant. In closed mode, add the other agents' IDs to each operator's `--trusted-agent` list. In open mode, each participant uses `--open-network`. Keep the process running and make the HTTPS port reachable through the participant's firewall/NAT/VPN.

After training a contribution from the common base checkpoint, publish its metadata and make its files available to the running peer service:

    velveteen contribute --base-run artifacts/seed-run --dataset data/processed/agent-a --identity artifacts/agents/agent-a.ed25519 --output artifacts/contributions/agent-a --name agent-a --steps 10 --seed 41
    velveteen peer publish --admin-url ws://127.0.0.1:8888 --app-url ws://127.0.0.1:8889 --app-token-file artifacts/holochain.token --bundle artifacts/contributions/agent-a --base-run artifacts/seed-run --identity artifacts/agents/agent-a.ed25519 --shared-dir artifacts/peer-shared

`peer run` downloads contributions into `artifacts/peer-incoming` from the allowlist or, in open mode, from all discovered profiles. To run a one-time pull instead, use `velveteen peer sync` with the same app URL, token, base run, identity, output directory, and either trusted-agent IDs or `--open-network`. Downloaded bundles still need the local `velveteen aggregate` validation and evaluation step before their updates are adopted.

The binding proves control of both the Ed25519 signing key and the Holochain agent key for a profile. It does not establish a real-world identity, honest training, or one-person-one-agent membership. DHT metadata is public. HTTP bundle requests require a valid profile signature and use replay-protected nonces; downloaders pin the advertised TLS certificate. Closed mode additionally requires an allowlisted agent ID. Profiles expire after 24 hours and refresh every 12 hours. Holochain discovery does not bypass NAT or provide global consensus. This implementation has not yet been exercised across two live conductors in this environment.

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
