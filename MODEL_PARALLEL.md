# One Velveteen model across computers

**Online chat · Distributed model** in v0.1.5-alpha uses model sharding to train and run one decoder across Holochain participants. Anyone can join, submit an improvement or start a conversation. One computer can learn by itself. A computer that joined later can carry on after the first one goes offline.

## Try it on desktop

1. Open [Velveteen Network](desktop/README.md), choose **Online chat** and review the disclosure. **Open online chat** publishes a signed profile and connects you to the shared model. Leave this view open to contribute. You never need to exchange a code.
2. On the next computer, choose the same option. Wait for **Computers** to increase. Open **Distributed model · Layer placement and growth** to compare revisions and see which layers each computer runs. Discovery may take several minutes.
3. Enter a public prompt. Before replying, the app checks online peers for a newer verified model. The reply identifies its generation, revision and number of participating computers. **Local fallback** means only this computer answered. The app can start from the packaged checkpoint or continue with a saved shared model if all layers are available here.
4. Choose **Train** and confirm on each computer allowed to download public books. An idle reader never contacts the mirror. Connected computers can still calculate gradients, store layers and serve inference. Stop the local reader with **Stop training**. To stop contributing as well, choose **Return to local mode** or close the app.
5. For learning to survive a disconnection, keep another reader running, enough memory available and at least one reachable copy of every layer. Check **Pool backups** before leaving. If the last reader stops, new lessons pause. Chat can keep working.

**Use public text only.** Signed profiles can be publicly visible. The device accepting a prompt tokenizes it and runs the input and output projections. Other participants can see intermediate values and gradients that may reveal prompts or training text. Copies can persist after disconnection. Participants do not receive the original chat transcript as a training dataset. Use **Private local chat** for text that must stay on the device.

The [mirror and source policy](INTERNET_EDUCATION.md) applies independently to each reader. The catalog and books come from the approved mirror over HTTPS. All discovery, coordination, history, model weights, activations and gradients between participants travel exclusively through Holochain. The dashboard API is loopback-only.

## How progressive growth works

The tied vocabulary matrix and final normalization form stage zero. Each following stage is one complete decoder block. On a given membership and capacity view, every computer calculates the same placement. The first entry in each row is the primary storage assignment. Other entries are standby replicas. Any computer can use a temporary copy of stage zero to answer its own chat or take a training step.

A new peak in the number of eligible computers can add one trainable layer per additional computer, up to 32 at a time and 4,096 decoder blocks in this implementation. Existing weights stay byte-for-byte identical. The new block has trainable inputs and zero output projections, so it initially preserves predictions. The signed parent determines its reproducible initialization. Rejoining at the same peak does not add another layer. Growth leaves the generation number unchanged.

### Memory and availability

- **Unique weights** counts each layer once. **Replicas** counts extra resident assignments. **Weight capacity** is the sum of participating computers’ declared weight allowances. A complete layer has to fit on at least one device. The model cannot use every byte of combined RAM.
- The memory selector limits resident cached weights. Temporary layers, transfer buffers, activations, gradients, runtime and operating system memory are additional. Slow connections can delay every generated token.
- With two computers the app distributes primary stages and saves the other copy on disk. With three or more it tries two resident copies per stage. When those do not fit, it uses cold disk backups. A verified disk copy can become active on reassignment. Storage limits and unavailable layers can pause progress. History is never silently deleted to reclaim space.
- The model can exceed one computer’s weight cache. Losing an arbitrary number of participants may leave too little capacity or no accessible copy of a particular layer. Reconnect a holder or supply sufficient capacity. A profile alone cannot recover lost weights.

## Learning and recovery

The [pool](src/velveteen/parallel_pool.py) exchanges authenticated presence messages and signed revisions. A computer can contribute without contacting a coordinator or publishing all weights to the DHT. Placement changes are local and do not create learning events. Holochain discovery is eventually consistent. Computers can temporarily disagree on who is online.

The [learning loop](src/velveteen/parallel_learning.py) samples a next-token window from an eligible book. The forward pass leaves temporary activations on assigned workers. The backward pass retraces the route and computes an immutable SGD candidate. Each attempt checks all held-out tokens before and after the step. An improvement of at least 0.000001 in mean cross-entropy, complete layers and any required backups are needed before signing. An interrupted or rejected attempt cannot switch part of a model.

The [portable journal](src/velveteen/shared_history.py) starts at a common fingerprint of the original architecture, tokenizer, exact seed layers and evaluation set. Each accepted training or growth event links to its parent, with a signature from the participant that produced it. The [local selection](src/velveteen/shared_model.py) verifies the chain, every candidate layer and the held-out score before serving an incoming learned model. No other computer grants an approval. A signature does not establish model quality or exclude malicious computation.

Two computers can propose improvements concurrently. When they reconnect, the lowest verified loss wins. Ties prefer the higher generation, then greater depth, then the lexicographically smaller revision identifier. The app keeps the histories and selects one whole branch. It does not merge competing gradients or guarantee immediate network-wide consensus. A reply is pinned to one revision until it finishes.

Upgrades keep the existing distributed identity and Holochain installation. Shared model data goes under `workspace/parallel/shared-v2`. Earlier distributed histories and shard files are preserved separately and are never automatically advertised. The [local learner](EXPERTS.md) and command-line experiments retain their own models and controls.

## Source installation

The following commands exercise the separate, explicitly configured research pipeline. Desktop participants do not need to run them.

After the [source setup](README.md), use a fresh directory, a dedicated identity and an existing verified Velveteen run. For a one-computer experiment from the repository root, run the following once.

```bash
velveteen identity create --output work/distributed-demo/identity.ed25519
velveteen parallel run --root work/distributed-demo/model --identity work/distributed-demo/identity.ed25519 --from-run artifacts/seed-run --prompt "Once upon a time"
```

Reopen the same directory without a creation source to grow, inspect or roll back.

```bash
velveteen parallel run --root work/distributed-demo/model --identity work/distributed-demo/identity.ed25519 --grow 1
velveteen parallel run --root work/distributed-demo/model --identity work/distributed-demo/identity.ed25519 --rollback
```

For a new randomly initialized model, use a different root and `--tokenizer` with a verified tokenizer JSON file, plus `--layers`, `--width`, `--heads` and `--context`. Training requires `--allow-training --confirm-public-data --steps 1 --evaluation DIR` and either `--dataset DIR` for permitted public plain text or `--discover-books`. Zero steps means continuous training until interrupted. Omitting `--steps` keeps training off.

The separate `parallel worker` command requires a trusted `--owner` identity. Both connected source commands require their own local synchronization hApp, `--admin-url`, `--app-url`, `--app-token-file` and `--confirm-network`. A connected prompt also requires `--confirm-public-data`. Use matching isolated network seeds. The desktop provisions its own synchronization hApp automatically. Do not repurpose the existing transfer pilot. Use `--memory-mib` to set the weight allowance and `--copies` to choose automatic placement (0) or an explicit count. Source runs use `--progressive` to enable automatic growth at placement checks.

See the [placement and signed journal](src/velveteen/model_parallel.py), [stage format](src/velveteen/parallel_layers.py), [worker](src/velveteen/parallel_worker.py), [Holochain transport](src/velveteen/parallel_wire.py), [desktop participation](src/velveteen/parallel_pool.py) and [private native drill](scripts/ci/run_model_parallel.py).
