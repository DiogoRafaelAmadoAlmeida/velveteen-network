# One Velveteen model across computers

The **Distributed model** workspace in v0.1.4-alpha uses layer-wise model parallelism. A computer can start alone. When another computer joins the same session, the two can hold and execute different parts of the same decoder. Together they can run a model whose weights exceed either computer’s individual allowance.

The [local learner and optional expert sharing](EXPERTS.md) stay available. Distributed sessions have a separate identity, conductor, model, book receipts and signed history. They never select a model for the browser pilot or overwrite its checkpoints.

## Try it on desktop

1. Open [Velveteen Network](desktop/README.md), choose **Distributed model** and review the warning. Confirming publishes a separate signed profile on Holochain. No training starts automatically.
2. Select a weight budget on each computer. The default is 64 MiB. On the first computer choose **Start a model**. It reads the bundled trained checkpoint one stage at a time. This computer coordinates the session and must remain online. Any computer can start its own session.
3. On the second computer, wait for **Available sessions**, compare the full identity with the starter’s, then choose **Join session** and confirm. Discovery depends on Holochain gossip and can take time. A participant contributes to one session at a time. Watch **Layer placement** for the assignment. The label **copy** marks a standby.
4. Type a public prompt on either computer. Each prompt produces a text continuation from one revision. This small research model can repeat characters, return an empty answer or produce incoherent text.
5. On the starter, choose **Train Velveteen** and confirm book discovery. The starter downloads eligible books and checks training against held-out text. All assigned layers participate in the forward and backward passes. **Stop training** keeps the last accepted generation. Use **Change session** to stop serving the current model or **Return to local mode** to disconnect.
6. On reopening the distributed workspace, a saved starter session resumes with training off. Other participants must rejoin. Wait for the previous holders or use **Check placement** to retry. Keep each participant’s entire private workspace together when making backups.

### Privacy and trust

**Use public, non-sensitive text only.** Hosting is open to compatible participants on the distributed Holochain network. A signed identity proves who sent a message. It does not establish that the computer is trustworthy or that it ran a calculation honestly. A hostile participant can lie about memory or outputs, withhold layers or disrupt a session. Choose local chat for private text.

The initiating chat computer tokenizes the prompt and runs the input and output projections. A guest receives a temporary copy of the tied vocabulary stage for this purpose. It sends its initial vectors to the session starter, which routes hidden states through the assigned layers. Embeddings can reveal the original tokens. Activations, gradients and learned weights can also disclose training content. The app does not use conversation transcripts as training data. Participants can retain previously shared information after disconnecting.

Holochain carries profiles, membership, shard transfers, activations, gradients and replies. The desktop dashboard binds to loopback. The only educational downloads use the [approved book source](INTERNET_EDUCATION.md). Check your local rights before downloading or training.

## How progressive growth works

The tied vocabulary matrix and final normalization form stage zero. The starter always has this stage. Stages 1 through N each contain one complete Transformer block, with attention, feed-forward layers, normalization and biases. Every token passes through every block in order. Hosts use CPU PyTorch and bounded Safetensors messages. They need no full decoder or global optimizer in RAM.

The starter builds a deterministic placement from each available computer’s declared weight budget. A new computer can take over existing blocks, keep replicas and supply space for additional layers. Extra participants beyond the number of primary stages can store standby copies. Automatic placement targets two copies when there are at least three eligible computers and the weights fit twice. Otherwise it targets one. With two computers the two halves can be mutually indispensable.

The starter records a high-water mark in the signed model history. A new peak of eligible holders can add one layer per additional computer, in batches of at most 32 per placement check. Growth must fit without reducing the planned minimum copy count. Reconnecting the same number of computers does not add layers over and over. A manual **Add one layer** uses the current memory plan. Removing a peer never discards learned layers.

A new block starts with zero attention output and feed-forward down-projection weights and biases. Its other matrices are initialized independently. The existing residual connections initially return the input unchanged. The new block can then learn through gradient descent. Existing stage files retain their exact hashes. Growth changes the architecture and model ID while preserving the number of accepted training generations. More layers add capacity and computation. Quality gains require successful training and separate measurement.

### Memory and availability

- The dashboard distinguishes unique weight bytes, extra replica bytes and the sum of participating weight budgets. A budget limits resident cached weights. Allow further RAM for Python, PyTorch, transfer buffers, temporary working layers, activation records, gradients and a guest’s vocabulary stage.
- One whole block must fit on a computer. Each stage must fit the 64 MiB packet ceiling including its header. The current decoder supports at most 4,096 blocks, dropout zero and bounded activation sizes. Placement can leave unusable space between blocks. Network latency grows with remote stage calls and generated tokens.
- The desktop selector ranges from 64 MiB to 4 GiB. Shard storage is capped at the larger of 1 GiB and twice the selected allowance. It includes immutable old and candidate files. When the store fills, new writes stop. Increasing the allowance requires enough real memory and disk space. No history is deleted automatically.
- If a primary stops responding, inference tries another assigned holder of the same digest. Placement can also use matching bytes in local history. If all copies are unavailable the session pauses. Restore the original participant and its storage. The signed journal alone cannot regenerate trained tensors. There is no automatic replacement of a lost session starter.
- Independent computers have separate address spaces. The usable model size depends on placement, available copies and overhead. Tests with isolated processes exercise the protocol and its quotas. They cannot establish wide-area latency or physical limits on heterogeneous machines.

## Training and recovery

The [learning loop](src/velveteen/parallel_learning.py) pins an independent evaluation dataset, excludes conversations and checks book receipts. Each attempt samples one next-token window. The forward pass leaves temporary input activations on assigned workers. The backward pass traverses the same route in reverse, recomputes each block and stages an immutable SGD candidate. The starter accumulates both uses of the tied embedding and verifies returned layer bytes. Only a complete candidate improving average held-out cross-entropy by at least 0.000001 receives a new signed serving revision. An interrupted or rejected attempt cannot switch part of a model. A full before-and-after evaluation can take a long time across a network.

**Restore previous model** writes a new signed revision pointing back to earlier distinct weights and depth when those layers are available. The growth high-water mark is retained. The immutable journal records training, growth, placement changes and rollback. A local rollback cannot revoke previously shared data. These per-session decisions do not change the policies of earlier research registries.

## Source installation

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

See the [placement and signed journal](src/velveteen/model_parallel.py), [stage format](src/velveteen/parallel_layers.py), [worker](src/velveteen/parallel_worker.py), [Holochain transport](src/velveteen/parallel_wire.py), [desktop sessions](src/velveteen/parallel_pool.py) and [private native drill](scripts/ci/run_model_parallel.py).
