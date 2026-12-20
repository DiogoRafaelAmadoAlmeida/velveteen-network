# Mixture of Experts in Velveteen Network

One computer can train and chat by itself. A second computer can train a different expert, keep a copy of the first computer’s expert, or both. A third computer can fetch the original signed file from that copy when its author is offline. Each computer tests a candidate against its own current model before using it. Computers can disagree about which experts are useful.

This guide covers local learning and optional expert sharing. For one decoder whose layers run on multiple computers, see [Distributed model](MODEL_PARALLEL.md). That mode has a separate identity, workspace and privacy disclosure. Its session starter receives numerical representations that can reveal participants’ prompts.

## Start on one computer

1. Open the [desktop app](desktop/README.md). An existing workspace keeps its identity, decoder, training history and books. New workspaces start with the bundled decoder. Training starts off.
2. Review the [book download and training disclosure](INTERNET_EDUCATION.md). Check the consent box and choose **Train Velveteen now**. No peer, validator, quorum or external AI service is required. Fresh books require internet access. Previously verified books can be used during mirror outages.
3. Look at **Mixture of Experts**. The counters show how many selected experts were trained here and how many came from other authors. They count local files available to chat. They cannot tell you how many copies exist elsewhere.
4. Choose **Stop training now** to finish the session. A new chat reply uses the latest verified selection. A reply already in progress finishes with the model and experts it started with.

**Generation** counts changes to the underlying model history. An expert can improve chat without increasing that number. The number of books tried also differs from the number of improvements accepted. Selecting an expert means next-token prediction improved on a local evaluation. It does not establish that the expert knows the book or that every answer will be better.

## Add computers through Holochain

Use a separate workspace and identity on each computer. Confirm **Connect to Holochain** on the computers that should exchange files. Keep them online while Holochain discovers their profiles and updates. Discovery can take several minutes or longer. Keep new replicas connected long enough for Holochain to distribute the signed offer as well as the shard.

- **Connected, training off.** The app publishes a signed profile and can fetch, verify, cache and serve other participants’ signed shards. Replicating a file does not install it in chat. Stop training leaves the peer connected. Disconnect to stop the exchange.
- **Connected, training on.** Fresh consent also enables publishing locally selected experts and cumulative model updates, and evaluating peer contributions. Signed updates may reveal information about training, including earlier offline learning. Other computers can retain copies after you disconnect.
- **Disconnected.** The complete decoder and all selected experts stay available locally. Other participants receive no prompts, replies, activations or book text. The separate HTTPS book mirror can see requests and your IP address when you train.

The [source installation instructions](README.md#learn-on-one-computer-and-add-peers) still apply. Add `--experts` to the existing `velveteen serve` command with `--evolution-dir`. Add `--internet-education --discover-books` for desktop-style reading. For replication also add `--experts` to the existing `velveteen peer run --open-network --evolution` command. Use the same seed, identity and sharing directory for both processes **on that computer**. Keep the existing hApp. Do not copy a peer’s workspace to set up a new participant.

## What is sharded

Each shard is a small trainable residual network and its routing gate, stored together in one Safetensors file. Every computer still needs enough memory for the complete base decoder. No peer provides a required layer, and a slow or disconnected computer cannot stall another computer’s prediction.

After a local training attempt, [the expert trainer](src/velveteen/experts.py) freezes a copy of the selected decoder and trains one expert on samples from the current source. It uses its own optimizer and sampler. Each expert learns a score for each token’s hidden state. The router selects up to two experts per token just before final normalization. It evaluates only the selected experts on those rows. A zero-score option leaves some weight on the unmodified decoder. The bounded correction scales with the token’s root mean square activation.

[Local selection](src/velveteen/expert_bank.py) tests the new expert by itself against the current decoder, then tests the routed result against both that decoder and the previous selection. Each comparison requires at least 0.000001 lower mean loss on the first independent holdout and no increase on any other configured holdout. A better single expert can replace a weaker combination. When the base changes, the learner retests the experts and checks the resulting model before committing the change.

A selection has room for eight experts, with up to three from this computer and one per other author. At capacity, a new author can compete with the weakest peer expert. Additional computers provide more opportunities for independent training and redundant storage. Gains depend on the quality, diversity and availability of their contributions. The system cannot promise a gain from every computer or linear scaling.

## How a replica is verified

[Expert exchange](src/velveteen/expert_exchange.py) uses the existing Holochain contribution index and native remote calls. A separate address derived from the seed model and the expert protocol keeps these offers distinct from cumulative decoder updates. The index carries signed references. The bytes travel over Holochain, directly from the author or another participant holding the same file. A replica retains the original author and signature. It never signs the contribution as its own.

The receiver checks profile binding, author signature, seed, architecture, tokenizer, revision time, size, hash, tensor shapes, finite values and norm. It rejects conflicting local evaluation data and previously selected peer revisions. An eligible offer is at most 24 hours old, with one minute of clock tolerance for future timestamps. An already selected local expert remains usable after its offer expires.

Redundancy is best effort. A new peer needs the original signed offer, an unexpired author profile and a reachable holder. A single computer has no independent remote backup. The replaceable transfer cache keeps at most 64 bundles and two revisions per author. Each poll considers a rotating window of up to 1,024 index entries and requests at most four transfers. The hApp still returns the entire index. Large-network discovery costs and adversarial behavior remain open areas for testing.

## Protect your history

Keep the entire private workspace together. In the evolution directory, `experts/selections.json` holds the signed selection history, `expert-anchor.json` records its tip, and the expert files are named by content hash. Each selection is bound to the exact model and checkpoint. Returning to a previous checkpoint restores its matching selection. The separate `.experts-v1` transfer cache is expendable and cannot replace this history.

If verification fails, chat falls back to the verified base decoder. The learner blocks new expert selections. Stop training, quit the app and restore the intact private workspace from a trusted backup. Do not edit the journal, remove its anchor or substitute another participant’s identity.

For diagnostics, the loopback training and learning APIs expose `experts`. Health and chat identify the selected `expert_revision` when one is active. The session counters `experts_shared` and `experts_accepted` describe local actions. A successful publication is not proof of a remote copy.

## Reproducing the failover check

The [native installer workflow](.github/workflows/desktop-alpha.yml) runs [a three-participant drill](scripts/ci/run_expert_replication.py) on an isolated Holochain network. Each installation builds its own deterministic fixture. The second verifies an expert from the first. The first shuts down before the third joins. The third must recover matching tensors and authorship from the surviving replica, improve its own held-out result, reload its selection and reject replay. The drill uses Holochain’s accelerated test gossip intervals on its disposable conductors. The installed app uses ordinary network settings. In a separate local run with those settings, the new installation first saw the signed offer after 10 minutes 46 seconds and then recovered the file. Other networks may be faster or slower. This checks local native processes and controlled failover. It does not measure internet-scale throughput or conversational quality.
