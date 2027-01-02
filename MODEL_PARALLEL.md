# One Velveteen model across computers

In v0.1.16-alpha, every desktop conversation uses **Online chat**. Velveteen uses model sharding to train and run one decoder across Holochain participants. Anyone can join, submit an improvement or start a conversation. One computer can learn by itself. A computer that joined later can carry on after the first one goes offline.

## Try it on desktop

1. Open [Velveteen Network](desktop/README.md) and review the disclosure. **Join Velveteen Network** publishes a signed profile and connects you to the shared model. Choose **Quit** to leave without joining. You make this choice at each launch.
2. On the next computer, choose the same option. Wait for **Computers** to increase. Open **Distributed model · Layer placement and growth** to compare revisions and see which layers each computer runs. Discovery may take several minutes.
3. Enter a public prompt. Before replying, the app checks online peers and selects the latest fully verified generation available. The reply identifies its generation, revision and number of participating computers. If no other computers are online, yours can still answer using the saved shared layers or the packaged checkpoint on first use. It needs enough memory and a copy of every layer.
4. Choose **Train** and confirm on each computer allowed to download public books. An idle reader never contacts the mirror. Connected computers can still calculate gradients, store layers and serve inference. Stop the local reader with **Stop training**. To stop contributing as well, choose **Disconnect and quit** or close the app.
5. For learning to survive a disconnection, keep another reader running, enough memory available and at least one reachable copy of every layer. Check **Pool backups** before leaving. If the last reader stops, new lessons pause. Chat can keep working.

**Use public text only.** Signed profiles can be publicly visible. The device accepting a prompt tokenizes it and runs the input and output projections. Other participants can see intermediate values and gradients that may reveal prompts or training text. Copies can persist after disconnection. Chat messages stay out of training. Other computers can reconnect automatically, so use public text even if yours is the only computer online.

The [mirror and source policy](INTERNET_EDUCATION.md) applies independently to each reader. The catalog and books come from the approved mirror over HTTPS. All discovery, coordination, history, model weights, activations and gradients between participants travel exclusively through Holochain. The dashboard API is loopback-only.

## Learning across subjects

In the dashboard, confirm **Train** with **Include six other subjects** selected. The [mixed curriculum](INTERNET_EDUCATION.md#mixed-curriculum) alternates book windows with local public lessons. Only the reader needs the material. The signed journal uses the existing public dataset evidence fields, and participants still communicate exclusively over Holochain. Earlier applications can verify that journal and run the original pinned exam. They do not enforce the new local checks themselves.

For an explicit `parallel run` experiment, add `--mixed-curriculum` alongside `--discover-books`, `--evaluation DIR`, `--allow-training`, `--confirm-public-data` and `--steps N`. Both kinds of window count toward N. A value of zero continues until stopped. Omitting the new flag retains book-only selection. Do not mix it with `--dataset`. Keep the selected model, signed baseline, tokenizer, history and reader database in the same workspace across upgrades.

## How progress is counted

Online chat shows two counters so you can follow network progress while the model on your computer catches up.

- **Network generation** is the greatest number of accepted training steps along any signed branch this computer has verified back to the same seed. The seed starts at 0. An idle computer checks for updates automatically when it joins. It can see progress before downloading the weights or fetching any books.
- **Local generation** identifies the model selected here for chat, even if other computers run some of its layers. Each reply keeps the generation and revision it actually used. Two revisions can have the same generation.

If two computers each advance from 8 to 9 independently, the network shows 9. Copies, layer growth and reconnections add nothing. If the dashboard shows **Network generation 10** and **Local generation 9**, this computer has verified the signed history up to 10 but cannot yet reach or verify all its weights. Chat can keep using generation 9 while its layers are available. Velveteen checks the actual weights and independently evaluates the model before switching.

Discovery takes time. A disconnected computer keeps the highest history it has already checked. When it reconnects, it can pass that history to other computers even if the original trainer is offline. A completely new computer needs a reachable participant with those records. A counter cannot recover lost weights or show progress on unreachable computers.

**If a new computer stays at 0**, leave the computer with the newer history connected and check whether both dashboards see peers. Training can stay off. With no peers, check that both use the same network and compatible seed. With peers present, the first download and verification of a long history can take time. Velveteen renews membership while fetching pages and reuses signed records after an interruption in the same session. Only a verified chain advances the counter.

**If the computer counts differ**, upgrade both applications and keep both workspaces. In v0.1.16-alpha, a slow layer transfer makes room for connection checks. A missed reply leaves a previously verified computer visible until its 75-second lease expires. New connections still depend on Holochain discovery and a successful status exchange.

**To train together**, let both computers finish synchronizing. Matching generation numbers alone can describe different models. Look for **Online** on each dashboard and check that all visible peers report the same revision. During **Online · Catch-up**, only computers on the current revision share new lessons. One reader can supply the lessons while both computers run layers. Multiple active readers can take turns proposing updates. If a learning check rejects a branch, the dashboard warns you and keeps the selected model. Preserve both workspaces. Each branch retains its signed history and no automatic merge can promise to retain every new skill.

**If a reading bar stays at zero**, check **Shared learning**. A new mixed reader starts a subject unit at zero. Each subject and book has its own saved position on each computer. Finishing a new passage advances that local bar by up to one context window, even when the update is rejected. Waiting, evaluating, retrying an interrupted operation, practicing a previous passage and running layers for a different reader do not advance it. The next subject can have a different position. The dashboard shows lessons completed since launch, backward passes run for other computers and the last reported generation and lesson count for each peer. These session counts restart with the application. The network totals in Learning Health persist.

**Earlier versions.** In v0.1.12-alpha a lagging computer could block new lessons indefinitely. In v0.1.13-alpha the reader waited 12 seconds for a gap of one training update, doubled the wait for each additional update up to two minutes and waited for convergence at a gap of eight. These readers keep their own waiting rules until upgraded.

The separate [legacy browser workflow](README.md#learn-on-one-computer-and-add-peers) has its own optional sharing network. There, **Network generation** shows the highest published generation reported by reachable authors, including this computer. These are signed author reports about individual models. They can expire. Private training stays separate, and local chat keeps using the selected local checkpoint.

### Asynchronous catch-up

In v0.1.16-alpha on Linux and macOS, **Online · Catch-up** means the reader has proved that the older revisions belong to the same signed history. Two computers on the current revision can keep training together while a third catches up, even if it is more than eight updates behind. A lone leader gives the closest computer 12 seconds if it is one update behind. The active computers need enough memory, storage and verified layers to work without the others. A lone leader has no guaranteed second copy.

The connected count includes computers catching up. The layer map and backup indicator describe the current working group. Check **Shared learning** for each peer’s last reported generation. An upgraded peer can report that it is checking the model, retrying after an error, waiting for disk space or keeping its previous weights after a failed learning check. A peer can know the latest history before it can use the weights. Older apps may show just the difference in revisions and still follow their own wait rules.

Each peer fetches missing records and checks the latest candidate locally. Mixed readers can reject a candidate after the short subject checks. A trained model must still pass the full exam before selection. Mixed readers can have different signed subject limits because they started on different revisions. A failed check can leave a computer on its earlier model until another candidate passes. Keep its workspace and limits intact. A different branch, an unverified history or an unavailable layer can still require a pause. The dashboard reports full synchronization only once everyone selects the same revision and placement succeeds.

### Network retention

If a computer keeps its model after a failed learning check, leave Velveteen connected. It checks newer revisions automatically, even with its own reader stopped. Keep the existing workspace, identity and subject baseline. Reinstalling the same version leaves these checks unchanged.

In v0.1.16-alpha, **Learning Health → Network retention** shows which subjects need attention. The usual **Knowledge retention** table still compares this computer's selected weights with its own starting scores. A passing local table can coexist with a rejection on another computer.

Upgraded peers announce their baseline revision over Holochain. A computer that can verify and score those weights uses the strictest measured limit for each subject. After an older v0.1.14-alpha peer reports a refusal, its selected weights provide an **estimate**. That peer may have started mixed study earlier. Missing weights or an unavailable history can leave a reference pending. A verified reference with missing weights and a current report of failed subjects can guide practice only.

Keep **Include six other subjects** enabled on the training computer for extra practice. Public lessons still use their own saved positions. Each accepted recovery step must improve the original exam, pass all local checks, reduce the combined excess above the measured limits and avoid introducing a new failure. Once the scores meet the limits, further local updates must keep them there while those peers remain connected. A peer only switches after its own independent checks pass. Recovery can take many lessons and convergence is not guaranteed.

**Mixed versions.** Upgrade each active reader in place and keep its workspace. A reader running v0.1.14-alpha or v0.1.15-alpha can still propose a model that improves the overall exam while making recovery harder. Newer computers check incoming proposals against their own original rules. Refusing all incoming work that missed another computer's target would risk splitting the network. Until every active reader has the new scheduler, you can select **Stop training** on the older readers and keep them connected. They can still contribute layer computations. Leave a reader with the new scheduler training and the lagging computer online.

### Recovery after v0.1.15-alpha

In v0.1.16-alpha, a faster reader can receive a report about an earlier candidate while another computer checks a newer one. In **Shared learning**, look for the reported baseline, the result of local measurement and the exact generation of a reported failure. A reported failure on an earlier revision says nothing about whether the latest one will pass.

| Dashboard indication | What it means |
| --- | --- |
| Waiting for verified subject limits | The reader still needs a compatible reference and verified history. |
| Missing baseline weights | A historical layer is absent. Leave computers holding earlier copies connected for another Holochain transfer. |
| Optional practice | A validated report can prioritize lessons. There is no measured limit for that report. |
| Restoring subject scores | Proposals must reduce the measured gap without introducing another failure. |
| Shared limits in use | The current model meets the measured targets. An **estimate** uses independently scored earlier weights and can differ from the original baseline. |
| Update declined here | The named candidate failed this computer’s actual subject checks or local exam. The local table describes the model still in use. |
| Missing model weights | The available holders reported an absent layer required to check the candidate. |
| Transfer or verification failed | A transfer, integrity check or measurement did not complete successfully. Leave verified holders connected for retry. |

A recent explicit reference can guide training for up to ten minutes during a disconnection. After recovery the reader can briefly hold a revision steady so the slower computer has time to evaluate it. Reconnecting cannot waive any check. If neither the original nor a suitable earlier copy can be scored, subject names alone cannot establish protection.

#### Safe upgrade on Linux and macOS

1. Use a verified build containing this fix. Before switching versions, stop training at a lesson boundary. Record the selected generation and revision, the seven local limits, the current scores and the reading positions on each computer. Confirm that there is no unfinished lesson. Quit cleanly and keep a private, consistent backup of each entire workspace and any external storage. Include the original identity, Holochain state, tokens, signed history, weights, baseline, reading database and journals. Keep each computer’s files separate.
2. Upgrade the computer proposing updates first. Upgrade **every** other active reader before it proposes additional work. Replace only the application, keep the same workspace and verify its original selection and saved limits on restart. Keep training off on older readers. They can stay joined to supply their existing layers.
3. Upgrade the lagging computer in place for accurate historical refusal reports. A v0.1.15-alpha peer can still share its anchor and independently accept an improved candidate. Using the fixed build on both sides gives the full reporting and recovery behavior. Leave the lagging reader connected even with training off.
4. Resume mixed study on a verified, current reader with consent. Look for actual lesson attempts, a measured baseline or clearly marked estimate, and progress on the affected subjects. Compare the **same revision hash**, local generation, synchronization status and seven passing checks on each computer. Confirm another collaborative lesson and recheck agreement. A higher network counter alone does not establish synchronization.
5. If the identity, baseline, history, stored layers or reading positions differ unexpectedly, pause and investigate before training. Keep both the current workspace and backup intact. Read the [downgrade limits](#distributed-weight-cleanup) before opening a workspace in older software. Never overwrite newer history with an older backup to resolve a refusal.

## How progressive growth works

The tied vocabulary matrix and final normalization form stage zero. Each following stage is one complete decoder block. On a given membership and capacity view, every computer calculates the same placement. The first entry in each row is the primary storage assignment. Other entries are standby replicas. Any computer can use a temporary copy of stage zero to answer its own chat or take a training step.

A new peak in the number of eligible computers can add one trainable layer per additional computer, up to 32 at a time and 4,096 decoder blocks in this implementation. Existing weights stay byte-for-byte identical. The new block has trainable inputs and zero output projections, so it initially preserves predictions. The signed parent determines its reproducible initialization. Rejoining at the same peak does not add another layer. Growth leaves the generation number unchanged.

### Memory and availability

- **Unique weights** counts each layer once. **Replicas** counts extra resident assignments. **Weight capacity** is the sum of participating computers’ declared weight allowances. A complete layer has to fit on at least one device. The model cannot use every byte of combined RAM.
- **Cached weights in RAM** limits resident weights up to the detected capacity on this computer. Temporary layers, transfer buffers, activations, gradients, runtime and operating system memory are additional. Slow connections can delay every generated token.
- **Weights on disk** independently limits saved shards, replicas, backups and temporary training weights. Its maximum includes space already used by the weights plus whole GiB available to the app on the model’s drive. Leave space for books, signed records, Holochain and other applications. Both settings persist across restarts.
- With two computers the app distributes primary stages and saves the other copy on disk. With three or more it tries two resident copies per stage. When those do not fit, it uses cold disk backups. A verified disk copy can become active on reassignment. Storage limits and unavailable layers can pause progress. History is never silently deleted to reclaim space.
- The model can exceed one computer’s weight cache. Losing an arbitrary number of participants may leave too little capacity or no accessible copy of a particular layer. Reconnect a holder or supply sufficient capacity. A profile alone cannot recover lost weights.

## Learning and recovery

The [pool](src/velveteen/parallel_pool.py) exchanges authenticated presence messages and signed revisions. A computer can contribute without contacting a coordinator or publishing all weights to the DHT. Placement changes are local and do not create learning events. Holochain discovery is eventually consistent. Computers can temporarily disagree on who is online.

The [learning loop](src/velveteen/parallel_learning.py) reads consecutive windows of an eligible book. The forward pass leaves temporary activations on assigned workers. The backward pass retraces the route and computes an immutable SGD candidate. Each attempt checks all tokens in the independent pinned evaluation before and after the step. An improvement of at least 0.000001 in mean cross-entropy, complete layers and any required backups are needed before signing. An interrupted or rejected attempt cannot switch part of a model.

For book discovery, each reader saves its position and adaptive learning rate locally. The current model trains on up to 64 new targets per step. A book with 1,000 training targets takes 16 first-pass attempts. The last window uses 24 previous tokens as context and scores the remaining 40 targets for training. The book’s reserved paragraphs receive a separate forward pass. Check [reading progress](INTERNET_EDUCATION.md#reading-progress-and-chat) to understand the counters. A peer can continue learning from the verified model with its own books and position.

On the explicit pipeline CLI, `--discover-books` uses the same traversal. `--steps` counts attempted windows, including rejections. A value of zero continues until stopped. Explicit `--dataset` experiments retain their fixed rate and sampling behavior. The separate legacy browser learner keeps its existing schedule.

Updated readers ask each worker to stage new blocks in temporary storage during evaluation. Workers discard rejected blocks, including those computed for someone else. The dashboard’s **Freed since launch** counter tracks released temporary data on this computer. A lost connection can delay cleanup until the attempt expires. Older participants can still save candidates permanently. Every existing shard is preserved on upgrade because an unreferenced file may be another participant’s only backup.

### Learning Health

Expand **Learning Health** above chat. The panel explains each measurement and shows how to interpret it.

**Network progress in v0.1.16-alpha.** The verified count follows the selected model, including its history before the upgrade. Each upgraded reader signs cumulative totals for attempts, acceptances, seconds of active training and improvement on the fixed test. Compatible peers save and relay these reports through Holochain. A computer can go offline without removing its contribution from the display. Repeated reports from the same reader count once. Versions before v0.1.13-alpha can contribute verified updates but do not report attempts or time. Previously private measurements stay on the original computer.

The network rates divide reported improvement by attempts or by the sum of active reader hours. Two readers training for an hour each contribute two hours. Rejected attempts contribute time and zero gain. Reports can include work on competing branches, and a reader can misreport its results. Use the loss chart to judge progress on the model you have. The report covers up to 32 readers known here. Reports can differ while computers are catching up. Retention uses this computer’s own baseline. Local measurements alone guide adaptive reading and automatic layer tests.

**Transfers.** A reader with an exact copy of a remote layer can repeat that block’s calculation locally. If the weight hash and returned gradient match, the reader can skip downloading the candidate. Otherwise it fetches the candidate for the usual full checks. Two upgraded computers can send only the compressed difference from a shared file, reconstruct the full weights and verify their hash. Older peers keep using ordinary complete files. This trades some CPU time for lower bandwidth usage. Performance depends on placement, CPU compatibility and connection speed.

- **Evaluation loss** shows up to 30 changes in the selected model’s signed history, including updates from peers. Lower loss means better predictions on the same fixed evaluation text. The graph adjusts its scale to the values shown. Use the numerical difference to judge the size of a change.
- **Learning efficiency** counts the attempts this computer completed and the percentage accepted. It divides the total drop in evaluation loss by the number of attempts or by active training time. Rejected attempts cost time and contribute zero gain. The timer includes training and scoring, and excludes downloads, pauses and time between steps. Rates per 1,000 attempts and per hour can fluctuate widely early in a period.
- **Knowledge retention** compares current loss with the baseline saved when mixed study began. A check passes if loss stays within 0.00001 above the baseline or improves. The seven checks cover literature and the six added subjects. **Off** means there is no baseline. **Pending** means the reader still needs measurements for the current weights. A passing result says nothing about subjects or skills outside these samples.
- **Model expansion** flags a possible plateau after three consecutive, non-overlapping periods of 1,000 attempts each with less than 0.0005 loss reduction per period. A period meeting the target breaks the streak. An early recovery appears as soon as the current period reaches the target. A plateau is a signal to test. It does not prove that more parameters will help.

**Reading the recommendation.** Parameters are the numbers updated during training. Adding a layer increases the number of parameters and the work per step. A low acceptance rate alone tells you little about the value of the updates. Compare the actual loss drop with the period goal. A promising estimate per 1,000 attempts can change before the period ends. **Target reached** means the actual drop has already met the goal. The progress bar counts attempts. A higher drop per active hour means faster progress on this test.

Each subject shows **Lower** for a visible improvement, **Stable** for a matching result or a small increase within tolerance, and **Review** when the current loss exceeds the allowed increase. Review a flagged subject first. Expand **Compare periods and see how automatic layer tests work** for the current sample and up to eight completed periods. In v0.1.16-alpha these local periods survive restarts and verified peer updates along the same branch. Switching branches or changing layers starts a fresh local comparison. Network activity totals continue across both changes.

### Adaptive reading

Open **Learning Health → Adaptive reading** after the first completed step. The first table separates new passages, retries and spaced reviews. The second compares individual books and subjects. Both include rejected attempts in the time spent. Higher loss reduction per hour means more improvement on the fixed test in the same time. Compare several periods before drawing conclusions about a source.

The reader can use up to 256 tokens of local context with the current 64-token model. It still advances by at most 64 fresh targets. The dashboard shows the actual context of the last step. Earlier text can help predict later words in the same passage. This change leaves chat context unchanged.

After a warm-up, up to one extra attempt per 16 fresh passages can retry a rejection at a different learning rate or revisit a previous success. More productive sources get priority with regular turns for others. Only the normal sequence advances the reading counters. A successful practice step counts toward generation and Learning Health. The [scheduling rules](ARCHITECTURE.md#adaptive-desktop-reading) preserve the same evaluation checks. Extra computation is worthwhile only if overall learning improves. These statistics cannot establish comprehension or long-term retention.

### Automatic layer tests

During training, a sustained plateau triggers a private comparison on this computer when eight consecutive training windows and sufficient resources are available. Both model sizes train on the same passages at the same rate. The reader temporarily pauses ordinary updates during the test. Chat can still use the verified model. **Stop training** cancels the test. No test steps count toward generations, book progress or the normal learning rates.

**Learning Health** shows the result, the sizes compared, each loss drop, elapsed seconds, accepted updates and any wait before a retry. The extra layer needs at least two accepted updates, at least 10% more improvement both overall and per second, better results on separate examples and no decline on any of seven subject checks. The [full criteria](ARCHITECTURE.md#automatic-layer-trials) include minimum absolute improvements. A rejected comparison leaves the model alone and waits at least 3,000 further attempts. A resource shortage or failed measurement normally waits 1,000. A fresh test requires continued slow progress.

If the larger model wins, Velveteen appends one layer in its tested starting state. This preserves the current predictions exactly. It discards both practice runs and resumes normal, checked learning at the same passage. The new layer increases time and memory per step. Short comparisons can be noisy and the checks cover limited skills. They cannot guarantee that a larger model will keep learning faster or remember everything.

The existing participant-based growth mechanism still operates. A successful test advances the same growth counter by one, so another computer joining at that level contributes resources without immediately adding a second layer.

### Keeping solo training small

**Solo weight cleanup is automatic.** After a new solo update is saved and verified, Velveteen permanently removes weights it can identify as belonging only to the previous solo version. It keeps the seed, selected weights, signed history, reading progress, peer replicas and existing archives. This applies to new installations and upgrades even if cleanup was previously off. You can’t restore deleted versions from the signed history alone.

During uninterrupted solo training, the steady weight store needs roughly two model copies plus space for a candidate during evaluation. At 4.9 MiB per model that means about 9.8 MiB between steps. Larger models need more space. Signed records, book progress and Holochain data grow separately. A peer joining, an interrupted save or a failed file check can leave additional weights on disk. **Freed since launch** counts discarded trials and replaced solo weights separately.

The [portable journal](src/velveteen/shared_history.py) starts at a common fingerprint of the original architecture, tokenizer, exact seed layers and evaluation set. Each accepted training or growth event links to its parent, with a signature from the participant that produced it. The [local selection](src/velveteen/shared_model.py) verifies the chain, every candidate layer and the held-out score before serving an incoming learned model. No other computer grants an approval. A signature does not establish model quality or exclude malicious computation.

Two computers can propose improvements concurrently. When they reconnect, Velveteen chooses the latest fully verified generation available. For versions in the same generation, it prefers lower loss on the held-out passages, then more layers, then the lexicographically smaller revision ID. The app keeps the histories and selects one whole branch. It does not merge competing gradients or guarantee immediate network-wide consensus. A reply is pinned to one revision until it finishes.

Upgrades keep the existing distributed identity and Holochain installation. Shared model data goes under `workspace/parallel/shared-v2`. Earlier distributed histories and shard files are preserved separately and are never automatically advertised. Earlier local training workspaces stay on disk. The [legacy local learner](EXPERTS.md) and command-line experiments retain their own models and controls.

### Distributed weight cleanup

The v0.1.17-alpha source keeps only the **current shared model** in a settled, verified desktop store. Joining starts cleanup of existing and future superseded weights on that computer, even when its reader is off. No historical model archive is created. **Removal is permanent.** The app preserves the original signed selection, local baseline, study progress, tokenizer, identities, journal and packaged seed checkpoint. Older generations cannot be reconstructed from their signatures or scores.

The app verifies the current model and records seven independently measured subject scores for each complete older revision before retiring its layers. A peer can identify an earlier baseline by revision over Holochain. This computer proves the ancestry and checks its own signed measurement for that exact revision. Numeric limits stay private. Each recipient still independently tests every incoming trained model under its original exam and 0.00001 tolerance.

If the original weights were already incomplete and this computer has no matching measurement, it can request missing layers over Holochain. Where exact measurement remains impossible, it can independently measure the peer’s selected model. The dashboard identifies this as **an estimate**. Training targets no deterioration from those measured scores. Only the peer’s independent checks establish acceptance. A missing original cannot be retroactively verified from a signed generation number.

**Freed since launch → Superseded weights** shows what cleanup has retired. The app works in batches. Large migrations can take many refreshes, and signed metadata continues to grow separately. Temporary trials, active peer revisions, transfers, incomplete recovery and damaged files can leave additional weights on disk. Live copies of the current layers still support distributed computation and recovery. Once a layer has been retired, a later disk failure may require another holder of the current model. A lone computer has no historical rollback copy.

**Linux and macOS upgrades.** Wait for a verified release. Stop training at a lesson boundary, record the selected revision and seven scores, quit cleanly and update one participant at a time. Keep the existing workspace intact. Let the computer with the most complete history measure it first, with other holders online. Compare the revision hash, seven checks, active layers and synchronization before repeating on the next computer. Each computer needs the update to clean its own store. A v0.1.16-alpha participant can still exchange current layers, but cannot use the new local score records. For binary downgrades see [the desktop notes](desktop/README.md#restore-full-weights-before-a-downgrade).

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

The separate `parallel worker` command requires a trusted `--owner` identity. Both connected source commands require their own local synchronization hApp, `--admin-url`, `--app-url`, `--app-token-file` and `--confirm-network`. A connected prompt also requires `--confirm-public-data`. Use matching isolated network seeds. The desktop provisions its own synchronization hApp automatically. Do not repurpose the existing transfer pilot. Use `--memory-mib` for cached weights, `--storage-gib` for disk (1 GiB by default in a new workspace) and `--copies` to choose automatic placement (0) or an explicit count. Source runs use `--progressive` to enable automatic growth at placement checks.

See the [placement and signed journal](src/velveteen/model_parallel.py), [stage format](src/velveteen/parallel_layers.py), [worker](src/velveteen/parallel_worker.py), [Holochain transport](src/velveteen/parallel_wire.py), [desktop participation](src/velveteen/parallel_pool.py) and [private native drill](scripts/ci/run_model_parallel.py).
