# Velveteen language development

## Status and scope

This delivery adds an isolated language-acquisition pipeline to the existing CPU-first Velveteen decoder and decentralized learning system. It retains the existing pilot checkpoint, tokenizers, identities, Holochain conductors, signed contribution flow, two-validator approval policy and synchronization paths. The new tokenizer and educational checkpoints are separate experimental lineages. No educational checkpoint has been published, approved or activated in the existing network.

The study demonstrates measurable next-token improvement from real public-domain text. It does not demonstrate coherent conversation. The initial supervised phase reduced its own small validation loss while worsening both literary holdouts and failing all four answer-key prompts and both name-retention turns.

The committed report at [evidence/language-acquisition-v1/experiment.json](evidence/language-acquisition-v1/experiment.json) contains the genuine stage outputs, dataset IDs, tokenizer and checkpoint IDs, answer scores, decoding parameters and held-out metrics. Raw downloaded books and full model checkpoints remain under the ignored local work and artifact directories.

## Architecture assessment

The legacy seed lineage used 1,288,640 trainable parameters, four Transformer blocks, four attention heads, a 160-wide embedding, a 64-token context and a 320-token vocabulary. It was retained for regression testing.

The initial language lineage was created from random weights. It has 5,263,360 trainable parameters, six blocks, four attention heads, a 256-wide embedding, a 128-token context and a 2,048-token schema 2 chat tokenizer. It uses float32 CPU training with two threads. The tokenizer ID is sha256:bbce973c69484c18aa5b3586c17ee435b5ad5ff8cd1912b4e197976f732318d0. The pretraining checkpoint is sha256:7065b6626dd694c81106325fec149f45c84542c92cf7def28d5b22cb69033b0c. The supervised checkpoint is sha256:3aab583ccb16944b43d0ee4f0c7b9830e6f2fbf42f3173bbb801b2dedb7c71f8.

The host measured for this work was an Intel Core i7-7500U at 2.70 GHz with two physical cores, four logical CPUs and about 15.26 GiB of detected RAM. The primary Linux computer described for the project is an i7-7600U system. These are different CPU models. The measurements below are from the available i7-7500U host and do not claim a direct benchmark of the participant's i7-7600U or a physical Apple Silicon device. Existing GitHub Actions use native Linux and Apple Silicon runners for cross-platform tests.

The architecture benchmark used synthetic token batches with context 128, batch size one, float32 and ten measured training updates per candidate. RSS is process resident memory. Model and contribution size count dense float32 tensors. The contribution protocol allows at most 128 MiB.

| Candidate | Parameters | Training tokens/s | Generated tokens/s | RSS before / after optimizer state | Dense tensor payload |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 1,057,152 | 2,129.9 | 54.9 | 307.0 / 349.0 MiB | 4.23 MB |
| 5M | 4,870,144 | 828.9 | 21.0 | 321.5 / 416.5 MiB | 19.48 MB |
| 10M | 10,028,160 | 331.1 | 9.0 | 341.5 / 510.9 MiB | 40.11 MB |
| 25M | 25,039,872 | 150.9 | 4.3 | 398.9 / 757.9 MiB | 100.16 MB |
| 50M | 50,701,312 | 81.2 | 2.6 | 497.0 / 1,188.2 MiB | 202.81 MB |

The 5M candidate was selected to balance measured CPU throughput, observed language-model improvement and contribution-size headroom. It was not the result of a cross-size conversation-quality test. The actual language model has a 2,048-token vocabulary, so it has 5,263,360 parameters. Its measured training RSS was 471.7 MiB during pretraining and 516.8 MiB during supervised training. A fresh inference process used 262.5 MiB after loading the checkpoint and 274.4 MiB after generation. The model weights file is 21,060,816 bytes. The local optimizer tensor file is 42,131,092 bytes. The estimated dense float32 contribution payload is about 21.05 MB before Safetensors file overhead.

The actual 100-step pretraining run recorded a final-interval rate of 869.5 tokens per second. Linear projections from that interval are about 3.19 hours for 10 million tokens, 31.9 hours for 100 million tokens and 13.3 days for one billion tokens. These are lower-bound steady-state projections. They omit evaluation, data preparation, network exchange, device cooling and interactive use. The earlier 4.87M synthetic benchmark projects 3.35 hours, 1.40 days and 13.96 days at the same token budgets. The supervised final interval measured 123.4 assistant target tokens per second.

## Dataset sources, licenses and preparation

The small first experiment used original English text from Project Gutenberg.

| Source | Use | Download identity | Preparation result |
| --- | --- | --- | --- |
| [Alice's Adventures in Wonderland, eBook 11](https://www.gutenberg.org/ebooks/11) by Lewis Carroll | Training corpus | SHA-256 01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e, 174,311 bytes | 817 candidate passages, 67 filtered for length, two removed as noisy, 748 retained, 598 train and 150 validation |
| [The Wonderful Wizard of Oz, eBook 55](https://www.gutenberg.org/ebooks/55) by L. Frank Baum | Independent literary holdout | SHA-256 969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75, 237,232 bytes | 1,140 candidate passages, 67 filtered for length, two removed as noisy, 1,071 retained, 857 train and 214 validation. Only its validation partition was used in this experiment |

The catalog records authors, publication dates, source pages, hashes and license notes. The original book text is public domain in the United States according to the source records. Project Gutenberg has separate trademark and license conditions, so the preparation removes its header and footer and the repository does not redistribute the raw eBooks. Check the [Project Gutenberg license](https://www.gutenberg.org/policy/license.html), [robot access policy](https://www.gutenberg.org/policy/robot_access.html) and [official mirror list](https://www.gutenberg.org/MIRRORS.ALL) before adding downloads. The source catalog also records author death dates for jurisdictional review. EU copyright terms are defined in [Directive 2006/116/EC](https://eur-lex.europa.eu/legal-content/EN/ALL/?uri=CELEX%3A32006L0116). This project record is not legal advice.

Preparation applies Unicode normalization, language heuristics, short-text and repetition filters, email and phone-like string filtering, exact deduplication and 64-bit SimHash near-duplicate detection. Each prepared split has hashes, counts, source fields and a deterministic seed. The English/Portuguese heuristic and quality filters are experimental. The currently approved download catalog has only English sources.

The 30 project-authored English conversation examples are in data/language/english_conversations_v1.jsonl under the repository MIT license. The split contains 24 training conversations and six validation conversations. The set covers short dialogue, grammar, reading, simple facts, context retention, uncertainty and basic instructions. It is too small to represent open-domain conversation or broad instruction-following data.

Several other source families were reviewed but are not part of this training run. TinyStories is a 1.92 GB synthetic story file with a pinned upstream revision and CDLA-Sharing-1.0 terms. Its paper describes stories generated with GPT-3.5 and GPT-4. It was not downloaded for the initial CPU pilot because a small non-synthetic corpus was adequate to test the pipeline and the source is synthetic. Review the [pinned TinyStories file page](https://huggingface.co/datasets/roneneldan/TinyStories/blob/5485261731eaac25dd8e5ebbc3839d0a9870b185/TinyStories-train.txt), [paper](https://arxiv.org/abs/2305.07759) and [CDLA-Sharing terms](https://spdx.org/licenses/CDLA-Sharing-1.0.html) before future use. Wikimedia dumps were considered but not downloaded. Their attribution and share-alike terms require a separate preparation and redistribution review. The [official Wikimedia dump page](https://meta.wikimedia.org/wiki/Database_dumps) describes the monthly source.

The local streaming command supports UTF-8 text files up to a configurable 1 GiB default, incremental paragraph processing, deterministic splits, disk-backed exact and near-deduplication indexes, quality filters and source/license manifest fields. It is covered by tests. It has not been stress-tested at gigabyte scale. There is no unrestricted web crawler, autonomous web access or external-model-generated training content.

## Tokenizer assessment

The tokenizer benchmark trained only on Alice's training partition. The measured 2,048 vocabulary used 1.49 tokens per word, about 3.65 characters per token and 100 percent byte coverage. A requested size of 4,096 produced 1.16 tokens per word and about 4.68 characters per token. Requests for 8,192 and 16,384 both produced 5,886 tokens because the merge corpus did not contain enough distinct frequent pairs. Their measured compression was 0.99 tokens per word and 5.50 characters per token.

All candidates round-tripped punctuation, numbers, accented Portuguese and mixed Unicode probes. These probes demonstrate byte coverage, not learned Portuguese semantics. The 2,048 size was selected to bound embedding cost and keep this first model small. The tokenizer reserves conversation-start, user, assistant, message-end and conversation-end IDs in addition to the base padding and text tokens. Ordinary user text that resembles a marker is encoded as normal content. Tokenizer IDs are pinned in checkpoint and contribution validation.

## Curriculum and decentralized training

The local curriculum defines seven stages. It covers language foundations, grammar, reading, everyday conversation, instruction following, general knowledge and a future multilingual stage focused on English retention and European Portuguese. Each stage names required objective scores. A stage advances only when every required score is at least 0.80 and tracked earlier scores have not fallen by more than 0.05. It does not advance by training-round count.

The shared roster is sorted before assignment, so each unique stable participant ID receives one distinct shard index for the same dataset and stage. Training documents are sorted by a content hash and assigned by index modulo roster size. The validation partition is copied to each local shard and is never part of a shard's training documents. The manifest binds the parent dataset, stage, participant hash, roster hash, shard index, training hash and validation hash. Every participant must use the identical roster and dataset version. One participant cannot claim a different roster while resuming or repeat the same completed shard.

A local ledger tracks assignment, completion tokens, sampled document counts, stage scores and retention failures. A training-progress sidecar stores a compressed bitset of training documents actually sampled up to a saved checkpoint. It is outside the exchanged checkpoint artifact and is validated against the local dataset and checkpoint lineage during resume. The sidecar and ledger survive local restarts. A legacy checkpoint with no sidecar reports incomplete document coverage rather than claiming that all prior documents were observed.

The [network curriculum](CONTINUOUS_EDUCATION.md) adds an independent schema 3 lineage seeded from the experimental SFT checkpoint. It binds a fixed public roster and shared progress to two-validator certificates. The original pilot remains a separate network. A signed assignment identifies a deterministic range of context windows from an approved participant stream. A local completion does not move its approved cursor. Only incorporation advances the cursor, and only measured improvement with retention advances the stage. See the [protocol details](ARCHITECTURE.md#continuous-education-and-trust-policy-schema-3).

The MIT [lesson catalog](src/velveteen/lessons.json) adds 12 short original stories and 84 question/answer pairs across all seven stages. The training stream cycles through participant-specific Alice training paragraphs, stories and assistant-masked examples, adding earlier-stage practice after promotion. Wizard stays outside training. [Original reading and knowledge passages](scripts/language/education_material.py) provide two independent loss checks. They and the 70 exact-answer development probes are public development tests. The final private exam is separate.

## Training configuration

The initial experiment trained from random initialization on Alice only. Wizard was excluded from training and remained an independent holdout. The tokenizer was fitted on Alice training documents only.

| Phase | Objective | Steps | Batch and context | Learning rate | Seed | Tokens processed | Final-interval rate |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| General language pretraining | Next-token cross-entropy | 100 | 2 sequences, 128 tokens | 0.0003 | 73 | 25,600 | 869.5 tokens/s |
| Supervised conversation | Assistant-response next-token loss | 30 | 2 windows, 128 tokens | 0.0001 | 74 | 1,485 assistant targets | 123.4 assistant tokens/s |

Both phases used two CPU threads, float32, AdamW, gradient clipping, warmup and cosine learning-rate decay. The SFT checkpoint names the pretraining checkpoint as parent. The full model and optimizer checkpoints remain local. The SFT phase used 30 total examples, of which 24 were training examples.

The seeded samplers reached 436 of 598 unique pretraining documents and 21 of 24 supervised conversations. Neither short run sampled every training document. The report records these as partial coverage.

## Evaluation methodology and results

The report measures full held-out next-token negative log-likelihood, perplexity and bits per UTF-8 byte. Bits per byte enables a byte-normalized comparison across tokenizer sizes. Perplexity is shown within the experimental tokenizer lineage and should not be compared directly to the legacy 320-token tokenizer. The report also stores genuine generated text under fixed temperature, top-k, top-p and seed settings, four exact-match answer-key prompts and a two-turn name-retention dialogue. These prompts are public baseline tests, not a hidden protected benchmark. No intelligence score is calculated.

| Checkpoint | Alice validation NLL / PPL / bits per byte | Wizard holdout NLL / PPL / bits per byte | Answer-key exact match | Name-retention exact match |
| --- | --- | --- | ---: | ---: |
| Random initialization | 7.665 / 2,133.0 / 3.172 | 7.665 / 2,132.4 / 3.746 | 0 / 4 | 0 / 2 |
| After language pretraining | 6.655 / 776.7 / 2.754 | 6.673 / 790.9 / 3.261 | 0 / 4 | 0 / 2 |
| After supervised conversation training | 6.770 / 871.6 / 2.802 | 6.711 / 821.2 / 3.280 | 0 / 4 | 0 / 2 |

General language pretraining lowered Wizard holdout loss from random initialization. The SFT step increased Wizard bits per byte by 0.0184, about 0.56 percent, and Alice validation bits per byte by 0.0477, about 1.73 percent, relative to the pretraining checkpoint. The independent Wizard perplexity rose 3.83 percent. The pretraining checkpoint itself had training-sampled validation perplexity 795.9, while the full sequential Wizard evaluation gave 790.9 because the evaluation windows differ.

For context, the legacy seed had 1,288,640 parameters and a 320-token tokenizer. On these same two public books it measured 5.496 and 5.209 bits per byte. This byte-normalized loss is lower for the larger language experiment after pretraining. The model sizes, tokenizer, training corpus and training budget differ, so this is not evidence that the new model can converse or reliably answer questions.

The generated strings remain incoherent. The following examples are shortened for readable table display. The JSON report preserves the exact outputs and whitespace:

| Prompt | After pretraining | After supervised training |
| --- | --- | --- |
| Hello, how are you today? | e so—\n—” | s, her a ben to cfy y s  es, esst |
| What colour does the sky often look on a cloudless day? | ededsy\nyon c | The y y  a  a |
| What is four plus four? | ingisps . | ed y y s .diff hery. |

The named answer comparisons had zero exact matches. Both assistant outputs also failed to repeat Nia in the two-turn session. These are recorded failures, not successes. Inference timing from the short evaluation prompts varied with early stopping and prompt context. A separate five-seed, 24-token-cap test on the pretraining checkpoint observed approximately 60.6–96.0 generated tokens per second, with a median of 75.8. Those short-run rates are not a long-context throughput guarantee.

The selected model's tokenizer coverage is byte-complete, but it was trained on English only. Its Portuguese accent round-trip test says nothing about Portuguese language ability. There is no broad factual, programming or multilingual evaluation in this first run.

## Dashboard and privacy

The dashboard streams tokens from the loaded Velveteen checkpoint through a same-origin local SSE route. It supports cancellation, generation controls, context and token-rate status, browser-memory conversation history and optional helpful, incorrect or suggested-correction controls. Feedback and transcripts are not saved or sent for training. The stop route signals local generation cancellation. Server and browser tests cover both streaming and cancellation. The continuous education regression run included the local HTTP integration tests.

The Velveteen Learning Progress panel reads reproducible JSON snapshots only from an explicitly configured local directory. It charts byte-normalized holdout loss, same-tokenizer perplexity and token NLL, objective-specific training loss, and exact-match categories. How Velveteen Has Evolved compares saved genuine outputs for the same prompt. It labels the active network model separately from an isolated experimental checkpoint. A private local curriculum ledger may be supplied separately. Reports, feedback, conversation content and dataset text are not uploaded.

## Mixed replay experiments

Both isolated runs resumed the same SFT weights and tokenizer. Each processed 25,600 input positions in 100 steps of two 128-token windows. AdamW used a peak learning rate of 0.00005 and gradient clipping at 0.5. Inputs include masked prompts. Scores below are bits per UTF-8 byte on complete held-out partitions. Lower is better.

| Frozen model | Alice | Wizard | Reading | Knowledge | Exact answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT baseline | 2.801648 | 3.279757 | 2.502024 | 2.517942 | 0/70 |
| [Foundation replay](evidence/continuous-education-v1/replay.json) | 2.761338 | 3.253404 | 2.446324 | 2.463819 | 0/70 |
| [Everyday dialogue with replay](evidence/continuous-education-v1/dialogue.json) | 2.772572 | 3.263370 | 2.464054 | 2.486169 | 0/70 |

Foundation replay used 21,888 targets, 31.63 seconds of optimization on two threads, 186.7% of one CPU core and 460.5 MiB reported RSS. Dialogue replay used 18,746 targets, 80.80 seconds on one thread, 68.7% of one core and 448.0 MiB RSS while the network drill was running. End-to-end times were 104.8 and 241.1 seconds. These timings are not a controlled comparison of thread counts. Both runs improved on the SFT baseline. The dialogue run still fell short of the earlier pretraining-only baseline on both books. Neither result demonstrates conversation ability. Practising an advanced stage offline does not qualify the network for promotion.

Run `python scripts/language/replay_study.py --seed "$SFT" --alice "$ALICE" --wizard "$WIZARD" --output "$NEW_DIRECTORY" --threads 2` from the project root using the prior experiment paths and a fresh destination. For the second sampling study use another new directory, `--practice-stage 4` and `--threads 1`. The 1M, 10M, 50M and 100M evaluation milestones identify the first approved generation crossing each input count with its signed losses and retention scores. They never stop the service. No experiment here establishes performance at those scales.

## Approved network trial

The [public trial record](evidence/continuous-education-v1/network.json) contains the schema 3 policy, three two-validator certificates, consensus weight hashes, service events, sampled resources and interrupted checkpoint digests. The policy starts with the measured SFT checkpoint and its existing tokenizer. All seven incorporated updates were produced by real CPU training in the language foundations stage. Each used 12 steps of two 128-token windows. Counts include replay and masked inputs. Losses below are per evaluated token, with lower values preferred.

| Approved generation | Included participants | Cumulative inputs | Reading loss | Knowledge loss |
| --- | --- | ---: | ---: | ---: |
| V0 | SFT seed | 0 | 6.634240 | 6.533741 |
| V1 | Validators A and B, contributor C | 9,216 | 6.517470 | 6.437891 |
| V2 | A and C | 15,360 | 6.485137 | 6.410448 |
| V3 | C and late participant D | 21,504 | 6.434803 | 6.368708 |

B's V2 lesson raised knowledge loss to 6.437920. A and B's V3 lessons raised it to 6.422079 and 6.422803 respectively. Those updates were withheld. Both validators still checked the two independent contributors and approved their V3 aggregate. All four installations agreed on weight hash `sha256:b459e4bebbf3c01be33678d05db3d058c7543258d8a7d903ce110e53aa8e9d4a`. No peer reported two distinct published contribution IDs for the same participant and parent in this trial.

[Full literary evaluation](evidence/continuous-education-v1/approved.json) verified the signed lineage and installed V3 tensors before scoring. Alice improved from 2.801648 to 2.751583 bits/byte and Wizard from 3.279757 to 3.225158. All 70 development probes remained incorrect. Velveteen stayed at stage one.

## Protected evaluation

A single comparison of four frozen checkpoints used 42 previously withheld questions, three per curriculum metric. The private file was checked for repeated questions and exact prompt overlap with known public training and development material. Keep it outside the repository. The [aggregate exam results](evidence/continuous-education-v1/exam.json) contain its digest and model identities. Exact scoring requires every generated answer token and the end marker to match. Answer loss is the token-weighted mean negative log likelihood conditioned on the question and preceding correct answer tokens. Lower is better.

| Checkpoint | Answer loss | Exact |
| --- | ---: | ---: |
| SFT seed | 7.053576 | 0/42 |
| Offline foundation replay | 7.107725 | 0/42 |
| Offline conversation replay | 6.945087 | 0/42 |
| Approved V3 | 7.102643 | 0/42 |

The V3 answer loss regressed by 0.70% despite better literary predictions. Only the offline conversation mix improved mean answer loss. These small samples do not demonstrate coherent conversation, reasoning or mastery. Keep this exam retired from tuning and use independently prepared, unseen questions for the next final comparison.

## Operation and resources

The isolated Linux run lasted 1,713.65 seconds including startup and final publication checks. It used four disposable Holochain conductors on one Intel Core i7-7500U laptop with about 15.3 GiB of RAM, one training thread per peer and 15-second cooling. The original three nodes reached V1 at 636.68 seconds and V2 at 1,045.42 seconds. All four reached V3 at 1,668.53 seconds. One browser start at 182.72 seconds covered the first two approvals, including a refresh, closing the tab and reopening it. Stop during the third lesson saved step 5 of 12. The stopped state survived reload. The completed checkpoint after resume names step 5 as its parent and retains the same assignment. B's peer service was stopped for about 225 seconds. D joined with a reserved public ID, installed V2 directly and published while B was offline. B recovered its enabled preference on restart. The drill stopped all learners after V3 and closed its own conductors.

| Participant | Peak sampled peer RSS (MiB) | Peak sampled directory size (MiB) |
| --- | ---: | ---: |
| A | 521.79 | 666.08 |
| B | 541.58 | 666.09 |
| C | 499.63 | 484.98 |
| D | 475.39 | 142.60 |

The 332 samples were taken about every 15 seconds while each service was reachable. RSS excludes separate conductor and dashboard processes. Directory sizes include local transfer and sandbox data. Memory stayed within the configured budget. Disk use grew as new checkpoints accumulated. This trial did not measure a multi-day plateau. A separate retention test exercises pruning across 24 historical rounds with protected rollback data. The physical machine differs from the requested i7-7600U reference. No service was installed at login.

### Repeated local lessons and storage

A separate [offline resource test](evidence/continuous-education-v1/resources.json) ran 32 consecutive lessons on one CPU thread from the same SFT seed. It used the first of four foundation shards, advanced the local offset by 24 windows per lesson and retained the model in memory. Each lesson initialized AdamW with the network settings, performed 12 steps of two windows, saved its checkpoint and waited 15 seconds before the next lesson. A synthetic list of local model references exercised the learner's three-checkpoint pruning routine. There were no peers, votes, stage promotions or additions to the approved input total.

The run took 860.26 seconds including evaluation. It processed 98,304 inputs with 83,725 supervised or next-token targets. Time in training totaled 161.81 seconds. Samples after each lesson showed 445.18–457.37 MiB RSS, with first-five and last-five medians of 448.92 and 451.92 MiB. Checkpoint payloads after pruning held at 181.001 MiB from lesson 3 through 32. Temporary writes require additional space. These observations exclude Holochain databases, incoming bundles and persistent journals. Final Alice and Wizard losses were 2.780420 and 3.276252 bits/byte. Both were better than the seed and worse than approved V3. Repeated practice on one shard did not match the broader network result. The protected exam remained closed.

### Verification and reproduction

Run `python scripts/ci/verify_education_evidence.py` to validate the public certificate chain, progression, exclusions by membership, final-model references and study identifiers offline. The certificates authenticate validator decisions. Service samples and private-exam aggregates are observations, outside the signed decisions.

For a new isolated drill, prepare the SFT run and verified Alice split above, install the pinned client and Holochain tools, and choose a fresh ignored directory and unused ports. From the project root run `python scripts/ci/run_education.py --root "$NEW_DIRECTORY" --seed-run "$SFT" --source "$ALICE" --browser`. The default contributor dashboard uses loopback port 28662. Give consent and click Train once. To exercise manual cancellation, interrupt an active third lesson and resume it. Omitting `--browser` uses the dashboard API for the initial start. The drill ends at V3 by design. The service itself has no such limit. Use `python scripts/language/approved_study.py --registry "$NEW_DIRECTORY/validator-a/active.json" --generation 3 --alice "$ALICE" --wizard "$WIZARD" --output "$NEW_DIRECTORY/approved.json"` for independent literary scoring. Keep raw logs, local credentials, individual registries and unreleased exams private.

## Controlled reader comparison

[Reproduce the study](INTERNET_EDUCATION.md#reproduce-the-offline-comparison) from the verified 5,263,360-parameter SFT checkpoint above. The seed, tokenizer, four validation partitions and public probes were held fixed. Each arm used 9,216 input positions at context 128, batch two, seed 17 and one CPU thread. A and B ran 36 optimizer steps. C and D reused the same three 12-step signed updates from the common seed. These groups ran serially to isolate the numerical comparison. There were **zero network approvals** in this offline study.

| Condition | Alice b/B | Wizard b/B | Reading b/B | Knowledge b/B | Wizard loss | Wizard perplexity | Answer loss | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT baseline | 2.801648 | 3.279757 | 2.502024 | 2.517942 | 6.71072 | 821.2 | 6.940976 | 0/70 |
| A · Alice and original lessons | 2.761895 | 3.242844 | 2.453721 | 2.470172 | 6.63519 | 761.4 | 6.978123 | 0/70 |
| B · mixed readers and denser exercises | 2.766958 | 3.235377 | 2.444853 | 2.459461 | 6.61991 | 749.9 | 6.890516 | 0/70 |
| C · flat mean of specialist updates | 2.776809 | 3.247200 | 2.459275 | 2.473101 | 6.64411 | 768.2 | 6.940719 | 0/70 |
| D · counted groups of two and one | 2.776809 | 3.247200 | 2.459275 | 2.473101 | 6.64411 | 768.2 | 6.940719 | 0/70 |

Lower is better for bits per UTF-8 byte (b/B), loss and perplexity. Answer loss is the target-token-weighted negative log likelihood over 70 public development answers including end markers. [The measurements](evidence/growth-v1/readers.json) include seven subject breakdowns and underlying token counts. All exact-answer groups, including instructions and conversation, stayed at zero. No private exam was opened.

B improved held-out Wizard prediction and both development text losses compared with A. A retained a small advantage on Alice. Compared with the seed, B worsened foundational answer loss from 6.9488 to 6.9543 and knowledge answer loss from 8.1885 to 8.2079. The mixed reader condition also increased supervised exercise density and used 6,121 target positions against 7,746 in A. This single run cannot isolate the effect of new books, demonstrate understanding, rule out forgetting or justify promotion.

All three signed specialist updates passed both independent gates. Averaging reproduced less of the gain than serial training. Flat and counted reductions produced identical weights and scores, taking 3.18 s and 5.98 s respectively. The run used 306.41 CPU seconds over 387.81 s elapsed and wrote 231,967,432 bytes. Sampled resident memory at arm evaluations reached 564.43 MiB. A and B trained for 17.16 and 36.31 elapsed seconds (about 537 and 254 input positions per second). Other processes competed for CPU. This is insufficient to establish a throughput advantage. No interparticipant bandwidth was consumed by the offline comparison.

The separate [network trial](GROWTH_REPORT.md) exercised the worker with a disposable compact decoder. Its approval counts must never be added to the SFT study or the previous schema 3 lineage.
