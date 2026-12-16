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

The new curriculum is not yet a distributed Holochain service. It does not synchronize the roster or stage ledger between peers, choose datasets from Holochain records, track a shared stage across participant disconnections, or autonomously continue after generation activation. The existing decentralized signed contribution and two-validator approval path is unchanged. Before an educational candidate can enter that path, compatible tokenizer/model checkpoint publication, diverse pinned holdouts and a three-conductor language experiment must be validated. No mandatory training coordinator was introduced.

Later-stage replay mixing is not yet implemented. The current protection is local retention gating plus the existing validator comparison against pinned evaluation holdouts. This first experiment showed why that gate matters. Supervised training worsened both held-out books and remains ineligible for promotion.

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

The dashboard streams tokens from the loaded Velveteen checkpoint through a same-origin local SSE route. It supports cancellation, generation controls, context and token-rate status, browser-memory conversation history and optional helpful, incorrect or suggested-correction controls. Feedback and transcripts are not saved or sent for training. The stop route signals local generation cancellation. Server and browser tests cover both streaming and cancellation. The local sandbox blocked a TCP listener during one HTTP integration test, so that one test was skipped here. Its integration path remains in the cross-platform test workflow.

The Velveteen Learning Progress panel reads reproducible JSON snapshots only from an explicitly configured local directory. It charts byte-normalized holdout loss, same-tokenizer perplexity and token NLL, objective-specific training loss, and exact-match categories. How Velveteen Has Evolved compares saved genuine outputs for the same prompt. It labels the active network model separately from an isolated experimental checkpoint. A private local curriculum ledger may be supplied separately. Reports, feedback, conversation content and dataset text are not uploaded.

## Remaining work and next milestones

The next work should prepare larger, clearly licensed English educational material and an unseen protected evaluation set. It should include explicit grammar, comprehension, instruction and factual datasets with source-level manifests. Any data scaling should be profiled incrementally on the i7-7600U-class participant machine and native Apple Silicon, including thermal limits and long-run memory.

The local stage ledger and roster sharding now need a decentralized integration design that binds progress to the existing model lineage without changing validator identities or reducing the two-validator threshold. The next integration test should use at least three disposable Holochain conductors, different compatible stage shards, the current independent evaluation policy, approved activation and exact weight comparison. It must leave the existing pilot conductor and services untouched.

Retention work should add a replay mix from earlier training shards and generation-to-generation holdouts for each unlocked stage. The validators should reject a subject gain that exceeds configured regression tolerances on earlier capabilities. Continuous education remains opt-in follow-on work. It should start only from a verified approved checkpoint, observe CPU and disk budgets, pause safely, and wait for both validators before adopting any new generation.

No evidence currently demonstrates fluent conversation, broad instruction following, robust reasoning, multilingual ability, autonomous educational cycles, accepted language contributions, or three-conductor language lineage recovery. The existing network infrastructure acceptance results use its established pilot lineage and do not imply that these new language checks have passed.
