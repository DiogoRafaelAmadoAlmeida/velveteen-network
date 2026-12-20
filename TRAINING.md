# Training

## Data policy and preparation

Do not train on private user conversations without explicit authorization. Use a corpus with recorded source and license metadata. The original CC0 fixture remains available for automated smoke tests, offline command-line training and verification of earlier selections. Desktop discovery never substitutes it for an unavailable book.

### Desktop book discovery

The desktop also trains [sparse experts](EXPERTS.md) from the current source with a separate optimizer. A selected expert can change the next chat reply independently of the checkpoint generation. A connected peer can keep redundant copies while idle. Starting a training session requires fresh consent before publishing local experts or evaluating peer files for use in chat.

The [desktop training loop](INTERNET_EDUCATION.md) requires fresh consent for automatic discovery, downloads and CPU training each session. It checks PGLAF’s Project Gutenberg catalog daily while training and screens English books for U.S. public domain metadata and a single credited author who died before 1930. Check local rights before downloading. The learner records hashes on acquisition and verifies the prepared split against a locally signed receipt. Only the four editions listed by `velveteen dataset sources` have advance review and pinned checksums.

Each round samples passages from one book. A completed attempt advances the reading schedule even when the candidate fails evaluation. During an outage, the learner can reuse verified books while retrying. Once the learner has tried every eligible book in a healthy catalog, it waits for a refresh. **New books tried** counts distinct discovered books sampled. A round may cover only part of a book.

Each candidate continues from the selected checkpoint with the existing tokenizer and AdamW state. The book’s own validation split is separate from the *Wonderful Wizard of Oz* holdout used to select improvements for chat. The next reply uses the new checkpoint only after local checks pass. Earlier learning can also contribute to a signed cumulative Holochain update if you enable sharing. See [local evaluation and peer adoption](ARCHITECTURE.md#local-learning-and-asynchronous-exchange).

For the [command-line learner](README.md#learn-on-one-computer-and-add-peers), use `--internet-education --discover-books` with `--evolution-dir` to enable discovery. Using `--internet-education` alone keeps the original three books, Alice, McGuffey and Aesop. Neither mode changes the catalog for the controlled studies or signed curricula.

### Reviewed sources and local datasets

The reviewed public corpus catalog is available with **velveteen dataset sources**. The initial study downloads small, checksummed Project Gutenberg texts over HTTPS, verifies their exact sizes and SHA-256 hashes, and resumes bounded partial downloads. Preparation strips site headers and footers, normalizes Unicode, detects English or Portuguese with a documented heuristic, filters short or noisy passages and contact-like strings, exact-deduplicates, removes near duplicates, and writes hashed, deterministic training and validation splits. Read each manifest before use. The four approved English texts do not establish filter quality on broad or multilingual corpora.

For larger local UTF-8 corpora, **velveteen prepare-streaming-text** reads paragraphs incrementally and uses SQLite-backed exact and near-duplicate indexes. The default input limit is 1 GiB and can be lowered with **--max-bytes**. The first experiment used the small approved download path. Streaming preparation is covered by tests, but has not yet been profiled on a gigabyte-scale corpus.

~~~bash
velveteen dataset sources
mkdir -p work/language-development/raw
velveteen dataset download pg-alice-11 --output work/language-development/raw/alice.txt
velveteen dataset prepare pg-alice-11 \
  --input work/language-development/raw/alice.txt \
  --output data/processed/alice-v1
velveteen dataset download pg-wizard-55 --output work/language-development/raw/wizard.txt
velveteen dataset prepare pg-wizard-55 \
  --input work/language-development/raw/wizard.txt \
  --output data/processed/wizard-holdout-v1
~~~

Do not add a source to the downloader without reviewing its exact source, license, redistribution conditions, size limit and integrity strategy. Public accessibility alone is not permission. Raw downloads remain local and are not committed.

## Tokenizer

The tokenizer begins with all 256 byte values, so it can round-trip arbitrary UTF-8. Version 2 can reserve five distinct conversation tokens. The tokenizer identity includes its complete immutable vocabulary, schema and chat-token settings. It is trained on the training partition only. A compatible aggregation requires the same tokenizer identity.

**scripts/language/benchmark_tokenizers.py** compares requested vocabulary sizes of 2,048, 4,096, 8,192 and 16,384. On the first English corpus, 2,048 was the practical initial choice. Larger requests produced fewer tokens per word, but the model's embedding table also grows with vocabulary. Accented Portuguese and mixed Unicode probes round-tripped because of byte coverage. That test does not establish Portuguese vocabulary or comprehension. Train on representative Portuguese material before making such a claim.

## Model and objectives

The current language experiment used a 5,263,360-parameter decoder with six Transformer blocks, four attention heads, a 256-dimensional embedding, a 128-token context and a 2,048-token chat tokenizer. It started with random weights and used CPU float32.

General pretraining predicts the next token across the training text. Supervised conversation training uses structured user and assistant messages and masks the loss to assistant response tokens and conversation-end markers. Training remains seeded and uses AdamW, warmup, cosine decay, gradient clipping, validation, safe tensor checkpoints and optimizer/RNG recovery. Per-checkpoint local progress records the number of source documents actually sampled. A compressed local sidecar preserves document coverage on resume and stays outside the checkpoint artifact bundle. If resuming an older checkpoint without that sidecar, reported coverage is marked incomplete.

The project-authored English conversation examples are licensed under MIT and are small pipeline seeds. They do not represent broad instruction data. Keep assistant responses generated by the model. There is no answer dictionary or external inference service.

Run the end-to-end initial study with the approved prepared text, fixed evaluation fixtures and clean output directories:

~~~bash
python scripts/language/run_initial_experiment.py \
  --pretraining-dataset data/processed/alice-v1 \
  --heldout-dataset data/processed/wizard-holdout-v1 \
  --conversation-input data/language/english_conversations_v1.jsonl \
  --conversation-dataset work/language-development/conversations-v1 \
  --evaluation-cases data/evaluation/language_en_v1.jsonl \
  --session-cases data/evaluation/language_sessions_en_v1.jsonl \
  --pretraining-run work/language-development/pretraining-v1 \
  --conversation-run work/language-development/sft-v1 \
  --output work/language-development/progress/experiment-v1.json
~~~

The command refuses to overwrite output directories. It evaluates random initialization, after pretraining, and after supervised training with fixed prompts, decoding settings and an independent text holdout. Use new versioned output paths for each run. The report stores checkpoint and tokenizer IDs, dataset hashes, metrics, and genuine outputs. It does not publish checkpoints or register them as network models.

## Curriculum and sharding

**velveteen curriculum list** describes seven capability stages. Each stage has named metrics and advances only when every required score reaches 0.80 and earlier tracked scores have not fallen by more than 0.05. Values are objective inputs from the local evaluation process. The CLI records them in a private local ledger. It cannot infer an evaluation score or authorize a network generation.

To give each participant a complementary shard, all participants need the same JSON array of stable participant IDs. The sorted roster deterministically assigns a unique shard index, with one shard per participant and no overlapping training documents. Include public Holochain participant IDs or stable local IDs, never private keys. The roster must contain between two and 1,024 unique IDs, and the number of shards equals the roster size. The current CLI supports text and supervised-conversation datasets. It copies the prepared validation partition into every shard for local evaluation.

~~~bash
velveteen curriculum list
velveteen curriculum shard \
  --dataset data/processed/alice-v1 \
  --output work/language-development/shards/participant-a \
  --ledger work/language-development/progress/participant-a.json \
  --participant-id participant-a \
  --participant-roster work/language-development/participants.json
~~~

The local ledger tracks completed-shard tokens and sampled-document coverage across restarts. This is a local experiment facility. It does not discover participants through Holochain, replicate progress to peers, select a curriculum stage on behalf of the network, or supersede the existing two-validator approvals. For shared learning, use the [schema 3 setup](CONTINUOUS_EDUCATION.md). The peer mixes literature, stories, masked dialogue and prior-stage replay. Both validators independently evaluate individual deltas, the combined model and retention before approving a generation.

## Dashboard and privacy

In the desktop app, **Stop training now**, closing the app or changing connection mode ends the session. With a command-line dashboard, closing the browser tab leaves the server running.

The [schema 3 educational peer](CONTINUOUS_EDUCATION.md) has its own consent policy. Connect, check sharing consent and click **Train Velveteen now**. The peer persists that choice independently of the browser. **Stop training now** suspends learning and sharing new work while keeping checkpoint sync available. The details panel separates local source coverage and input counts from approved generation counts. A zero score means the measured answer key was missed. A dash means no reading is available.

The local dashboard can stream responses from its loaded Velveteen model, stop generation, adjust temperature and response length, and retain a browser-only conversation history. Language reports remain local and are served only from the directory supplied to **velveteen serve --language-progress-dir**. The loopback API can include a local curriculum ledger supplied with **--curriculum-ledger** and **--curriculum-participant-id**.

~~~bash
velveteen serve --run artifacts/seed-run \
  --language-progress-dir work/language-development/progress \
  --curriculum-ledger work/language-development/progress/participant-a.json \
  --curriculum-participant-id participant-a
~~~

Open [the local report endpoint](http://127.0.0.1:8000/api/language-progress) to inspect verified JSON snapshots, recorded responses and available training metrics. Reading an isolated experiment report leaves the active checkpoint unchanged.

User conversations remain in browser memory. Never automatically train on private conversations. Review and sanitize any future opt-in feedback corpus before preparing it for training.

## Interpreting early runs

Perplexity depends on tokenizer size and must not be used by itself to compare different tokenizer lineages. Bits per UTF-8 byte is also reported for a byte-normalized comparison. Neither metric proves comprehension or conversation ability. A small public test prompt suite may be memorized, and a public literary holdout is not a hidden benchmark. Preserve a separate, unseen test source for future selection and validation.

The first experiment used one English book for training, a second public-domain book as a separate holdout, and 30 authored conversation examples. It lowered held-out next-token loss after pretraining. The short supervised phase regressed both literary holdouts and did not answer any of four answer-key prompts or either name-retention turn. Do not describe the resulting model as fluent or conversational. Read **LANGUAGE_DEVELOPMENT.md** for the architecture measurements, actual transcript examples, results and remaining work.
