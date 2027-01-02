# Controlled internet education

## Train Velveteen in the desktop app

The [desktop app](desktop/README.md) uses one shared model for every conversation. Review the disclosure each time you open it. **Join Velveteen Network** publishes a signed profile and lets other computers use your processor, memory and storage through Holochain. Your computer can help train for others while its own book reader is off. Choose **Quit** to leave without joining.

**Use public text only.** Chat messages stay out of training, but intermediate values and gradients can reveal prompts and training text. If no other computers are online, yours can still answer with the saved shared layers when it has enough memory and a copy of every layer. Other computers can reconnect automatically.

**To start the reader**, choose **Train** and confirm on each computer allowed to download books. Opening the app, joining and chatting never request a book. A new workspace needs internet access for its first book. The reader looks for new English books on PGLAF’s Project Gutenberg mirror. The mirror at `gutenberg.pglaf.org` can see your IP address, requested books and request times. It receives no chat text, keys or checkpoints.

**Before downloading**, check your local rights and review the Project Gutenberg [license](https://www.gutenberg.org/policy/license.html) and [robot policy](https://www.gutenberg.org/policy/robot_access.html). The app checks U.S. public domain metadata automatically. It cannot verify rights in your jurisdiction or identify every contributor. Historical texts can contain errors, prejudice and harmful descriptions.

**Stop training** turns off this computer’s reader. The computer can still contribute to other readers. Choose **Disconnect and quit** or close the app to stop participating. Starting the reader again requires fresh consent.

### Mixed curriculum

In v0.1.16-alpha, **Train → Include six other subjects** starts a rotation alongside the online book reader. Training still needs an explicit confirmation. The option starts checked in the dialog. Clear it for books only. The reader keeps separate positions and adaptive rates for each subject and for books. Normally it alternates one subject window and one book window, rotating through all six subjects before repeating. During [network retention](MODEL_PARALLEL.md#network-retention) recovery, the reader can use up to half of the supplemental turns for subjects that need extra practice. If only literature needs practice, the reader adds one book window every two supplemental turns. The book can resume mid-paragraph. When the mirror has no usable book, bundled lessons can continue during retries.

| Subject | Training material | Examples |
|---|---|---|
| Mathematics | [Original worked problems](src/velveteen/formal_lessons.py) | Arithmetic, equations, fractions, geometry and units |
| Science | [Quantitative exercises](src/velveteen/formal_lessons.py) | Motion, energy, waves, density and astronomy |
| Programming | [Python examples](src/velveteen/formal_lessons.py) | Reading short programs, expected outputs and explanations |
| Languages | [Original parallel texts](src/velveteen/language_lessons.py) | English, European Portuguese, Spanish, French, German and Japanese |
| Dialogue and reasoning | [Original exchanges](src/velveteen/language_lessons.py) | Following a correction, resolving a reference, clarifying a request or reasoning about constraints |
| Contemporary knowledge | [Dated questions and references](src/velveteen/modern_lessons.py) | [Spaceflight](https://www.nasa.gov/blogs/missions/2026/04/11/artemis-ii-astronauts-back-in-houston-reunite-with-families/), [climate observations](https://wmo.int/publication-series/state-of-global-climate/state-of-global-climate-2025), technology and public infrastructure |

Five generators produce 4,096 training examples each in this edition. The contemporary collection adds 72 training questions from 18 primary sources. Eight more questions from two separate sources are reserved for checks. This is a dated snapshot reviewed on 31 December 2026. A reviewed curriculum update is needed to refresh it. The program opens no new websites, runs no example code and uses no private chat text. The original lesson wording is provided under CC0-1.0. The references identify the facts behind it and retain their own terms.

**How to read progress.** A unit has up to 16 examples. A training attempt processes one window, which can cover part of an example. The subject total counts accepted updates across all its units. Rejection advances the reading position without changing the model. The six sets of examples repeat after a full pass. Different computers can begin at different units. Only books require a download.

**Protection and limits.** The original full evaluation must still improve for each accepted training step. Before the first mixed lesson, this computer also records the existing model’s losses on separate passages of English prose and eight reserved examples per new subject. New proposals must stay within numerical tolerance of each starting score. A subject proposal must also improve its own score compared with the current model. These checks stay active after a restart or switching back to books only. They measure next-token prediction on small samples. They cannot establish general mastery or guarantee every ability will be retained. No score or passage from a private chat is used.

### How Velveteen picks the next book

1. **Find candidates.** During training, the [local scheduler](src/velveteen/book_discovery.py) checks the mirror’s machine-readable catalog on first use and refreshes it after 24 hours. It looks for English texts with subject or bookshelf terms such as fiction, stories, folklore and fables. It excludes the original three reader IDs and the Wizard evaluation ID, and screens titles and authors for other editions. The first choice is the lowest eligible ID. The remaining order varies by learner identity. Newly listed IDs take priority over the backlog on refresh.
2. **Check the edition.** The [downloader](src/velveteen/language_data.py) builds fixed HTTPS paths from numeric IDs. It never follows catalog links or accepts arbitrary URLs. The book’s separate metadata must identify the same Project Gutenberg ID, English text, U.S. public domain status, a single credited creator who died before 1930 and a UTF-8 plain-text edition no larger than 512 KiB. The downloaded text must match the declared size, ID, title and language, with valid book boundaries.
3. **Prepare the text.** Velveteen removes the surrounding notices, filters passages and removes exact and near duplicates within the book. It splits the passages reproducibly and checks that both partitions contain more than one context window of tokens. A matching ID, normalized title, raw file or collection of prepared passages marks a duplicate. The learner also rejects matches with evaluation files or datasets and exact copies of evaluation paragraphs in training. These checks can miss excerpts, paraphrases and alternate editions.
4. **Record the source.** The local manifest includes source and license information, the author, and SHA-256 hashes of the metadata, downloaded text and both splits. The learner signs a receipt for that edition and rechecks the prepared text before use. The hashes record what this computer received. Newly discovered editions have no independently reviewed hash in advance. The metadata and text come from the same mirror.

### Reading progress and chat

Velveteen Network v0.1.16-alpha includes [adaptive reading](MODEL_PARALLEL.md#adaptive-reading). Only first-pass work advances book and subject positions. Selected retries and reviews use verified training passages from the existing local cache or bundled units, with the same checks on proposed weights. All attempts count in Learning Health. Practice cannot turn a reserved paragraph into training text.

In v0.1.16-alpha, the shared reader works through the entire prepared book. It follows the original order within each split. About 80% of eligible paragraphs supply training examples. The reader scores the remaining paragraphs separately without changing weights. **Book progress** counts next-token predictions in the training split, including the last short passage.

**Resuming after an upgrade.** Keep your workspace, choose **Train** and confirm. The reader resumes an unfinished pass first. It alternates previously sampled editions with new books when both are available. Earlier releases did not record every sampled position, so the first full pass through each of those books starts at the beginning. The reader checks cached copies, requests missing editions again from the approved mirror and defers unavailable or changed copies. Your model, identity and signed history stay in place.

The **Accepted updates** counter shows how many attempts on this book passed the independent evaluation. A rejection advances the reading position and keeps the previous model. Only a verified improvement can advance the shared generation. The next round starts as soon as any upload and required checks finish. A full book can take many rounds and the accepted checkpoints need disk space.

The **Learning rate** value controls the size of each proposed change. It starts at 0.001, halves after three consecutive rejections and rises by 25% after two consecutive acceptances. The desktop reader keeps it between 0.00001 and 0.01. Each computer saves its own rate and reading position. Stopping midway through a passage leaves that passage for the next attempt.

Before replying, chat uses the latest fully verified generation available. [Network generation and Local generation](MODEL_PARALLEL.md#how-progress-is-counted) can differ while layers are unavailable or still being verified.

### Legacy browser learning

The following local checkpoint and update-sharing controls belong to the separate [browser dashboard](README.md#learn-on-one-computer-and-add-peers). For this workflow, review and select the consent box before each session. It covers discovery, downloads and CPU training, including local experts when enabled. If connected to Holochain, it also covers sharing signed updates and evaluating peer models. Choose **Train Velveteen now** to start and **Stop training now** to stop. Private chats stay out of training.

**New books tried** counts distinct discovered books with completed attempts. **Rounds completed** also includes repeated attempts, earlier three-book rounds and updates that failed evaluation. An interrupted round can resume with its verified book.

Each attempt starts from the selected local checkpoint. Chat switches to a new training result only if it passes the safety checks and improves next-token loss on the separate *Wonderful Wizard of Oz* holdout. A rejected decoder update can still be followed by a useful [expert](EXPERTS.md) trained on that book. Each computer evaluates both the expert and the routed result independently. Open **Verified generation history** to see the title behind each accepted local reading update. A lower loss on this book does not establish better conversation.

Holochain is optional for learning and is the only way participants exchange updates. A signed update describes the latest accepted training round and carries cumulative weight changes from the common seed. It can include earlier offline learning and reveal training information. Book text stays local. A receiving computer checks the peer model and a 50/50 blend with its own model separately. It adopts the blend only if both pass local evaluation. Computers can keep different models. While connected, the peer can also store and serve other authors’ verified expert shards even when training is off. Disconnect to stop replication.

### Download recovery for both readers

| Dashboard status or problem | What happens next |
| --- | --- |
| Skipped book | The learner skips missing, duplicate or ineligible editions and checks up to five candidates per batch. If all five fail verification, it pauses for ten seconds before looking again. |
| Mirror unavailable | The learner retries automatically, with delays from ten seconds to five minutes. If a refresh fails, the learner can keep checking IDs from the previous schedule. During an outage the desktop reader can continue an unfinished book from a verified cached copy. The legacy browser reader can also reuse previously installed three-book splits. Without a usable copy the reader waits. |
| Waiting for new books | No eligible new or unfinished books are currently available. The reader checks again automatically and skips completed books. You can stop during the wait. |
| Storage paused | Stop training and check available disk space. In the legacy browser workflow, local learning defaults to 2 GiB. Select 4 or 8 GiB before starting again if you have room. The service keeps existing checkpoints and resets the choice at restart. |

Discovery never falls back to the CC0 sample. It keeps up to five prepared books in the reader’s `books.sqlite3` database. On desktop this lives under `workspace/parallel/shared-v2/model`. In the browser workflow it lives in the evolution directory. The schedule, receipts and attempt counts survive ordinary cache eviction. Keep the [whole workspace](desktop/README.md#keep-your-workspace-safe) together when upgrading or backing up. Never delete the database to clear the cache or edit a hash to accept a changed book.

### Command-line reading modes

For the [local evolution command](README.md#learn-on-one-computer-and-add-peers), keep `--evolution-dir`, the identity, seed, original training dataset and separate evaluation data. Append `--internet-education --discover-books` to `velveteen serve` for automatic discovery. Add `--experts` to the server for expert training and to the connected evolution peer for replication. Using `--internet-education` alone keeps the original three books from v0.1.1-alpha. Both modes require confirmation in the dashboard and work with or without Holochain. Closing a browser tab leaves the server running. Use **Stop training now** to end a session.

The [original rotation](src/velveteen/internet_learning.py) downloads Alice, McGuffey and Aesop on demand, in that order. It checks the mirror once at session start when the first book is cached, verifies each split against its pinned ID, and advances `reading.json` after each completed attempt. It uses a dedicated 8 MiB cache, a 512 KiB limit per book and a 256 KiB/s transfer limit. Discovery preserves this cursor and can reuse verified copies during outages.

For a damaged **three-book cache** only, stop training and quit the app or server. Move just the `readers` folder inside the evolution directory aside. Keep `reading.json`, the discovery database, identity, model files and signed history in place. Start a new three-book session to download the reviewed copies again. If the mirror itself changed, wait for a reviewed catalog update.

## Separate experimental protocols

The assignment, consent and quorum rules below apply to earlier network experiments. They do not govern desktop model selection.

### Parallel worker policy

The [experimental scheduler](PARALLEL_TRAINING.md) assigns exact windows on the same approved Alice, McGuffey and Aesop splits. Each worker verifies the local split identity, reader, offsets, tokenizer and training dimensions. Its signature binds the assignment and lease to the parent. Expired work can move to an eligible reserve using a certified handover. A repeated range is replay, and the curriculum cursor advances only over an accepted contiguous prefix.

The private trials use already verified local material and a zero download allowance. A trial does not measure internet acquisition or increase the catalog. No reader text, holdout data, private conversations or retired assessment prompts enter the DHT or the public evidence. Future peer sharing of licensed material must use Holochain. Follow the HTTPS rules below for approved external sources.

The consent-controlled learner fetches only the reader selected for its current parent. It has no search endpoint, URL parameter, crawler or route from chat to training. Keep the peer and conductor running. Closing the dashboard does not revoke consent. The mirror can observe an IP address, requested book and timing. Neither keys nor prompts are sent.

## Reviewed English resources

The [versioned manifest](src/velveteen/catalog.py) binds resource IDs, subjects, first stage, difficulty, revision hashes, pipeline, prepared split IDs and redistribution flags to the policy. [Source records](src/velveteen/language_data.py) specify publisher links, attribution, raw size and hash, license and review notes. Each successful prepare records local verification time and whether it used a download or a previously verified file. The pinned revision is the SHA-256 digest. The mirror can change.

| Resource | Provenance and role | Bytes | Train / validation passages |
| --- | --- | ---: | ---: |
| [Alice, PG 11](https://www.gutenberg.org/ebooks/11) | Lewis Carroll, narrative vocabulary | 174,311 | 598 / 150 |
| [Second Eclectic Reader, PG 14668](https://www.gutenberg.org/ebooks/14668) | William Holmes McGuffey, elementary reading | 121,639 | 474 / 119 |
| [Three hundred Aesop’s fables, PG 21](https://www.gutenberg.org/ebooks/21) | Aesop, George Fyler Townsend translation, guided comprehension | 272,338 | 326 / 82 |

These are three texts from **one provider**. Project Gutenberg lists each as public domain in the USA. Carroll died in 1898, McGuffey in 1873 and Townsend in 1900. Review your jurisdiction and the [license](https://www.gutenberg.org/policy/license.html) before enabling downloads. Respect the [robot policy](https://www.gutenberg.org/policy/robot_access.html). The adapter uses the existing PGLAF HTTPS mirror and strips branded notices. For the pinned Aesop and McGuffey editions it removes introductory material and excludes the fable index or bracketed illustrations. Historical texts may contain dated or harmful descriptions. The filters do not certify factual correctness or freedom from bias. No raw eBooks or prepared text are redistributed through this repository or DHT. Wizard stays outside the training catalog.

[Simple English Wikipedia](https://simple.wikipedia.org/wiki/Wikipedia:Copyrights), [Wikimedia and Wikibooks](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) need revision-level extraction and attribution review, including imports and share-alike conditions. [OpenStax](https://openstax.org/license) needs edition and asset review. None of these, arbitrary datasets or new Portuguese web resources are enabled. European Portuguese remains in the project-authored seventh stage. A signed catalog change at the schema 3 to 4 boundary pins all three readers. Desktop discovery cannot change this signed catalog. Updating it again or redistributing books through peers would require separate protocol work.

## Verification, failure and recovery

**Mirror metadata since v0.1.13-alpha.** The mirror added an ISBN and updated the footer on Alice, Aesop and the independent Wizard evaluation book. The downloader accepts each reviewed revision only at its exact size and SHA-256 digest. It restores the original notices locally and verifies the entire original file again before committing it to the cache. Both sizes and hashes appear in the download result when this happens. Existing files, signed catalog entries, prepared split IDs and the evaluation set stay unchanged.

For the three pinned readers, the transport connects to the checked public numeric address with the original TLS host name, disables proxy discovery, forbids redirects, requests plain text and rejects other content types and compressed responses. Expected bytes cap each transfer. Only an exact range response can append to a partial file. Preparation checks UTF-8, document quality, contacts, exact duplicates, SimHash neighbors and the seeded split. A mismatched cached split fails closed. Stop the worker and quarantine the offending reader in its own cache before reacquisition. Never edit a policy or expected hash to match a new download.

The default raw limit is 512 KiB per reader. Schema 4 reserves space within an 8 MiB dedicated cache. Adjust `--education-download-kib` and `--education-cache-mib` within the supported ranges. The shared peer rate is set with `--sync-rate-kib`. One advisory lock serializes preparation within a cache. Downloads check stop between chunks and rate sleeps. Transient errors use the peer's bounded backoff. A verified cache can avoid the origin, but the worker still needs network eligibility. A missing validator quorum prevents approval. Independent offline work during full peer disconnection is not implemented.

## Prepare offline readers for open training

The [open training trial](OPEN_TRAINING.md) accepts all three pinned local splits. To reuse verified material, set `ALICE` to the prepared Alice directory and `READERS` to the directory containing `pg-reader-14668` and `pg-aesop-21`. Point both variables at prepared data and keep the paths stable across restarts.

If you need to acquire the books, review the source terms above first. From the project root, this example uses the approved HTTPS adapter one reader at a time. It checks existing entries before use and downloads only missing material into a dedicated local cache.

```sh
. .venv/bin/activate
export READERS="$PWD/work/open-readers"
export ALICE="$READERS/alice"
python - "$READERS" <<'PYTHON'
from pathlib import Path
from threading import Event
import sys, time
from velveteen.catalog import SPLITS, acquire_reader
for key in SPLITS:
    data = acquire_reader(Path(sys.argv[1]), key, 524288, Event(), 262144)
    print(key, data.manifest["dataset_id"])
    time.sleep(2)
PYTHON
```

Use these paths for the [joining command](PHYSICAL_NETWORK_TESTING.md#join-an-open-training-trial). The launcher checks each split against the signed curriculum’s catalog before registration. It prepares the two public evaluation fixtures locally on first use and verifies their IDs on every launch. The open trainer has a zero download allowance. A missing or mismatched split needs local repair before joining. Holochain carries enrollment, assignments and model transfers. The trial does not redistribute the books.

## Reproduce the offline comparison

Use the verified language experiment SFT seed and approved Alice and Wizard splits. Set `LAB` to a new ignored directory. The two acquisition calls below run serially and reuse verified cache entries.

```sh
. .venv/bin/activate
LAB=work/new-reader-study
mkdir -p "$LAB"
python - "$LAB/readers" <<'PY'
from pathlib import Path
from threading import Event
import sys, time
from velveteen.catalog import acquire_reader
for key in ("pg-reader-14668", "pg-aesop-21"):
    data = acquire_reader(Path(sys.argv[1]), key, 524288, Event(), 262144)
    print(key, data.manifest["dataset_id"])
    time.sleep(2)
PY
python scripts/language/reader_study.py --seed "${SFT:?}" --alice "${ALICE:?}" --wizard "${WIZARD:?}" \
  --readers "$LAB/readers" --output "$LAB/comparison"
python scripts/language/review_study.py --seed "$SFT" --study "$LAB/comparison" --output "$LAB/reviews"
```

Measured outcomes and confounders are in [Language development](LANGUAGE_DEVELOPMENT.md#controlled-reader-comparison). Never train on the public development keys or open the retired exam.
