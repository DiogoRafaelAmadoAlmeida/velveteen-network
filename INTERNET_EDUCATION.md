# Controlled internet education

## Parallel worker policy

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

These are three texts from **one provider**. Project Gutenberg lists each as public domain in the USA. Carroll died in 1898, McGuffey in 1873 and Townsend in 1900. Review your jurisdiction and the [license](https://www.gutenberg.org/policy/license.html) before enabling downloads. Respect the [robot policy](https://www.gutenberg.org/policy/robot_access.html). The adapter uses the existing PGLAF HTTPS mirror and strips branded notices. For the new books it removes introductory material and excludes the fable index or bracketed illustrations. Historical texts may contain dated or harmful descriptions. The filters do not certify factual correctness or freedom from bias. No raw eBooks or prepared text are redistributed through this repository or DHT. Wizard stays outside the training catalog.

[Simple English Wikipedia](https://simple.wikipedia.org/wiki/Wikipedia:Copyrights), [Wikimedia and Wikibooks](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) need revision-level extraction and attribution review, including imports and share-alike conditions. [OpenStax](https://openstax.org/license) needs edition and asset review. None of these, arbitrary datasets or new Portuguese web resources are enabled. European Portuguese remains in the project-authored seventh stage. A signed catalog change at the schema 3 to 4 boundary pins all three readers. Later hot catalog updates and peer redistribution are outstanding.

## Verification, failure and recovery

The transport connects to the checked public numeric address with the original TLS host name, disables proxy discovery, forbids redirects, requests plain text and rejects other content types and compressed responses. Expected bytes cap each transfer. Only an exact range response can append to a partial file. Preparation checks UTF-8, document quality, contacts, exact duplicates, SimHash neighbors and the seeded split. A mismatched cached split fails closed. Stop the worker and quarantine the offending reader in its own cache before reacquisition. Never edit a policy or expected hash to match a new download.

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
