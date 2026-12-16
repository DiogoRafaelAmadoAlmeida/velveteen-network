# Language dataset catalog

## Project-authored conversation seed

The file english_conversations_v1.jsonl is a project-authored, 30-example English seed under the repository MIT license. It covers short dialogue, grammar, reading, simple facts, context retention, uncertainty and basic instructions. The first experiment split 24 conversations for training and six for validation. This is a pipeline seed, not a broad educational or instruction-following corpus. Do not mix it into an independent text holdout.

## Approved public-domain source catalog

The downloader registry is implemented in src/velveteen/language_data.py. It currently permits two pinned Project Gutenberg text sources.

| Source ID | Title | Training role in the first experiment | Provenance |
| --- | --- | --- | --- |
| pg-alice-11 | Alice's Adventures in Wonderland | English pretraining source | Project Gutenberg eBook 11, SHA-256 01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e |
| pg-wizard-55 | The Wonderful Wizard of Oz | Independent holdout. Its validation partition was used in the first experiment | Project Gutenberg eBook 55, SHA-256 969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75 |

The registry records authors, publication dates, source pages, licenses, exact byte sizes, hashes, a 16 MiB per-source cap, a pinned HTTPS mirror and source-specific review notes. Downloads resume from bounded partial files and verify their final size and SHA-256. Preparation removes Project Gutenberg headers and footers. Raw eBooks are not redistributed here. Read the source license, [Project Gutenberg policy](https://www.gutenberg.org/policy/license.html) and [mirror instructions](https://www.gutenberg.org/MIRRORS.ALL) before adding another source. Public-domain status varies by jurisdiction.

Prepared manifests retain original file hashes, source and license metadata, filtering counts, split IDs and hashes. The preparation pipeline normalizes Unicode, filters short and noisy text, uses a simple English/Portuguese language heuristic, removes email- and telephone-like content, exact-deduplicates and removes near duplicates with 64-bit SimHash.

## Streaming corpora

For larger local plain-text files, velveteen prepare-streaming-text processes paragraphs incrementally and stores exact and near-duplicate indexes in SQLite. Its default maximum input is 1 GiB. Lower that bound for constrained machines. Streaming preparation is tested with fixtures but has not yet been profiled on gigabyte-scale text. It does not download, crawl or execute content from arbitrary sources.

## Source review notes

TinyStories metadata was reviewed. The source is a large synthetic story corpus under CDLA-Sharing-1.0 terms and its paper describes GPT-3.5/GPT-4 generation. It was not downloaded for the first experiment. Wikimedia dumps were considered but not used because attribution and share-alike requirements need a separate license and redistribution review. Future additions should record exact source revision, language, original license, attribution, redistribution obligations, content checksum, filtering and split rules, and the intended training or holdout role.
