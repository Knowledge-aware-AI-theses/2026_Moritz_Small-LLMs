# Index Building Details

This document explains how `04_index/build_index.py` works. The short version:
the script does not scan OLMo-mix text directly. It consumes raw unigram
sentence postings that were already emitted by `03_subcorpus/topic_syntactic_filter.py`
and optionally `03_subcorpus/semantic_rescue.py`, compacts them into a static
inverted index, computes collection statistics, and writes a DuckDB catalog
over the resulting Parquet files.

The current index is intended to work first for the `wiki` pilot and later for
the full topic-prefiltered plus lexical/semantic-rescue pretraining subcorpus.
The wiki run is only a scale gate; it uses the same index layout and code path
as the full run.

## Input Contract

The script expects one or more `--subcorpus` output directories with these files:

| path | produced by | meaning |
| --- | --- | --- |
| `sentence_postings/*.parquet` | `03_subcorpus/topic_syntactic_filter.py`, `03_subcorpus/semantic_rescue.py` | Raw unigram postings with `term`, `sentence_id`, `doc_id`, and `tf`. |
| `sentences/*.parquet` | `03_subcorpus/topic_syntactic_filter.py`, `03_subcorpus/semantic_rescue.py` | Sentence records, including text and provenance through `doc_id`. |
| `documents/*.parquet` | `03_subcorpus/topic_syntactic_filter.py`, `03_subcorpus/semantic_rescue.py` | Retained document records, including source subset, shard, row, text, metadata, and retention path. |

The raw postings are already normalized by the subcorpus stage. The index stage
therefore does not tokenize or normalize text again. That keeps the expensive
corpus scan separate from reusable index experiments.

## Output Contract

The index builder writes these artifacts under `--output-dir`:

| path | meaning |
| --- | --- |
| `partial_postings/<raw-chunk-key>/partition_id=*/data_*.parquet` | Intermediate per-raw-chunk postings, partitioned by `hash(term) % partitions`. |
| `postings/partition_id=*/postings.parquet` | Final compact postings. These are the inverted lists. |
| `partition_term_stats/partition_id=*.parquet` | Per-partition term statistics used to build the global lexicon. |
| `lexicon.parquet` | One row per term: collection frequency, sentence frequency, document frequency, BM25 idf, and partition id. |
| `lexicon.jsonl` | Human-inspectable copy of the lexicon. |
| `term_kgrams.parquet` | Character k-grams over lexicon terms for fuzzy query-term resolution. |
| `sentence_stats.parquet` | Sentence length statistics for scoring. |
| `document_stats.parquet` | Document-level aggregate index statistics. |
| `collection_stats.json` | Global collection totals and BM25 defaults. |
| `index.duckdb` | Catalog with views over the Parquet artifacts and subcorpus files. |
| `checkpoints/raw_postings/*.complete.json` | Restart markers for raw posting chunk ingestion. |
| `checkpoints/final_partitions/*.complete.json` | Restart markers for final partition compaction. |
| `checkpoints/final_artifacts/*.complete.json` | Restart markers for final global artifacts such as sentence stats, lexicon, k-grams, and the catalog. |
| `manifest.json` and `manifests/build.json` | Build summary, paths, counts, and timings. |

The final postings are partitioned by term hash so large full-corpus runs do not
need to materialize one huge posting table as the main storage object.

## High-Level Data Flow

```text
sentence_postings/*.parquet
    -> ingest each raw posting chunk
       -> partial_postings/<chunk>/partition_id=*/...
    -> compact each partition across all chunks
       -> postings/partition_id=*/postings.parquet
       -> partition_term_stats/partition_id=*.parquet
    -> compute checkpointed global artifacts
       -> manifests/finalization/collection_counts.json
       -> lexicon.parquet
       -> sentence_stats.parquet
       -> document_stats.parquet  [optional]
       -> lexicon.jsonl           [optional]
       -> term_kgrams.parquet
       -> collection_stats.json
    -> create DuckDB catalog
       -> index.duckdb views over postings, lexicon, stats, sentences, documents
    -> write manifest
```

## Call Graph

The main runtime path is:

```text
main()
    -> parse_args()
    -> build_index()
        -> clean_for_rebuild()             [only when --force is set]
        -> prepare_output_dirs()
        -> discover_parquet_files()
        -> configure_duckdb()
        -> ingest_raw_posting_chunk()      [for every raw posting file]
            -> source_signature()
            -> stable_key()
            -> marker_matches()
                -> read_json()
            -> duckdb_string()
            -> atomic_write_json()
        -> finalize_posting_partition()    [for every partition id]
            -> partial_partition_paths()
            -> final_partition_signature()
            -> marker_matches()
                -> read_json()
            -> duckdb_string_list()
            -> duckdb_string()
            -> atomic_write_json()
        -> write_final_artifacts()
            -> collection_counts checkpoint block
            -> sentence_stats checkpoint block
            -> document_stats checkpoint block  [optional]
            -> lexicon checkpoint block
            -> lexicon_jsonl checkpoint block   [optional]
            -> term_kgrams checkpoint block
            -> collection_stats checkpoint block
        -> create_duckdb_catalog()
            -> discover_parquet_files()
            -> duckdb_string_list()
            -> duckdb_string()
        -> atomic_write_json()
```

Query-time retrieval is handled in `05_tracing`:

```text
precompute_*_representations.py
    -> query-side representation artifacts
trace_*.py
    -> lexical_search.py helpers
    -> BM25 SQL over postings, lexicon, sentence_stats
    -> optional joins to sentences and document_provenance
```

The utility functions are deliberately small because the index build is mostly a
sequence of large DuckDB transformations with restart markers around them.

## Function-by-Function Explanation

### `parse_args()`

Defines the command-line interface. Required arguments are:

- `--subcorpus`: directory produced by the subcorpus stage. Repeat this option
  to integrate lexical and semantic-rescue outputs into one index.
- `--output-dir`: directory where the index should be written.

Optional arguments are:

- `--duckdb`: explicit DuckDB catalog path. Defaults to `<output-dir>/index.duckdb`.
- `--partitions`: number of term-hash partitions. Defaults to `64`.
- `--duckdb-threads`: optional DuckDB thread count.
- `--memory-limit`: optional DuckDB memory limit, such as `96GB`.
- `--force`: remove existing index artifacts in the output directory before rebuilding.

### `main()`

This is the script entry point. It parses CLI arguments, resolves the output and
DuckDB paths, calls `build_index()`, then prints a short completion summary.

### `build_index(...)`

This is the orchestrator. It owns the complete build sequence:

1. Validates `partition_count`.
2. Imports DuckDB and fails clearly if DuckDB is unavailable.
3. Resolves paths.
4. Optionally clears old index artifacts when `force=True`.
5. Creates the output directory structure.
6. Discovers raw posting chunks under each `<subcorpus>/sentence_postings`.
7. Opens the DuckDB catalog.
8. Applies optional DuckDB thread and memory settings.
9. Ingests each raw posting chunk into partitioned intermediate files.
10. Finalizes each partition into compact postings and per-term stats.
11. Writes collection-level artifacts.
12. Creates DuckDB views over the final artifacts.
13. Writes `manifest.json` and `manifests/build.json`.

The function returns the manifest dictionary, which is useful for tests and
future orchestration code.

### `configure_duckdb(con, threads, memory_limit)`

Applies optional DuckDB runtime settings:

- `PRAGMA threads=<threads>`
- `PRAGMA memory_limit='<memory_limit>'`

This matters on HPC because the same script may run with different Slurm CPU and
memory allocations.

### `discover_parquet_files(directory)`

Returns sorted `*.parquet` files directly inside a directory. It is used for raw
posting chunks and for subcorpus sentence/document files.

### `source_signature(path, root)`

Builds a small signature for an input raw posting file:

- path relative to the subcorpus root
- file size
- modification time in nanoseconds

The raw posting ingestion checkpoint also adds `partition_count` to this
signature. That means changing `--partitions` invalidates old raw ingestion
markers, which prevents mixing incompatible partition layouts.

### `stable_key(value)`

Returns a short SHA-1 key for an input path. Raw posting checkpoints and partial
output directories use this key so file names stay compact while remaining
deterministic.

### `read_json(path)`

Reads a JSON file if it exists. Returns `None` when the path is absent.

### `marker_matches(marker, expected)`

Checks whether a checkpoint marker exists, has `"status": "complete"`, and has
the expected signature. This is the core restart check.

### `atomic_write_json(path, payload)`

Writes JSON through a temporary file and then renames it into place. This avoids
leaving a half-written completion marker if a job is interrupted.

### `clean_for_rebuild(output_dir, duckdb_path)`

Deletes index artifacts owned by this script when `--force` is used. It clears
partial postings, final postings, term stats, checkpoints, manifests, old
single-file legacy artifacts, and the DuckDB catalog.

This function is intentionally only called from `build_index()` when the user
explicitly passes `--force`.

### `prepare_output_dirs(output_dir)`

Creates the directory skeleton used by the build:

- `partial_postings`
- `postings`
- `partition_term_stats`
- `checkpoints/raw_postings`
- `checkpoints/final_partitions`
- `manifests`

### `ingest_raw_posting_chunk(...)`

Processes one raw posting Parquet file from the subcorpus stage.

For each row, the raw input has:

```text
term, sentence_id, doc_id, tf
```

The function computes:

```text
partition_id = hash(term) % partition_count
```

Then it groups by:

```text
partition_id, term, sentence_id, doc_id
```

and sums `tf`. This compacts duplicates within that raw chunk. It writes the
result to:

```text
partial_postings/<raw-chunk-key>/partition_id=*/...
```

The function is restart-safe:

1. It builds a signature from the raw file and partition count.
2. If the matching checkpoint exists, it skips the chunk.
3. Otherwise it removes any stale partial directory for that chunk.
4. It writes fresh partial Parquet files.
5. It writes a completion marker.

This function is called by `build_index()` once for each raw posting file.

### `partial_partition_paths(output_dir, partition_id)`

Finds all intermediate partial files for one partition across all raw chunks:

```text
partial_postings/*/partition_id=<partition_id>/*.parquet
```

This is used when finalizing a partition.

### `final_partition_signature(paths, partition_id, partition_count)`

Builds the checkpoint signature for a final partition. It records:

- partition id
- total partition count
- each input partial file path
- each input partial file size
- each input partial file modification time

If any partial input changes, the final partition checkpoint no longer matches.

### `finalize_posting_partition(...)`

Compacts one final posting partition.

It reads every partial file for one `partition_id`, groups again by:

```text
term, sentence_id, doc_id
```

and sums `tf`. This second compaction is needed because the same term and
sentence can appear in multiple raw chunks only in unusual or future layouts,
and because the final index should have one posting per `(term, sentence_id,
doc_id)`.

It writes:

```text
postings/partition_id=<id>/postings.parquet
```

with:

```text
term, sentence_id, doc_id, tf
```

It also writes:

```text
partition_term_stats/partition_id=<id>.parquet
```

with:

```text
term, collection_frequency, sentence_frequency, document_frequency, partition_id
```

Definitions:

- `collection_frequency`: total occurrences of a term across indexed sentences.
- `sentence_frequency`: number of sentence postings for a term.
- `document_frequency`: number of distinct documents containing the term.

If a partition has no input files, the function writes only a completion marker.
That can happen for small wiki smoke tests with more partitions than occupied
term hashes.

This function is called by `build_index()` once for every partition id from
`0` to `partition_count - 1`.

### `parquet_row_count(con, paths)`

Counts rows across a list of Parquet files with DuckDB. It returns `0` if the
list is empty. The collection artifact writer uses it for sentence and document
counts.

### `write_final_artifacts(...)`

Computes index-wide artifacts after all final posting partitions exist. Each
substep has its own marker under `checkpoints/final_artifacts`, so a rerun skips
finished work when the relevant input signatures and output files still match.

It writes `sentence_stats.parquet`:

```text
sentence_id, doc_id, token_count, unique_terms
```

It optionally writes `document_stats.parquet`:

```text
doc_id, token_count, indexed_sentence_count, posting_rows
```

It writes `lexicon.parquet`:

```text
term,
collection_frequency,
sentence_frequency,
document_frequency,
bm25_idf,
partition_id
```

It also writes `lexicon.parquet`, `term_kgrams.parquet`, and
`collection_stats.json`, including:

- total sentence rows in the subcorpus
- total document rows in the subcorpus
- indexed sentence count
- indexed document count
- posting row count
- total term frequency
- vocabulary size
- average indexed sentence length
- BM25 default parameters

This function does not rank any queries. It prepares the statistics needed for
later query-time ranking.

### `write_lexicon_jsonl(con, lexicon_path, output_path)`

Exports `lexicon.parquet` to a line-delimited JSON file. This is primarily for
inspection and debugging. The Parquet file is the efficient machine-readable
version. The CLI can skip this export with `--skip-lexicon-jsonl`.

### `create_duckdb_catalog(...)`

Creates the DuckDB catalog and views. Important views/tables include:

- `collection_stats`: table loaded from `collection_stats.json`.
- `lexicon`: view over `lexicon.parquet`.
- `postings`: view over all final posting partitions.
- `sentence_stats`: view over `sentence_stats.parquet`.
- `document_stats`: view over `document_stats.parquet` when that optional artifact is written.
- `sentences`: view over subcorpus sentence Parquet files, when present.
- `documents`: view over subcorpus document Parquet files, when present.
- `document_provenance`: stable compatibility view for source subset, shard,
  source document id, row index, retention path, match terms, and metadata.
- `index_metadata`: table with index version, output directory, subcorpus
  directory, DuckDB path, and creation time.

The DuckDB file is a catalog over Parquet artifacts, not the sole storage layer.
That matters for full-corpus scale: postings remain chunked files on disk.

### `duckdb_string(value)` and `duckdb_string_list(values)`

Small SQL literal helpers for file paths and lists of file paths in generated
DuckDB SQL strings.

## What Is an Inverted Index Here?

An inverted index maps terms to the places where those terms occur. In this
project, the retrieval unit is currently a sentence. A posting is:

```text
term -> sentence_id, doc_id, tf
```

For example, if sentence `s1` contains `babylon` twice, the index has a row like:

```text
babylon, s1, d1, 2
```

This makes lexical retrieval cheap: instead of scanning all sentences for
`babylon`, query code can jump to the postings for `babylon` and then score only
those candidate sentences.

## What Is BM25?

BM25 is a classic lexical ranking function. It scores a document or sentence
according to query-term matches while correcting two common problems:

1. Very common words are not very informative.
2. Raw term counts should saturate; seeing a term 20 times is not usually 20
   times better than seeing it once.

For a query `q` and a retrieval unit `d`, a common BM25 formula is:

```text
score(q, d) = sum over query terms t:
    idf(t) * ((tf(t, d) * (k1 + 1))
              / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len)))
```

Where:

- `tf(t, d)` is the number of times term `t` occurs in retrieval unit `d`.
- `len(d)` is the token length of `d`.
- `avg_len` is average retrieval-unit length in the indexed collection.
- `k1` controls term-frequency saturation. The stored default is `1.2`.
- `b` controls length normalization. The stored default is `0.75`.
- `idf(t)` downweights common terms and upweights rarer terms.

The script stores this BM25 idf variant:

```text
idf(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
```

Where:

- `N` is `indexed_sentence_count`.
- `df(t)` is `sentence_frequency`, meaning the number of indexed sentences that
  contain term `t`.

Because retrieval units are sentences, sentence frequency is the right
document-frequency analogue for sentence-level BM25.

## Are We Using TF-IDF?

Not as a full ranking algorithm in `build_index.py`.

The current script stores ingredients that can be used for tf-idf-like or
BM25-like scoring:

- `tf` in the postings.
- `collection_frequency`, `sentence_frequency`, and `document_frequency` in the
  lexicon.
- `bm25_idf` in the lexicon.
- sentence lengths in `sentence_stats.parquet`.

The build script itself does not execute queries. Stage 05 uses these stored
ingredients to produce transparent BM25-ranked sentence candidate lists for
entity, sentence, tuple-derived, or mixed lexical query text.

It is fair to say that `bm25_idf` is an IDF statistic, and IDF is also part of
tf-idf. But BM25 is not plain tf-idf:

- Plain tf-idf often uses raw or log-scaled term frequency multiplied by inverse
  document frequency.
- BM25 uses a saturated term-frequency component, so repeated terms have
  diminishing returns.
- BM25 normalizes by retrieval-unit length, so long documents or sentences do
  not win merely because they contain more words.

For this project, pure tf-idf would probably be an acceptable debugging
baseline, but not the best default retrieval score. The reasons:

- Generated facts and evidence sentences are short, so exact term overlap is
  useful but brittle.
- Frequent corpus terms should be downweighted, but raw tf can overreward long
  or repetitive text.
- BM25 is still transparent and cheap, while usually behaving better than
  unsmoothed tf-idf for lexical retrieval.

That said, BM25 is also not enough by itself for the final scientific goal. It
will miss paraphrases, aliases, and facts expressed with different predicates.
The right role for BM25 here is high-recall lexical candidate generation over
the reduced subcorpus, followed by tuple-aware, entity-aware, phrase-aware, or
semantic reranking in later stages.

## Why Store BM25 Statistics During Index Building?

The expensive part is reading and compacting all postings. While doing that, it
is cheap to compute the global counts needed for lexical ranking. Storing these
statistics makes later tracing experiments reproducible:

- Different tracing runs can use the same static index.
- Candidate-ranking formulas can change without rebuilding postings.
- The lexicon is inspectable, so unexpectedly broad terms can be diagnosed.
- BM25 can be compared against simpler baselines later.

The current index therefore stores BM25-ready statistics without committing the
whole project to BM25 as the final or only scoring method.

## Current Limitations

- The index is unigram-only. It does not yet store phrase postings or positional
  information.
- Direct query execution is lexical BM25 over unigrams. Query tokens can first
  be resolved against lexicon terms via character k-grams, then scored by the
  same BM25 path.
- Term partitioning uses DuckDB's `hash(term)`. The same DuckDB version should
  be used for building and querying an index if code later relies on direct
  partition routing by hash.
- The current retrieval unit is a sentence. Window-level retrieval can be added
  later by emitting or deriving window postings.
- `build_semantic_index.py` adds a separate exact cosine sentence-vector index
  using the semantic-rescue embedding model. It is not merged into BM25 scoring
  yet.
- Alias expansion and tuple-aware scoring belong to later stages.

## Practical Interpretation

For the wiki pilot, this index answers:

> Can we compact the retained wiki sentence postings into a reusable lexical
> retrieval structure, and how large/slow is that artifact?

For the full pretraining-data workflow, the same code answers:

> Can we reuse the expensive staged subcorpus scan and build a
> restart-safe, inspectable lexical candidate-generation index over it?

The index should be treated as the first retrieval surface, not the final
coverage decision mechanism.
