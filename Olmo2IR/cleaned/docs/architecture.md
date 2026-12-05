# Architecture

## Goal

Build a reusable, high-recall retrieval pipeline for tracing generated facts back to potential evidence in the `allenai/olmo-mix-1124` pretraining corpus.

The system is split into independent subprojects. Each subproject owns one stage of the pipeline and has its own Slurm entry point.

## Pipeline

```text
fact JSONL files
    -> query artifact building and inspection
       - query-entity JSONL vocabulary
       - produced-sentence topic label collection via create_topic_collection.py
       - reusable produced-sentence embeddings via create_sentence_embeddings.py
       - codebook vectors via create_codebook_vectors.py
    -> wiki-only pilot mirror on quokka via CPU-cluster Hugging Face CLI Slurm job
    -> topic_syntactic_filter.py on Romeo
       (fastText topic prefiltering, then query-entity matching per shard worker)
    -> lexical-only timed wiki inverted index
    -> semantic_rescue.py on Alpha for documents not already matched lexically
    -> integrated timed wiki inverted index over lexical plus rescue outputs
    -> selected-policy Hugging Face mirror, subcorpus, and index after pilot review
    -> fact tracing queries
    -> coverage analysis
```

The wiki pilot is a measurement gate, not a change in the retrieval objective.
It should use the same topic classifier, query-entity vocabulary, matching
logic, source mapping, subcorpus schema, embedding-rescue assumptions, and index
builder intended for larger OLMo-mix subsets.

## Subprojects

### 00_environment

Owns Python environment setup, dependency pins, and reproducibility notes.

### 01_dataset

Owns downloading or materializing `allenai/olmo-mix-1124` into an HPC workspace, plus source-column mappings.

The current first execution target is the `wiki` subset only. The timed wiki
download gives a concrete baseline for bandwidth, local storage, shard count,
and resumability before a full-repository download.

Large external dataset mirrors should use the Hugging Face CLI with explicit
`data/<subset>/**` include patterns from CPU-cluster Slurm jobs. Downloads
must not run on login nodes or GPU partitions. The Slurm jobs source
`slurm/hf_cache_env.sh`, which sets `HF_HOME`, `HF_HUB_CACHE`, and
`HF_XET_CACHE` under the workspace parent of the `Olmo2IR` checkout so Hugging
Face state does not fill `/home`. Active OLMo2IR artifacts should live on
`quokka`, because the workflow needs Romeo for CPU-only stages and Alpha for
GPU-only embedding stages.

The canonical corpus text field is the dataset `text` column across the validated OLMo-mix configs. The `doc`, `id`, and `metadata` columns exist in the schema but are inconsistently populated or source-specific, so this stage must create a mapping for each subset that records the text column, original document id column if available, fallback internal document id strategy, and metadata columns to preserve.

Because the dataset subsets are not fully normalized, downstream code should preserve subset and shard provenance.

### 02_vocabulary

Owns parsing generated fact JSONL files and creating inspectable query
artifacts.

The current implementation is intentionally narrow:

- It reads only `query_entity`.
- It writes one JSONL file: `02_vocabulary/outputs/query_entities.jsonl`.
- A lightweight local post-filter can turn the inspected spaCy-filtered
  vocabulary into `02_vocabulary/outputs/query_entities_frequency_filtered.jsonl`,
  which is the default vocabulary input for subcorpus scans.
- It does not process `sentence`, `nes`, `triples`, `quadruples`, predicates, objects, or contexts.
- It filters stopword-only and generic-only search terms after normalization and suffix handling, because terms such as `the` or `book` would make the reduced subcorpus too large.

Query-entity normalization should make overlap visible before large corpus scans.
For example, if observed query entities include `The Hanging Gardens of Babylon`
and `Babylon`, the output should search for `the hanging gardens` and `babylon`
while preserving the source query entities that caused that decision.

Additional scripts should read the same `02_vocabulary/inputData` fact files to
produce separate artifacts:

- A topic-label collection from produced sentences, using the Ai2 fastText
  WebOrganizer classifier.
- Codebook centroids from produced sentences and optionally normalized
  triples/tuples.

Do not mix these artifacts into `query_entities.jsonl`.

### 03_subcorpus

Owns scanning corpus shards and writing a high-recall reduced corpus.

For the pilot, this stage scans only the downloaded `data/wiki` shards and
records elapsed time and output sizes. The full-corpus scan should wait until
the pilot result has been inspected and the expected full runtime/storage is
acceptable.

The current retention order is:

- Use the fact-derived topic set to prefilter corpus documents with the fastText
  WebOrganizer classifier on Romeo. The classifier runs over text rather than
  URLs. Persisting topic labels/clusters is optional but useful for audit.
- Run boundary-aware Aho-Corasick query-entity matching over the topic-filtered
  subcorpus on Romeo.
- Store lexically matched documents and skip them in semantic rescue.
- For unmatched documents, use Alpha to embed the first sentence of each
  document and compare it against precomputed codebook vectors. Add documents
  above the configured similarity threshold and discard the rest.

This stage should normalize heterogeneous OLMo-mix sources into a unified DuckDB database with stable internal `doc_id`, document `text`, sentence rows, and `metadata` fields, plus source subset and shard provenance. Normalization should cover text-column selection, fallback document ids, metadata preservation, and subset-specific source mappings.

The working assumption is that topic filtering gives a broad first reduction,
lexical query-entity matching gives an inspectable high-precision/high-recall
core, and embedding rescue recovers documents that discuss the generated fact
without mentioning the query entity directly.

Sentence-level storage is a first-class retrieval surface. Each sentence row should preserve its parent `doc_id`, a deterministic `sentence_id`, `sentence_index`, sentence text, and character offsets when available. Retrieval can return sentence evidence for per-sentence scores, while document scores can be derived by aggregating sentence or window scores.

This stage should be resumable at shard level and should write completion markers.

### 04_index

Owns building a static index over the reduced corpus.

The first index run should be the wiki pilot index, timed immediately after the
wiki subcorpus is built. This estimates the cost of compacting raw sentence
postings before the full OLMo-mix index build.

The index should support top-k ranked retrieval for sentence queries, entity queries, tuple queries, and mixed queries.

It is acceptable to emit raw postings or term-hit chunks while scanning the corpus in `03_subcorpus`, because that scan already observes vocabulary hits. However, `04_index` should remain a separate logical stage that finalizes, compacts, validates, and serves the index. This keeps the normalized subcorpus usable even if the index design changes.

### 05_tracing

Owns querying the index with facts and tuples, producing ranked evidence candidates for each input fact.

This stage should not mutate the index. It should write experiment-specific outputs.

### 06_analysis

Owns notebooks and scripts for inspecting vocabulary, retrieval results, coverage metrics, and error cases.

## Retrieval Design

Use a staged high-recall strategy:

- Topic prefiltering with Ai2's fastText WebOrganizer classifier.
- Query-entity lexical filtering over the topic-filtered subcorpus.
- Embedding rescue for documents not already matched lexically.
- A static retrieval index over that reduced corpus, using richer fact terms where helpful later.
- Optional syntactic features from spaCy for noun chunks, named entities, lemmas, and dependency-aware terms.
- Optional semantic search or reranking for tuple predicates and paraphrastic matches.

For the first working version, prioritize lexical recall and transparent provenance over sophisticated ranking.

## Resumability

Every large stage should have:

- Per-shard or per-part completion markers.
- Failure logs.
- Idempotent restart behavior.

## Storage

DuckDB is suitable for:

- Vocabulary tables.
- Document, sentence, and window metadata.
- Experiment outputs.
- Retrieval result tables.

Very large postings may need chunked Parquet or another append-friendly format rather than one monolithic DuckDB table.

The normalized subcorpus should be a unified DuckDB database. The retrieval index may be DuckDB-backed or may use chunked sidecar files for large postings, with DuckDB holding metadata.
