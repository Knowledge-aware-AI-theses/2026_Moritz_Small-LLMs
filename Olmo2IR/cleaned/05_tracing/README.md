# 05 Tracing

This subproject runs fact tracing experiments against built indexes.

Inputs:

- Raw sentence JSONL files from `02_vocabulary/topicClassificationInputData`
  for representation precomputation.
- Static index from `04_index`.
- Optional semantic sentence index from `04_index/build_semantic_index.py`.
- Precomputed query representations for the trace scripts.

Entry points:

- `precompute_tfidf_representations.py`: optional CPU precompute for exact-only
  lexical query terms/counts. It drops spaCy English stopwords before writing
  `term_counts`.
- `precompute_kgram_representations.py`: CPU precompute for query-token
  k-grams. It drops spaCy English stopword tokens before generating term
  k-grams.
- `precompute_semantic_representations.py`: GPU-schedulable precompute for
  query sentence vectors.
- `trace_direct.py`: BM25 top-k tracing from precomputed query k-gram rows.
  By default it resolves each query token to its best matching indexed k-gram
  term, then scores those selected terms with ordinary BM25 query frequencies.
  Corpus IDF/BM25 statistics are read from the index here, not during
  precompute. Use `--term-resolver exact` for an exact-only baseline.
- `trace_fuzzy.py`: fuzzy k-gram top-k tracing from precomputed query k-gram
  rows. It first expands query tokens to similar indexed terms, then ranks
  sentence candidates with a soft Jaccard score over the query-token set and
  each candidate sentence's unique indexed terms, not by BM25.
- `trace_semantic.py`: vector top-k tracing from precomputed query vectors.
- `create_evaluation_jsonl.py`: combines one or more method-specific trace
  files with the original fact JSONL and writes one fact-shaped JSONL row per
  source sentence, with top sentence matches grouped by method.

Slurm entry points:

- Romeo CPU: `slurm/05_precompute_tfidf_representations.sh` for optional
  exact-only baselines.
- Romeo CPU: `slurm/05_precompute_kgram_representations.sh`
- Romeo CPU: `slurm/05_trace_direct.sh`
- Romeo CPU: `slurm/05_trace_fuzzy.sh`
- Alpha semantic/GPU: `slurm/05_precompute_semantic_representations.sh`
- Alpha semantic/GPU: `slurm/05_trace_semantic.sh`
- Romeo CPU: `slurm/05_create_evaluation_jsonl.sh`

Outputs:

- Representation scripts write `query_sentences.jsonl` plus method-specific
  representation artifacts.
- Trace scripts write one method-specific `*_sentence_traces.jsonl` file and
  one flat `*_candidate_hits.jsonl` file for DuckDB/Pandas evaluation.
- `create_evaluation_jsonl.py` writes
  `05_tracing/outputs/evaluation/top3_sentence_matches.jsonl` by default. Each
  row keeps the original fact fields, adds the per-sentence tracing provenance,
  and stores `top_matches_by_method`, keyed by method name from the trace file.
- Scores and component scores.
- Provenance for each retrieved candidate.
- The subcorpus-retention path for each candidate when available, such as
  topic-filtered lexical match or semantic rescue.

This stage should support changing thresholds after retrieval without rebuilding
the index. It should also make it possible to analyze whether candidates came
from the exact lexical backbone or from later recall-rescue passes.

K-gram term selection:

```text
candidate_selection_mode = best keeps only the top k-gram match per query token
candidate_selection_mode = fraction uses candidate_selection_cutoff
candidate_selection_cutoff = 1.0 keeps every lexicon term with non-empty k-gram overlap in fraction mode
candidate_selection_cutoff = 0.1 keeps the top 10% by candidate_score in fraction mode
candidate_selection_cutoff = 0.0 keeps none in fraction mode

candidate_score(q, t) = kgram_jaccard(q, t) by default
direct_trace_score = BM25 over the selected indexed terms, using query_tf only
term_sim(q, t) = kgram_jaccard(q, t) by default
soft_intersection(Q, S) = sum over q in unique(Q) of max term_sim(q, t) for t in unique(S)
fuzzy_trace_score(Q, S) = soft_intersection(Q, S) / (|unique(Q)| + |unique(S)| - soft_intersection(Q, S))
```

Example:

```bash
python 05_tracing/precompute_tfidf_representations.py \
  --input-dir 02_vocabulary/topicClassificationInputData \
  --output-dir 05_tracing/outputs/tfidf_representations

python 05_tracing/precompute_kgram_representations.py \
  --input-dir 02_vocabulary/topicClassificationInputData \
  --output-dir 05_tracing/outputs/kgram_representations

python 05_tracing/precompute_semantic_representations.py \
  --input-dir 02_vocabulary/topicClassificationInputData \
  --embedding-model BAAI/bge-small-en-v1.5 \
  --output-dir 05_tracing/outputs/semantic_representations

python 05_tracing/trace_direct.py \
  --index 04_index/outputs \
  --representations-dir 05_tracing/outputs/kgram_representations \
  --output-dir 05_tracing/outputs/direct_traces \
  --top-k 100

python 05_tracing/trace_fuzzy.py \
  --index 04_index/outputs \
  --representations-dir 05_tracing/outputs/kgram_representations \
  --output-dir 05_tracing/outputs/fuzzy_traces \
  --top-k 100

python 05_tracing/trace_semantic.py \
  --semantic-index 04_index/outputs/semantic_sentence_index \
  --index 04_index/outputs \
  --representations-dir 05_tracing/outputs/semantic_representations \
  --output-dir 05_tracing/outputs/semantic_traces \
  --top-k 100

python 05_tracing/create_evaluation_jsonl.py \
  --input-dir 02_vocabulary/topicClassificationInputData \
  --trace 05_tracing/outputs/direct_traces/direct_sentence_traces.jsonl \
  --trace 05_tracing/outputs/fuzzy_traces/fuzzy_sentence_traces.jsonl \
  --trace 05_tracing/outputs/semantic_traces/semantic_sentence_traces.jsonl \
  --output-file 05_tracing/outputs/evaluation/top3_sentence_matches.jsonl \
  --top-k 3
```

For sparse traces, pass the sparse sentence-trace files in the same way. If a
trace does not contain candidate sentence text, add `--index 04_index/outputs`
or the stopword-filtered DuckDB path so the exporter can hydrate text from the
index `sentences` view.

Slurm wrapper:

```bash
sbatch slurm/05_create_evaluation_jsonl.sh
```

By default this reads fact rows from
`02_vocabulary/topicClassificationInputData`, recursively discovers
`*_sentence_traces.jsonl` under `05_tracing/outputs`, hydrates missing sparse
candidate sentence text from `04_index/outputs/index_stopword_filtered.duckdb`,
and writes `05_tracing/outputs/evaluation/top3_sentence_matches.jsonl`.
Override `OLMO2IR_EVALUATION_TRACE_DIR`,
`OLMO2IR_EVALUATION_OUTPUT_FILE`, or `OLMO2IR_EVALUATION_TOP_K` as needed.

The trace scripts accept `--memory-limit` to cap DuckDB below the Slurm job
allocation. The Slurm wrappers set method-specific defaults through
`OLMO2IR_TRACE_DUCKDB_MEMORY_LIMIT` and
`OLMO2IR_SEMANTIC_TRACE_DUCKDB_MEMORY_LIMIT`; override those when needed.

Stopword and overly generic term handling happens before tracing, not as hidden
trace-time candidate caps. The direct/k-gram query representation scripts write
stopword-free query terms, while the semantic representation script leaves raw
sentence text untouched. For index-side filtering without rewriting the
finalized posting Parquet, use `04_index/create_stopword_filtered_catalog.py`
and pass the produced DuckDB file to tracing with `--index`.

Direct tracing logs per-query timing by default in the Slurm wrapper.
`resolved_partitions` shows how many posting partition files the query touches,
and `resolved_sentence_frequency` shows the summed sentence frequency for the
selected indexed terms. The default Jaccard k-gram resolver batches all query
tokens into one DuckDB query per sentence so it does not rescan `term_kgrams`
once per token. Lowering `--top-k` reduces only the final returned candidate
count; DuckDB still has to score the candidate sentence set for the resolved
terms. Use `OLMO2IR_TRACE_RESUME=1` to append to existing direct-trace outputs
and skip query ids already present in `direct_sentence_traces.jsonl`.
Direct BM25 tracing can resolve and score several query sentences in one batch
with `--query-batch-size`, but the Romeo wrapper defaults to
`OLMO2IR_DIRECT_QUERY_BATCH_SIZE=1`. In the default Jaccard k-gram resolver,
that batches the `term_kgrams` lookup across query sentences before running the
batched BM25 SQL plan. Larger batches are experimental: they can increase the
size of both the k-gram overlap table and the `(query_id, sentence_id)` score
table, so compare `resolve_batch_seconds` and `bm25_batch_seconds` in the logs.

The Romeo direct and fuzzy trace wrappers default to `OLMO2IR_TRACE_CACHE_INDEX=all`,
which materializes query-time lookup tables, partitioned raw postings, and
sentence/provenance metadata into a node-local DuckDB cache before processing
queries. The posting cache is built one posting partition at a time to avoid one
large global sort/join during startup. Direct BM25 tracing remains exact: IDF and
sentence-length normalization are applied from the cached `lexicon` and
`sentence_stats` tables at query time.

Set `OLMO2IR_TRACE_CACHE_BM25_POSTINGS=1` for direct tracing to precompute a
`bm25_postings` table with the per-run `k1`/`b`, IDF, and sentence-length
normalization already applied. That can reduce per-query scoring work, but it is
more memory-heavy during cache construction and is therefore not the production
default. Set `OLMO2IR_TRACE_CACHE_INDEX=lookup` to leave sentence/provenance
metadata as attached catalog views, or `none` to use the source catalog directly.
`OLMO2IR_TRACE_CACHE_DIR` can override the cache location; otherwise the script
uses `SLURM_TMPDIR`, `TMPDIR`, or the system temp dir.
Longer-term direct-trace scaling ideas are collected in
`DIRECT_TRACE_SCALING_NOTES.md`.

Sparse lexical tracing bypasses DuckDB for scoring. The Romeo CPU wrappers
`slurm/05_trace_sparse_tfidf.sh` and `slurm/05_trace_sparse_kgram.sh` build or
reuse a shared sparse cache under `05_tracing/outputs/sparse_retrieval_cache`.
That cache is created directly from the stage-04 Parquet postings and stores a
CSR-like TF-IDF matrix as NumPy arrays. `indices` and `data_tfidf` are sorted
by descending per-term impact for NRA-style bounded traversal; the companion
`indices_by_sentence` and `data_tfidf_by_sentence` arrays are sorted by
sentence id for exact final score and matched-term lookup.
`trace_sparse_tfidf.py` uses exact query terms from `tfidf_representations.jsonl`;
`trace_sparse_kgram.py` first resolves query tokens through
`term_kgrams.parquet`, then scores the same sparse TF-IDF cache. Sparse k-gram
resolution runs inside the per-query score workers, so the parent process does
not serially resolve a full batch before scoring starts. The default
`impact` scorer runs independent queries across CPU workers with
`--score-workers` or `OLMO2IR_SPARSE_SCORE_WORKERS`. Within each query it
advances impact-sorted posting lists in NumPy chunks; `--impact-check-every`
or `OLMO2IR_SPARSE_IMPACT_CHECK_EVERY` controls the per-term chunk size between
NRA bound checks. Cache construction can
fill posting partitions in parallel with `--sparse-cache-workers` or
`OLMO2IR_SPARSE_CACHE_WORKERS`. The sparse path keeps candidate sentence ids,
doc ids, matched terms, and document provenance when a document lookup can be
built from the subcorpus manifests. It does not currently hydrate full candidate
sentence text, so `candidate_sentence_text` is written as null.

Semantic tracing can score with NumPy or Torch. The Alpha wrapper defaults to
`OLMO2IR_SEMANTIC_SCORE_BACKEND=torch`, `OLMO2IR_SEMANTIC_SCORE_DEVICE=cuda`,
and `OLMO2IR_SEMANTIC_QUERY_BATCH_SIZE=64`, so each semantic vector chunk is
copied to the GPU once and scored against query-vector batches with matrix-matrix
multiplication. `OLMO2IR_SEMANTIC_SCORE_CHUNK_SIZE` and
`OLMO2IR_SEMANTIC_QUERY_BATCH_SIZE` control the temporary score matrix size.
For example, `250000 x 64` float32 scores use about 64 MB, plus the semantic
chunk tensor. `--vector-load-mode preload` reads the semantic and query vector
arrays into CPU memory at startup, while `mmap` keeps lazy CPU-side loading; the
Alpha wrapper defaults to `OLMO2IR_SEMANTIC_VECTOR_LOAD_MODE=mmap` to avoid
Slurm RAM OOMs on large semantic indexes. Semantic metadata is also streamed
after scoring so only final top-k candidate rows are held as Python objects.
