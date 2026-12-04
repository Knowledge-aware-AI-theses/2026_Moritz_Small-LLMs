# 04 Index

This subproject builds or finalizes a static retrieval index over the reduced, normalized subcorpus.

Subcorpus creation and index construction are intentionally separate. The
subcorpus stage uses fact-derived topic labels, the normalized query-entity
JSONL from `02_vocabulary/outputs/query_entities_frequency_filtered.jsonl`, and semantic rescue
for documents not already matched lexically. This stage can then build richer
retrieval structures over that smaller corpus using
sentence text, named entities, tuple subjects, tuple predicates, tuple objects,
and optional context fields.

The first version should support:

- Entity queries.
- Sentence queries.
- Tuple/n-tuple queries.
- Mixed lexical query plans.
- Top-k ranked candidate output.

Possible ranking signals:

- BM25-like term scoring.
- Named entity overlap.
- Subject/object co-occurrence.
- Phrase or near-phrase matches.
- Predicate-derived lexical hints.
- Optional semantic reranking in a later phase.

The index should preserve which subcorpus-retention path admitted each
document, such as topic-filtered lexical match or semantic rescue. This makes downstream recall analysis possible without
rebuilding the subcorpus.

The index must preserve provenance back to the original corpus subset, shard, and document/window id.

## Relationship to Subcorpus Building

The subcorpus stage may emit raw sentence postings while it scans documents. This stage should still own:

- Final postings compaction.
- Ranking-statistics computation.
- Index validation.
- Query-time access layout.
- Versioned index manifests.

This keeps the expensive scan reusable and keeps index experiments isolated.

## Current Inverted Index

`build_index.py` builds a static sentence-level unigram inverted index from raw
sentence postings emitted by `03_subcorpus/topic_syntactic_filter.py` and,
after Alpha semantic rescue, `03_subcorpus/semantic_rescue.py`. It does not
rescan OLMo-mix. The first practical target is the `wiki` subset, but the output
layout is partitioned and checkpointed so the same code path can be used for
the full pretraining-data subcorpus after the wiki topic-first pilot review.

For a detailed walkthrough of the script, function call graph, output artifacts,
and BM25/tf-idf design notes, see
[`INDEX_BUILDING_DETAILS.md`](INDEX_BUILDING_DETAILS.md).

Example:

```bash
python 04_index/build_index.py \
  --subcorpus "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --subcorpus "$OLMO2IR_SEMANTIC_RESCUE_DIR" \
  --output-dir "$OLMO2IR_INDEX_DIR" \
  --partitions 64
```

Outputs:

| path | contents |
| --- | --- |
| `index.duckdb` | DuckDB catalog with views over postings, lexicon, stats, documents, and sentences |
| `postings/partition_id=*/postings.parquet` | compact inverted-list partitions: `term`, `sentence_id`, `doc_id`, `tf` |
| `lexicon.parquet` | one row per term with collection frequency, sentence/document frequency, BM25 idf, and posting partition |
| `lexicon.jsonl` | human-inspectable lexicon export |
| `term_kgrams.parquet` | character k-grams over lexicon terms for fuzzy query-to-vocabulary matching |
| `sentence_stats.parquet` | per-sentence token counts and unique-term counts for BM25-style scoring |
| `document_stats.parquet` | per-document indexed token and sentence counts |
| `collection_stats.json` | collection totals, vocabulary size, average sentence length, and BM25 defaults |
| `checkpoints/` | raw chunk, final partition, and final artifact completion markers for restart-safe builds |
| `manifest.json` | paths, counts, timing, and build metadata |

Finalization after the partition loop is also checkpointed. A rerun skips
completed artifact steps such as `sentence_stats`, `lexicon`, `term_kgrams`,
and the DuckDB catalog when their input signatures still match. To resume only
that phase after a timeout:

```bash
python -u 04_index/build_index.py \
  --subcorpus "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --subcorpus "$OLMO2IR_SEMANTIC_RESCUE_DIR" \
  --output-dir "$OLMO2IR_INDEX_DIR" \
  --partitions 64 \
  --finalize-only
```

Optional final artifacts can be skipped when they are not needed for tracing:

```bash
python -u 04_index/build_index.py \
  --subcorpus "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --output-dir "$OLMO2IR_INDEX_DIR" \
  --partitions 64 \
  --finalize-only \
  --skip-lexicon-jsonl \
  --skip-document-stats
```

The Romeo Slurm entry point runs Python unbuffered and reports each finalization
step in the job `.out` file. For large jobs it skips `lexicon.jsonl` and
`document_stats.parquet` by default; set `OLMO2IR_SKIP_INDEX_LEXICON_JSONL=0`
or `OLMO2IR_SKIP_INDEX_DOCUMENT_STATS=0` to write them anyway. Set
`OLMO2IR_INDEX_FINALIZE_ONLY=1` to submit a finalization-only resume.

## Stopword-Filtered Catalog

`create_stopword_filtered_catalog.py` creates a sibling DuckDB catalog over the
existing Parquet index artifacts, without rescanning the corpus and without
rewriting the finalized posting partitions:

```bash
python 04_index/create_stopword_filtered_catalog.py \
  --index "$OLMO2IR_INDEX_DIR" \
  --output-duckdb "$OLMO2IR_INDEX_DIR/index_stopword_filtered.duckdb" \
  --duckdb-threads 16 \
  --memory-limit 200GB
```

On Romeo, use `slurm/04_stopword_filtered_catalog.sh` for the real index
because it scans all finalized posting partitions once to build filtered
sentence/document stats.

This is not a bit mask stored inside Parquet. The new catalog stores the spaCy
English stopword list in a `stopwords` table, exposes filtered `lexicon`,
`term_kgrams`, and `postings` views over the original Parquet files, and
materializes filtered `sentence_stats` and `collection_stats` inside the new
DuckDB file so BM25 sentence lengths and average length match the filtered
vocabulary. `document_stats` is skipped by default because current tracing does
not need it; pass `--write-document-stats` only when that aggregate is useful.
The original `index.duckdb` and Parquet files remain unchanged. To use it, pass
the filtered `.duckdb` path to a trace command as `--index`.

The main index is intentionally lexical and inspectable. It now has two lexical
surfaces: exact unigram BM25 and optional fuzzy query-term resolution through
the static k-gram lexicon index. Later versions can add phrase postings, richer
query plans from fact tuples, semantic reranking, and validation tooling while
reusing the same subcorpus artifacts.

An optional exact-match index over the reduced subcorpus is recorded as a later
idea in [`EXACT_MATCH_INFINI_GRAM_IDEA.md`](EXACT_MATCH_INFINI_GRAM_IDEA.md).
It is intended for exact phrase/span evidence checks, not for full-corpus
subcorpus creation.

If semantic reranking or dense retrieval is added to the index, keep it
separate from the semantic-rescue admission pass. The rescue pass uses Alpha to
compare first-sentence document embeddings against codebook vectors built from
produced sentences and optional triples/tuples.

Useful catalog inspection queries:

```sql
SELECT * FROM lexicon WHERE term = 'babylon';

SELECT p.sentence_id, p.doc_id, p.tf, l.bm25_idf
FROM postings p
JOIN lexicon l USING (term)
WHERE p.term = 'babylon'
ORDER BY p.tf DESC
LIMIT 20;
```

Tracing and query-representation precomputation live in `05_tracing`. This
keeps stage 04 responsible for building index artifacts only.

## Semantic Sentence Index

`build_semantic_index.py` builds a separate cosine retrieval surface over the
sentences exposed by `index.duckdb`. It uses the same default embedding model as
semantic rescue, `BAAI/bge-small-en-v1.5`, and stores L2-normalized vectors:

```bash
python 04_index/build_semantic_index.py \
  --index "$OLMO2IR_INDEX_DIR" \
  --output-dir "$OLMO2IR_INDEX_DIR/semantic_sentence_index" \
  --embedding-model BAAI/bge-small-en-v1.5 \
  --batch-size 1024 \
  --device cuda:0,cuda:1
```

If `--device` is omitted, the builder uses all visible CUDA devices reported by
PyTorch. With multiple devices, it starts one spawned embedding worker per
device and each worker constructs its own model on that device. The outer
`--chunk-size` controls how many sentence rows are fetched from DuckDB and
handed to the encoder at once; by default it is
`batch_size * visible_device_count * 8`. Sentence rows are streamed in catalog
order by default. Use `--order-by sentence_id` only when deterministic
lexicographic vector order is worth the extra DuckDB sort.

Outputs:

| path | contents |
| --- | --- |
| `semantic_sentence_index/sentence_vectors.npy` | memory-mappable float32 sentence vector matrix |
| `semantic_sentence_index/sentence_vector_metadata.parquet` | `vector_index`, sentence ids, document ids, offsets, and sentence text |
| `semantic_sentence_index/manifest.json` | model, dimensions, paths, normalization, and timing metadata |

The Slurm entry point for the Alpha GPU stage is `slurm/04_semantic_index.sh`.
During a running build, metadata parts and a small build-state file are written
after each completed embedding chunk, after the vector memmap has been flushed.
If a Slurm timeout interrupts a run made with this version, rerunning the same
command resumes from that checkpoint.

Older interrupted runs did not have a real checkpoint. They usually left a
partially populated `sentence_vectors.npy`, but the old builder only finalized
metadata at the end and did not flush the vector memmap after each chunk. To
bootstrap from such a run, ask the builder to inspect the existing vector file.
It scans for the first row that is not finite or not approximately normalized,
then rebuilds metadata for the valid prefix and resumes embedding from that row:

```bash
python 04_index/build_semantic_index.py \
  --index "$OLMO2IR_INDEX_DIR" \
  --output-dir "$OLMO2IR_INDEX_DIR/semantic_sentence_index" \
  --embedding-model BAAI/bge-small-en-v1.5 \
  --batch-size 1024 \
  --device cuda:0,cuda:1 \
  --resume
```

For the Slurm wrapper, set `OLMO2IR_SEMANTIC_RESUME=1`. The scan reads
1,000,000 vectors at a time by default; tune that with
`OLMO2IR_SEMANTIC_RESUME_SCAN_CHUNK_SIZE` if needed.
Use `--force`, or `OLMO2IR_FORCE=1` with the wrapper, when intentionally
rebuilding an existing semantic-index directory from scratch.

## Wiki Pilot Index Timing

For the first scaling estimate, run the ordinary index Slurm wrapper after the
combined topic/syntactic pass. Run it once after lexical matching if you want a
lexical-only timing, then again after semantic rescue so the final index
includes both subcorpus roots:

```bash
sbatch \
  --export=ALL,OLMO2IR_LEXICAL_SUBCORPUS_DIR=/data/quokka/ws/YOUR_WORKSPACE/olmo-wiki-pilot/subcorpus/lexical,OLMO2IR_SEMANTIC_RESCUE_DIR=/data/quokka/ws/YOUR_WORKSPACE/olmo-wiki-pilot/subcorpus/rescue,OLMO2IR_INDEX_DIR=/data/quokka/ws/YOUR_WORKSPACE/olmo-wiki-pilot/index \
  slurm/04_index.sh
```

Use Romeo for this CPU Slurm job; the dataset mirror itself should have already
been completed through the Hugging Face CLI workflow in `01_dataset`.

This records index elapsed time in:

```text
$OLMO2IR_WIKI_SUBCORPUS_DIR/manifests/wiki_pilot_timing.json
```

The index script itself still writes `manifest.json` under
`$OLMO2IR_WIKI_INDEX_DIR`; compare that with the pilot timing manifest when
estimating the selected large-policy index build.
