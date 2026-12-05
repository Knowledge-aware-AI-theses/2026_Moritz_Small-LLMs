# 03 Subcorpus

This subproject scans the corpus and writes a high-recall, normalized
subcorpus. The current retention order is topic prefiltering, boundary-aware
query-entity matching, then embedding-based semantic rescue for documents that
did not already match lexically.

Inputs:

- Downloaded OLMo-mix files from `01_dataset`.
- The post-filtered query-entity vocabulary JSONL from `02_vocabulary/outputs/query_entities_frequency_filtered.jsonl`.
- A fact-derived topic-label collection from `02_vocabulary/inputData`.
- Codebook vectors built from produced sentences and optionally triples/tuples.

Outputs:

- Chunked Parquet files of matching documents and derived sentence units.
- Raw sentence posting Parquet files for the inverted index stage.
- Match metadata and term hit counts.
- Shard-level completion markers.
- Run and shard manifests.
- Topic-filter manifests and optional topic/cluster labels.
- Semantic-rescue manifests.

The matching strategy should favor recall. The base assumption is that
documents relevant to a generated fact about a query entity should usually
contain that query entity, and once those documents are retained, downstream
index and tracing stages can look for predicates, objects, contexts, and
sentence-level evidence. It is acceptable for this stage to include many false
positives if downstream ranking can filter them.

The base assumption has known failures. A generated fact about `Barack Obama`
may have been generalized from a document that says `44th President of the US`
without mentioning the name. The semantic-rescue pass exists to recover some of
these cases after topic filtering and lexical matching have done most of the
reduction.

The query-entity vocabulary should be normalized and inspected before running this scan. Broad overlapping forms, such as a short entity contained inside a more specific entity, should be handled according to the single JSONL artifact rather than applied accidentally. For example, `The Hanging Gardens of Babylon` and `Babylon` should lead to searches for `the hanging gardens` and `babylon`.

## Current Implementation

The current topic-first pipeline is implemented as three execution stages:

1. `02_vocabulary/create_topic_collection.py`
2. `02_vocabulary/create_sentence_embeddings.py`
3. `02_vocabulary/create_codebook_vectors.py`
4. `03_subcorpus/topic_syntactic_filter.py`
5. `03_subcorpus/semantic_rescue.py`
6. `04_index/build_index.py`

`topic_syntactic_filter.py` is the primary Romeo CPU entry point. A bounded
reader thread decompresses original corpus shards into raw JSONL line batches,
and worker processes parse those lines, run the fastText topic classifier, and
then run boundary-aware query-entity matching only for topic-retained
documents. It writes matched documents, sentence rows, and raw sentence
postings for the first index build, plus `unmatched_documents/*.parquet` for
the Alpha semantic-rescue stage.

Former legacy entry points, including the old lexical-only builder and the
split-stage topic prefilter/syntactic matcher, were removed so stage 03 has one
Romeo corpus scan path and one Alpha semantic-rescue path.

Example handoff:

```bash
python 02_vocabulary/create_topic_collection.py \
  --input-dir 02_vocabulary/inputData \
  --output-dir 02_vocabulary/outputs \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL"

python 02_vocabulary/create_sentence_embeddings.py \
  --input-dir 02_vocabulary/inputData \
  --output-dir 02_vocabulary/outputs/sentence_embeddings

python 02_vocabulary/create_codebook_vectors.py \
  --sentence-embeddings 02_vocabulary/outputs/sentence_embeddings/sentence_embeddings.npz \
  --output-dir 02_vocabulary/outputs/codebook \
  --codebook-size 512

python 03_subcorpus/topic_syntactic_filter.py \
  --input-root "$OLMO2IR_DATA_ROOT" \
  --topic-collection 02_vocabulary/outputs/facts_topic_collection \
  --vocabulary 02_vocabulary/outputs/query_entities_frequency_filtered.jsonl \
  --output-dir "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" \
  --max-target-topics 11 \
  --top-k 3 \
  --subset wiki \
  --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --rows-per-file 5000 \
  --docs-per-task 512

python 03_subcorpus/semantic_rescue.py \
  --lexical-output "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --codebook 02_vocabulary/outputs/codebook/codebook_vectors.npz \
  --output-dir "$OLMO2IR_SEMANTIC_RESCUE_DIR" \
  --threshold "$OLMO2IR_SEMANTIC_THRESHOLD"
```

Use `--keyword-topic-map` and `--hash-dim` for local smoke tests without the
fastText model or GPU embedding model.

`topic_syntactic_filter.py` streams original corpus shards into document
batches for small-shard-count pilots, but the default production mode assigns
one original `.json.gz` shard to each worker process. In shard-parallel mode,
each worker opens and decompresses its own source shard, avoiding a
single-reader gzip bottleneck without rechunking or recompressing the corpus.
The Slurm wrapper sets its worker count from `SLURM_CPUS_PER_TASK` by default,
flushes output chunks around `OLMO2IR_ROWS_PER_FILE=5000`, uses
`OLMO2IR_DOCS_PER_TASK=512` source documents per internal worker batch unless
overridden, and defaults `OLMO2IR_PARALLELISM_MODE=shard`.
It writes `manifests/run.started.json` at launch and updates
`checkpoints/*.progress.json` while a shard is running; `manifests/run.json`
and `checkpoints/*.complete.json` are written only after completed units.
Stage 03 worker pools default to Python's `spawn` start method so fastText,
SentenceTransformers, tokenizer, BLAS, and CUDA-related libraries are loaded
inside fresh worker interpreters rather than inherited through Linux `fork`.
Override `OLMO2IR_MULTIPROCESSING_START_METHOD` only for a measured reason.
`semantic_rescue.py` can also parallelize over unmatched Parquet chunks, but
each worker loads one SentenceTransformer model. The Alpha Slurm wrapper
defaults to four GPUs and one CPU, with one worker per visible embedding
device. It infers logical `cuda:0..N-1` devices from Slurm's
`CUDA_VISIBLE_DEVICES`. Set `OLMO2IR_EMBEDDING_DEVICES` only when you need an
explicit comma-separated logical device list. Increase
`OLMO2IR_EMBEDDING_BATCH_SIZE` only after checking GPU memory.

Slurm entry points:

Submit each wrapper from a login node whose Slurm controller exposes the target
partition. If `sinfo` on a Romeo login does not list `alpha`, submit the Alpha
GPU wrappers from an Alpha login node.

| script | partition | purpose |
| --- | --- | --- |
| `slurm/02_topic_collection.sh` | `romeo` | classify produced sentences and write the topic collection |
| `slurm/02_facts_topic_collection.sh` | `romeo` | classify crawl `facts` blocks and write a separate topic collection |
| `slurm/02_sentence_embeddings.sh` | `alpha` | embed produced input sentences once |
| `slurm/02_codebook_vectors.sh` | `romeo` | cluster sentence embeddings into codebook vectors |
| `slurm/03_topic_syntactic_filter.sh` | `romeo` | classify corpus shards and immediately run Aho-Corasick query-entity matching |
| `slurm/03_semantic_rescue.sh` | `alpha` | embed unmatched documents and rescue close semantic matches |
| `slurm/04_index.sh` | `romeo` | build the lexical-only index first, then the integrated lexical plus rescue index |

## Wiki Pilot Timing Run

The required first scaling and calibration test is a wiki-only pilot over the
downloaded `data/wiki` subset. It uses the same topic-plus-syntactic CPU pass,
semantic-rescue stage, and index builder that the selected large source policy
will use.

The wiki pilot should exercise the same staged path planned for larger subsets:

- Classify produced sentences to build the target topic set.
- Classify wiki documents with the WebOrganizer/fastText topic classifier on
  Romeo and immediately run Aho-Corasick query-entity matching for topic-retained
  documents in the same document-batch worker.
- Build the first lexical index over the matched output.
- Run semantic rescue on Alpha only for documents not already matched
  lexically, using first-sentence document embeddings and precomputed codebook
  vectors.
- Re-run the index builder with both lexical and semantic-rescue subcorpus
  roots so the final index includes both retention paths.

Romeo example after the Hugging Face wiki mirror from `01_dataset/README.md`
has landed in the `quokka` workspace:

```bash
mkdir -p logs
sbatch \
  --export=ALL,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_LEXICAL_SUBCORPUS_DIR=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/subcorpus/wiki-lexical,OLMO2IR_INDEX_DIR=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/index/wiki-lexical,OLMO2IR_SUBSET=wiki \
  slurm/03_topic_syntactic_filter.sh
```

Use `manifests/run.json`, `manifests/shards.jsonl`, and shard completion
markers from each stage to estimate selected large-policy cost. The most useful
first extrapolation fields are elapsed seconds, input bytes for `data/wiki`,
number of shards, documents seen, topic-retained documents, lexical matches,
semantic-rescue hits, sentences retained, postings emitted, and output bytes.

For a small local smoke test, add `--max-docs-per-shard` to the Python command.
Do not use that limit for the timing estimate that will drive selected
large-policy planning.

Direct wiki-pilot command, useful when adapting the Slurm job:

```bash
python 03_subcorpus/topic_syntactic_filter.py \
  --input-root "$OLMO2IR_DATA_ROOT" \
  --subset wiki \
  --topic-collection 02_vocabulary/outputs/facts_topic_collection \
  --vocabulary 02_vocabulary/outputs/query_entities_frequency_filtered.jsonl \
  --output-dir "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" \
  --max-target-topics 11 \
  --top-k 3 \
  --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --rows-per-file 5000 \
  --docs-per-task 512
```

To pin the pilot to exact shards, write a text manifest with one
`--input-root`-relative shard path per line, then pass `--input-manifest`.
The scanner still derives checkpoint and output chunk names from each shard's
relative path, so restarts remain resumable:

```bash
python 03_subcorpus/topic_syntactic_filter.py \
  --input-root "$OLMO2IR_DATA_ROOT" \
  --input-manifest wiki_shards.txt \
  --topic-collection 02_vocabulary/outputs/facts_topic_collection \
  --vocabulary 02_vocabulary/outputs/query_entities_frequency_filtered.jsonl \
  --output-dir "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" \
  --max-target-topics 11 \
  --top-k 3 \
  --workers "${SLURM_CPUS_PER_TASK:-32}"
```

For the selected large-policy scan, omit `--subset wiki` after the pilot timing
review, topic-filter review, semantic-rescue review, and runtime/storage
estimate are acceptable. The default large download policy is
`ordinary_world_knowledge_initial`, not the whole Hugging Face repository.

The matcher is exact and boundary-aware:

- It lowercases and normalizes document text with the shared normalizer.
- It matches normalized query-entity vocabulary terms only at token boundaries.
- `east` does not match `beast`; it can match `east`, `east.`, or `(east)`.
- The worker scans each document with a required `pyahocorasick` Aho-Corasick automaton and then applies boundary checks to hits.

Runtime fuzzy matching is deliberately not used in this stage. At OLMo-mix
scale, fuzzy matching should be handled by expanding and inspecting the
vocabulary before the large scan, then scanning the corpus with deterministic
exact boundary matching.

## Topic Prefilter

The topic filter is the first large-scale corpus reduction pass. It is not a
replacement for lexical matching; it creates a smaller corpus on which lexical
and embedding stages can spend more work.

The expected topic-filter workflow is:

- Classify produced sentences or crawl fact blocks to create the target topic
  signature.
- Classify candidate corpus documents with Ai2's WebOrganizer/fastText topic
  classifier:
  https://huggingface.co/allenai/dolma3-fasttext-weborganizer-topic-classifier/tree/main
- Retain documents whose top-k document labels have a non-empty intersection
  with the selected target topic signature.
- Record the classifier labels, probabilities, threshold, and whether the
  document was retained.

The fastText classifier probably should not depend on URLs. Use document text,
and rely on Romeo CPU parallelism for throughput. The threshold should be
configurable so later experiments can trade compute for recall. `--top-k`
defaults to `1`; increase it only for an explicit multi-label topic experiment.
`--max-target-topics` limits the target signature to the first N rows in
the selected topic collection JSON, whose topic rows are sorted by descending
count. The default is `11`, matching the current `k=3` facts-topic signature
experiment.
If a pilot retains nearly all documents by topic, tighten `--min-score`, lower
`--top-k`, or inspect/reduce the target topic signature before treating the
topic stage as a useful corpus reduction. For example, retaining 3.18M of
3.22M wiki documents means the topic filter is mostly acting as an audit label,
not a selective prefilter.
The classifier loader accepts either a full fastText `.bin` model or a
quantized `.ftz` model through `--fasttext-model`; validate topic-label and
score drift before changing production runs that depend on `--min-score`.
If `--topic-collection` points to a directory, the script resolves
`topic_collection_k{--top-k}.json` inside that directory. Passing an explicit
JSON file path still works.

## Semantic Rescue

The semantic-rescue pass handles topic-retained documents that did not already
match the query-entity vocabulary. Matched lexical documents must be skipped by
this pass to avoid unnecessary GPU work.

The planned workflow is:

- Build representative codebook vectors from produced sentences and possibly
  tuple/triple text in `02_vocabulary/inputData`.
- Embed the first sentence of each remaining document with the same embedding
  model used for the codebook vectors.
- Add a document to the subcorpus if its signature embedding is sufficiently
  similar to one or more codebook vectors.

The default embedding model is `BAAI/bge-small-en-v1.5`. Use Alpha for this
GPU-heavy stage, and keep the same model for both the sentence-derived codebook
and document-signature embeddings. The codebook size is an explicit trade-off:
fewer vectors mean faster comparison and lower recall; more vectors mean slower
comparison and higher recall.
Semantic rescue processes `unmatched_documents/*.parquet` files and checkpoints
one complete marker per input file, so interrupted runs can be restarted with
the same output directory. Multi-GPU runs assign at most one worker to each
declared embedding device.

## Unified Schema

Normalize all source subsets into shared document and sentence representations. The document table should use the source `text` column as canonical text and create its own internal ids:

| column | meaning |
| --- | --- |
| `doc_id` | stable internal id |
| `text` | full document text from the source `text` column |
| `metadata` | JSON metadata preserving original source information |
| `subset` | source subset/config |
| `shard_id` | source shard |
| `row_index` | source row index within the shard or local partition |
| `source_doc_id` | original `id` column if available and populated |
| `retention_path` | why this document entered the subcorpus, such as `topic_lexical` or `semantic_rescue` |
| `match_terms` | query-entity vocabulary terms that matched |
| `match_counts` | counts or compact statistics for matched terms |

The sentence table should be attached to the document table:

| column | meaning |
| --- | --- |
| `sentence_id` | stable internal sentence id |
| `doc_id` | parent document id |
| `sentence_index` | zero-based sentence position inside the document |
| `sentence_text` | extracted sentence text |
| `char_start` | start character offset in document text, if available |
| `char_end` | end character offset in document text, if available |
| `match_terms` | query-entity vocabulary terms that matched the sentence |
| `match_counts` | counts or compact statistics for matched terms |

Sentence rows are not a replacement for documents. They are the preferred retrieval evidence unit for per-sentence tracing, while document scores can be aggregated from sentence/window hits.

Because OLMo-mix subsets are heterogeneous, this stage should also apply the per-subset source mapping from `01_dataset`: text column, original id column when present, fallback id recipe, and metadata columns to preserve. Any subset-specific normalization assumptions should be written to logs or stage outputs.

The internal `doc_id` should be deterministic and independent of unreliable source ids, for example a hash over dataset name, subset, split, shard id, source row index, and source text hash. Preserve the source `id`, `doc`, and `metadata` columns in metadata when present, but do not use them as the primary retrieval id.

The database should remain useful even if the later index implementation changes.

## Index During Scan

Because this stage already scans every document with the query-entity vocabulary, it can also emit partial postings or term-hit tables.

The current implementation uses this compromise:

- During scanning, write the normalized subcorpus and raw sentence posting chunks.
- Document retention should record whether the document came through
  topic-prefilter plus lexical matching, or through semantic rescue.
- For every retained sentence, emit cheap unigram postings over the normalized lower-case sentence text.
- Write per-shard vocabulary statistics and unify them into a global subcorpus vocabulary after all pending workers finish.
- Keep final index construction in `04_index`.
- Let `04_index` compact, score, validate, and expose the retrieval index.

This avoids a second expensive corpus scan while preserving clean project boundaries.

## Output Layout

`topic_syntactic_filter.py` writes chunked, append-safe artifacts under the
lexical output directory:

| path | contents |
| --- | --- |
| `documents/*.parquet` | retained documents with deterministic `doc_id`, source provenance, metadata JSON, and query-entity match counts |
| `unmatched_documents/*.parquet` | topic-retained documents that failed query-entity matching and should feed semantic rescue |
| `topic_rejected_documents/*.parquet` | topic-rejected documents kept for audit and threshold review |
| `sentences/*.parquet` | retained sentence rows with `sentence_id`, parent `doc_id`, original sentence text, lower-case normalized sentence text, offsets, and sentence-level query-entity matches |
| `sentence_postings/*.parquet` | raw unigram postings: `term`, `sentence_id`, `doc_id`, `tf` |
| `worker_vocab/*.parquet` | per-shard vocabulary counts over retained sentence tokens |
| `checkpoints/*.complete.json` | per-shard completion markers |
| `checkpoints/*.progress.json` | last known per-shard progress for running or interrupted jobs |
| `manifests/*.json*` | run and shard summaries |

## Resumability

Each corpus-facing input unit gets a deterministic checkpoint marker.
`topic_syntactic_filter.py` checkpoints original corpus shards, and
`semantic_rescue.py` checkpoints unmatched-document Parquet chunks. Re-running
the same command skips completed units and processes only missing markers. Run
manifests are rebuilt from completed checkpoint markers, so a restarted job
reports cumulative completed work rather than only the current Slurm
allocation.
If a Slurm allocation ends mid-shard, partial Parquet chunks and
`*.progress.json` files can exist without a `*.complete.json` marker. That
shard will be processed again on the next run. Before restarting an incomplete
shard, `topic_syntactic_filter.py` removes only that shard key's old partial
chunks, worker vocabulary, and progress marker so repeated attempts do not
duplicate rows from interrupted work. Completed shard outputs are left intact.

For real OLMo-mix runs, submit CPU stages through Slurm on Romeo. Use Alpha for
GPU embedding/codebook and semantic-rescue jobs. Do not launch a full scan on a
login node.
