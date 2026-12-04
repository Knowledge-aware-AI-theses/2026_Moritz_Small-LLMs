# AGENTS.md

## Project Goal

This project builds a high-recall information retrieval system for estimating whether facts generated from a small language model are covered by the model's training corpus.

The initial target corpus is `allenai/olmo-mix-1124`, the OLMo 2 pretraining mix. The retrieval system should support repeated experiments over a static index and return ranked candidate documents/windows for downstream coverage analysis.

## Corpus

- Dataset: `allenai/olmo-mix-1124`
- Source: https://huggingface.co/datasets/allenai/olmo-mix-1124
- Approximate scale from the dataset card:
  - 3.90T tokens
  - 22.4 TB uncompressed
  - 7.48 TB stored on Hugging Face
- Document text is defined by the dataset's `text` column. The `doc` column exists in the Hugging Face schema but may be null or source-specific metadata, so it must not be treated as the canonical text field.
- The corpus is split into subsets and should not be assumed to be fully normalized.
- The source `id`, `doc`, and `metadata` columns are inconsistently populated across subsets. The subcorpus must assign its own stable internal ids while preserving source ids and metadata when available.
- The corpus is primarily English, but indexing should not filter out other languages.

## Fact Input

Fact inputs are JSONL files with generated sentences or bullet points, named entities, raw tuple extraction output, and normalized tuples/quadruples.

Tuple fields may vary by experiment. Code should handle `triples`, `quadruples`, and other n-tuple containers, plus optional fields such as `context`, `time`, `location`, or similar experiment-specific attributes.

Typical scale:

- Around 3,000 source sentences or bullet points.
- Around 14,000-15,000 extracted triples or quadruples.

The retrieval system should be able to query with:

- Source sentences or bullet points.
- Named entities.
- Tuple subjects, predicates, objects, and contexts.
- Combinations of lexical, syntactic, and semantic query features.

## Retrieval Priorities

Recall is more important than precision during candidate generation.

The index should produce a ranked top-k candidate list so later experiments can reshape the candidate set by changing thresholds, ranking metrics, and downstream filters without rebuilding the index.

The current large-scale reduction plan is topic-first, then lexical, then
embedding rescue:

- Build topic labels from the produced sentences in `02_vocabulary/inputData`
  with Ai2's fastText WebOrganizer topic classifier:
  https://huggingface.co/allenai/dolma3-fasttext-weborganizer-topic-classifier/tree/main
  The script is `02_vocabulary/create_topic_collection.py`.
- Use those labels as the target topic set.
- Scan `wiki` first, later `dclm` and other selected subsets, with the same
  fastText classifier on CPU. The classifier should run over text, not URLs.
- Materialize a first topic-filtered subcorpus. Storing topic labels/clusters is
  optional but useful for audit and threshold tuning. The script is
  `03_subcorpus/topic_prefilter.py`.
- Run boundary-aware Aho-Corasick query-entity matching over that smaller
  topic-filtered subcorpus on CPU. Store documents that matched lexically. The
  script is `03_subcorpus/syntactic_match.py`.
- Skip lexically matched documents in the embedding rescue pass.
- For the remaining documents, use Alpha to compare document signature
  embeddings against precomputed codebook vectors. Reuse sentence embeddings
  from `02_vocabulary/create_sentence_embeddings.py` as the input to
  `02_vocabulary/create_codebook_vectors.py`. Add a separate embedding cache
  for triples/tuples later if that extra source is explicitly needed.
  Start with the first sentence of each remaining document as the document
  signature. The number of codebook vectors controls the speed/recall tradeoff:
  fewer vectors are faster but lower recall; more vectors are slower but higher
  recall. Codebooks are created by `02_vocabulary/create_codebook_vectors.py`.
- Add documents whose signature embedding is similar enough to a codebook vector
  under a documented threshold; discard the rest. The script is
  `03_subcorpus/semantic_rescue.py`.

Subcorpus creation and index construction are separate stages. The subcorpus
stage performs topic filtering, lexical matching, and semantic rescue. The
later index stage builds reusable retrieval structures over that reduced,
normalized subcorpus and can use richer fact terms without requiring another
full-corpus scan.

## First Pipeline Milestone

Build one inspectable query-entity vocabulary artifact from the input JSONL facts.

The vocabulary builder should:

- Parse JSONL records robustly.
- Extract only `query_entity` values for this first artifact.
- Normalize terms deterministically while preserving original observed forms.
- Produce a single JSONL output file for subcorpus creation.
- Normalize query-entity variants so overlapping entries can be inspected and de-duplicated, for example treating `The Hanging Gardens of Babylon` and `Babylon` as related terms and allowing the shorter redundant form to be omitted or downweighted when appropriate.
- Remove stopword-only and generic-only search terms after query-entity normalization and overlap handling; terms such as `the` or `book` must not be passed to subcorpus filtering.
- Track frequencies and original query-entity forms.
- Keep predicates and other tuple fields out of this stage; they can be used later by tracing or indexing.
- Emit a human-inspectable JSONL file.
- Let malformed JSONL fail visibly rather than silently dropping records; add explicit malformed-record logging only when the implementation needs tolerant parsing.

The same input folder should also feed later scripts that build:

- A topic-label collection from produced sentences.
- Codebook centroids from produced sentences and possibly normalized
  triples/tuples.

Keep these as separate artifacts from `query_entities.jsonl`.

## Project Layout

The project is organized into subprojects. Each major pipeline stage should have its own directory and Slurm entry point:

- `00_environment`: dependency and environment setup.
- `01_dataset`: dataset downloads, source mappings, and corpus access.
- `02_vocabulary`: fact JSONL parsing and inspectable vocabulary artifacts.
- `03_subcorpus`: topic-prefiltered, lexical, and semantic-rescue corpus reduction.
- `04_index`: static index construction over the reduced corpus.
- `05_tracing`: sentence and n-tuple fact tracing against the index.
- `06_analysis`: notebooks and result analysis.
- `slurm`: HPC batch entry points.

Keep immutable artifacts, intermediate pipeline outputs, and experiment-specific outputs separate.

The dataset subproject should focus on downloading or materializing the corpus into an HPC workspace and recording source mappings. It should not perform vocabulary filtering or indexing.

Use the Hugging Face CLI for OLMo-mix subset mirroring from Romeo CPU Slurm
jobs. Do not run large Hugging Face downloads on login nodes or GPU clusters.
Set `HF_HOME`, `HF_HUB_CACHE`, and `HF_XET_CACHE` inside the workspace so
Hugging Face cache state does not fill `/home`. Use a `quokka` workspace for
active OLMo2IR jobs by default because it is available to the Romeo CPU stages
and Alpha GPU stages. Treat `horse` and `walrus` as longer-lived follow-on
storage, not as the primary working directory for jobs that need shared
CPU/GPU access to subcorpus or index outputs.

The dataset stage must maintain a per-subset mapping of text column, original document id column if present, fallback document id recipe, and metadata columns to preserve. For OLMo-mix, `text` is the canonical document text column across validated subsets.

The subcorpus stage should normalize heterogeneous source subsets into a unified DuckDB database with stable `doc_id`, document `text`, sentence rows, and `metadata` fields. Because OLMo-mix subsets are not fully normalized, this stage should harmonize text extraction, document identifiers, metadata preservation, topic-filter provenance, lexical-match provenance, semantic-rescue provenance, and source provenance while recording any subset-specific assumptions.

The subcorpus should store both matched documents and derived sentence units. Sentence rows should include the parent `doc_id`, a stable `sentence_id`, `sentence_index`, sentence text, and offsets when available. Retrieval may rank sentences directly, and document-level scores can be aggregated from sentence/window scores.

The subcorpus scan may emit raw postings for retained documents, but final index construction, compaction, validation, and serving should remain in the index subproject.

## Index Design Direction

Prefer a static, reusable, vocabulary-limited inverted index backed by Python tooling.

DuckDB is acceptable for metadata, vocabulary tables, postings manifests, experiment logs, and query outputs. For very large postings, use a storage layout that can be written and read in chunks rather than requiring one giant in-memory table.

The index should store enough provenance to recover:

- Dataset subset.
- Shard or source file.
- Document id or row id.
- Optional byte offset or row-group position where available.
- Document/window text or a way to fetch it.

The system may later add semantic search, embeddings, or reranking, but lexical candidate generation should remain reproducible and inspectable.

## Resumability

Full corpus indexing must be pausable and resumable.

Long-running jobs should:

- Process shards independently.
- Write per-shard completion markers.
- Avoid rewriting completed shard outputs.
- Periodically flush intermediate results.
- Maintain manifests for input shards, output artifacts, and failed shards.
- Be safe to restart after Slurm walltime limits.

Assume TU Dresden HPC jobs may have a walltime around 48 hours unless confirmed otherwise.

## HPC Notes

- Do not run large indexing jobs on login nodes.
- Use CPU jobs for vocabulary-limited inverted index construction by default.
- Use Romeo for CPU-heavy work: Hugging Face mirroring, fastText topic
  classification, topic prefiltering, Aho-Corasick matching, and lexical index
  construction.
- Use Alpha for GPU-heavy embedding work, especially codebook-vector creation
  and semantic rescue over documents not already matched lexically.
- Consider Julia only for a single-node job that genuinely requires very large shared memory.
- Use fast scratch or local NVMe for temporary sort/merge files when available.
- Keep final reusable artifacts on durable project/work storage.

## Coding Guidelines

- Use Python as the primary implementation language.
- Prefer streaming readers for corpus and JSONL processing.
- Keep normalization deterministic and covered by tests.
- Separate vocabulary building, corpus scanning, index finalization, querying, and evaluation.
- Avoid silent data loss. Record malformed inputs and skipped documents with counts and examples.
- Make command-line tools configurable through explicit arguments.
- Keep experiment outputs separate from immutable index artifacts.
- Prefer direct, readable code over tiny abstraction layers. If a helper function
  is only called once, inline it unless doing so would make the caller deeply
  nested or materially harder to read.
- Do not wrap one-line expressions in helper functions just to name them. Use a
  local variable or a short inline comment at the call site instead.
- Trust fixed pipeline contracts once an upstream stage owns them. For example,
  if `02_vocabulary` produces deduplicated, normalized `search_normalized`
  values, downstream code should not re-normalize, re-deduplicate, or support
  legacy fallback columns unless there is an active compatibility requirement.
- Keep comments small and local. Use them to explain why an inlined block exists
  or what invariant it relies on, not to restate each line of code.

## Testing

Use small artificial corpora and fact files with known expected results.

Tests should cover:

- JSONL fact parsing.
- Entity, sentence, predicate, and tuple-field extraction.
- Normalization behavior.
- Vocabulary frequency/source accounting.
- Document and sentence/window tokenization.
- Per-shard resumability.
- Candidate ranking output shape.
- Provenance round trip from query hit back to corpus document/window.

## Open Design Questions

- Final vocabulary schema and normalization levels.
- Whether corpus units should be whole `doc` values, passages, sentence windows, or multiple granularities.
- Whether semantic search should be a separate embedding index or a second-stage reranker over lexical candidates.
- Exact top-k defaults and maximum candidate-set size per query.
- Exact DuckDB schema for manifests, metadata, vocabulary, and experiment logs.
