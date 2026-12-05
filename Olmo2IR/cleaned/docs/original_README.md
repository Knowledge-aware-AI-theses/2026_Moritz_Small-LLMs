# Olmo2IR

Olmo2IR builds a high-recall retrieval system for estimating whether generated facts are covered by `allenai/olmo-mix-1124`, the OLMo 2 pretraining mix.

The project goal is unchanged: derive inspectable query artifacts from produced
facts, reduce the OLMo-mix corpus into a normalized high-recall subcorpus, build
a reusable retrieval index over that reduced subcorpus, and trace generated
facts back to candidate evidence.

Subcorpus construction and index construction are separate stages. The
subcorpus stage is allowed to use cheap, high-recall filters to make the full
corpus tractable. The index stage then builds richer reusable retrieval
structures over the reduced corpus without requiring another large OLMo-mix
scan.

## Current Execution Plan

The current pipeline is topic-first, then lexical, then embedding rescue.
`wiki` is the first corpus subset for the pilot; later runs can add `dclm` and
other selected subsets.

1. Build query artifacts from `02_vocabulary/inputData`:
   query-entity vocabulary, fact-derived topic labels, and embedding codebook
   centroids. The new scripts are
   `02_vocabulary/create_topic_collection.py`,
   `02_vocabulary/create_sentence_embeddings.py`, and
   `02_vocabulary/create_codebook_vectors.py`.
2. Classify produced sentences with Ai2's fastText WebOrganizer topic
   classifier:
   https://huggingface.co/allenai/dolma3-fasttext-weborganizer-topic-classifier/tree/main
3. Use the resulting topic set to CPU-prefilter corpus documents on Romeo and
   immediately run boundary-aware Aho-Corasick query-entity matching for
   topic-retained documents in the same document-batch worker. The implementation
   entry point is `03_subcorpus/topic_syntactic_filter.py`.
4. Build the first reusable lexical index over the matched output.
5. Skip already matched documents in the embedding pass. For remaining
   documents, use Alpha to compare the embedding of the document's first
   sentence against precomputed codebook vectors built from produced sentences
   and optionally triples/tuples. Fewer codebook vectors are faster and lower
   recall; more vectors are slower and higher recall.
6. Add semantically rescued documents whose first-sentence embedding is similar
   enough to a codebook vector under a documented threshold. The implementation
   entry point is `03_subcorpus/semantic_rescue.py`.
7. Re-run `04_index/build_index.py` with both the lexical output and the
   semantic-rescue output as `--subcorpus` inputs so the final index includes
   both retention paths.

The wiki pilot should produce:

- A timed wiki subset download manifest.
- A fact-derived topic-label artifact.
- A combined topic-plus-syntactic wiki subcorpus over `data/wiki`.
- A semantic-rescue manifest for documents not already matched lexically.
- Timed lexical-only and lexical-plus-rescue inverted index builds.
- Artifact sizes, shard counts, matched document counts, retained sentence
  counts, and postings counts for extrapolating the selected large
  pretraining-data run.

Recommended sequence with `quokka` as the active workspace:

1. Download the wiki subset with the Hugging Face CLI from a CPU-cluster Slurm
   job as documented in `01_dataset/README.md`.
2. Run topic classification, topic prefiltering, Aho-Corasick matching, and
   index construction on Romeo.
3. Use Alpha for GPU embedding stages and Romeo for CPU-only clustering/index
   stages, reading and writing active artifacts in the same `quokka` workspace.

```bash
sbatch \
  --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSET_POLICY_NAME=wiki_pilot \
  slurm/01_dataset_hf_download.sh

sbatch \
  --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_LEXICAL_SUBCORPUS_DIR=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/subcorpus/wiki-lexical,OLMO2IR_SUBSET=wiki \
  slurm/03_topic_syntactic_filter.sh
```

The topic/semantic pipeline has one Slurm launcher per Python
script. Topic collection, topic prefiltering, and syntactic matching run on the
Romeo CPU partition. Sentence embedding and semantic rescue run on the Alpha GPU
partition. Codebook-vector clustering consumes precomputed embeddings and runs
on Romeo:

Submit the Romeo scripts from a Romeo login node. Submit the Alpha scripts from
an Alpha login node unless `sinfo` on the current login node shows the `alpha`
partition; on TU Dresden's current Romeo login, `sbatch` can accept Romeo jobs
while still rejecting `#SBATCH --partition=alpha` with "invalid partition
specified".

```bash
sbatch --export=ALL \
  slurm/02_topic_collection.sh

sbatch --export=ALL,OLMO2IR_TOPIC_TOP_K=3,OLMO2IR_FACT_TOPIC_DIR=02_vocabulary/outputs/facts_topic_collection \
  slurm/02_facts_topic_collection.sh

sbatch --export=ALL \
  slurm/02_sentence_embeddings.sh

sbatch --export=ALL,OLMO2IR_SENTENCE_EMBEDDINGS=02_vocabulary/outputs/sentence_embeddings/sentence_embeddings.npz,OLMO2IR_CODEBOOK_SIZE=512 \
  slurm/02_codebook_vectors.sh

sbatch --export=ALL,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSET=wiki,OLMO2IR_TOPIC_COLLECTION=02_vocabulary/outputs/facts_topic_collection,OLMO2IR_TOPIC_TOP_K=3,OLMO2IR_MAX_TARGET_TOPICS=11 \
  slurm/03_topic_syntactic_filter.sh

sbatch --export=ALL,OLMO2IR_SEMANTIC_THRESHOLD=0.70 \
  slurm/03_semantic_rescue.sh
```

The default embedding model is `BAAI/bge-small-en-v1.5`. Override
`OLMO2IR_EMBEDDING_MODEL` only when rebuilding both the sentence embedding
cache/codebook and semantic-rescue document embeddings with the same model.
The Slurm launchers source `slurm/hf_cache_env.sh`, which places `HF_HOME`,
`HF_HUB_CACHE`, `HF_XET_CACHE`, and SentenceTransformers cache state under the
workspace parent of the `Olmo2IR` checkout by default, e.g.
`/data/quokka/ws/.../_hf_home`.
Topic launchers also source `slurm/weborganizer_fasttext_model.sh`, which uses
that Hugging Face cache to resolve
`allenai/dolma3-fasttext-weborganizer-topic-classifier` and downloads
`model.bin` on demand. Set `OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL` only to force a
specific existing model path.

The Romeo subcorpus jobs use `SLURM_CPUS_PER_TASK` as their default worker
count and split large `.json.gz` shards into worker batches. Override
`OLMO2IR_TOPIC_SYNTACTIC_WORKERS`, `OLMO2IR_DOCS_PER_TASK`, and
`OLMO2IR_ROWS_PER_FILE` for throughput and output-flush tuning. Semantic rescue
defaults to four GPUs and one CPU on Alpha, with one worker per visible
embedding device. The wrapper infers logical `cuda:0..N-1` devices from
`CUDA_VISIBLE_DEVICES`. Set `OLMO2IR_EMBEDDING_DEVICES` only when you need an
explicit comma-separated logical device list.

`OLMO2IR_CODEBOOK_SIZE` controls the maximum auto-tuned codebook size for
semantic rescue. The codebook builder starts low and splits the worst cluster
until `OLMO2IR_TARGET_CLUSTER_COSINE` is met or that maximum is reached.
Use `OLMO2IR_EMBEDDING_DEVICES` for multi-device sentence embedding when Alpha
allocates more than one GPU, and `OLMO2IR_KMEANS_THREADS` to tune codebook
clustering CPU threads.

Do not launch selected large OLMo-mix subcorpus or index jobs until the wiki
pilot timing, topic-retention, lexical-match, and semantic-rescue manifests
have been inspected.

For the large download after the pilot, use a CPU-cluster Slurm job with the
Hugging Face CLI. To mirror all named source subsets, set
`OLMO2IR_SUBSETS`; to mirror the active policy, leave it unset and set
`OLMO2IR_SUBSET_POLICY_NAME`:

```bash
sbatch \
  --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSET_POLICY_NAME=ordinary_world_knowledge_initial \
  slurm/01_dataset_hf_download.sh
```

The default policy is `ordinary_world_knowledge_initial`, which downloads
`dclm`, `arxiv`, `pes2o`, and `wiki` while excluding the ambiguous `default`
subset plus math/code-heavy subsets.

After the wiki pilot, the same staged plan should be applied to larger selected
subsets: fastText topic prefilter on Romeo, Aho-Corasick matching on Romeo, then
embedding rescue on Alpha only for documents that did not already match
lexically.

## Subprojects

- `00_environment`: dependency and environment setup, including fastText topic
  classifier and embedding dependencies.
- `01_dataset`: CPU-cluster Hugging Face CLI subset mirroring, source
  mappings, corpus access, and subset inclusion policy.
- `02_vocabulary`: fact JSONL parsing, inspectable query-entity vocabulary,
  topic-label collection, and codebook vector construction.
- `03_subcorpus`: topic prefiltering, query-entity matching, and semantic
  rescue over the corpus.
- `04_index`: static index construction over the reduced corpus.
- `05_tracing`: sentence and n-tuple fact tracing against the index.
- `06_analysis`: notebooks and result analysis.
- `slurm`: HPC batch entry points.
