# Olmo2IR (cleaned)

Fact tracing: retrieval of the materialized sentences in the OLMo 2 pre-training corpus `allenai/olmo-mix-1124`, followed by NLI judgment with `Qwen/Qwen3-32B` and `google/gemma-4-26B-A4B-it` (thesis Sec. 3.4, 4.3, App. A.6–A.7, D).

> ⚠️ **Paths are probably broken.** These files were copied out of `../original/Olmo2IR Original/` after the thesis and **not re-run**. Unlike the TinyLLM project, the numbered stage folders were kept at the top level, so that `PROJECT_ROOT = Path(__file__).parents[1]` and the imports of `olmo2ir/` and the shared helpers still resolve. However, the Slurm scripts contain absolute workspace paths of the ZIH HPC (`/data/quokka/ws/...`, `/mnt/quokka/...`), module loads and venv locations, and many defaults point to output folders (e.g. `05_tracing/outputs/`) that are not part of this archive. Adapt them before running.

## The processed corpus is not included
The downloaded corpus shards, topic-filtered subcorpora, inverted indexes, chunk embeddings, codebooks and top-k traces are far too large to archive. They can be rebuilt with the stages below from the public dataset and the inputs in `02_vocabulary/inputData/`. Some of the large result files (full NLI outputs, Wiki-pilot top-k matches) were submitted to the examination office instead. See the repository README.

## Stages

| Stage | Scripts | Slurm | Thesis |
|---|---|---|---|
| `00_environment/` | setup notes | — | |
| `01_dataset/` | `source_mapping.csv`, `subset_policy.csv` (pilot: `wiki`; whole corpus: `default`, `dclm`, `arxiv`, `pes2o`, `wiki`) | `01_dataset_hf_download.sh` | 3.4.1, 4.3 |
| `02_vocabulary/` | `build_vocabulary.py`, `filter_common_vocabulary.py` (query-entity vocabulary); `create_facts_topic_collection.py`, `create_topic_collection.py` (WebOrganizer target topics); `create_sentence_embeddings.py`, `create_codebook_vectors.py` (codebook of the generated sentences) | `02_*.sh` | 3.4.3, App. A.6.1–A.6.2 |
| `03_subcorpus/` (Wiki-pilot) | `topic_syntactic_filter.py` (topic filter + Aho-Corasick matching), `semantic_rescue.py` | `03_topic_syntactic_filter.sh`, `03_semantic_rescue.sh` | 3.4.3 |
| `03_alt_subcorpus/` (whole corpus) | `topic_based_filter.py` (k=2, τ=0.3, N=11); `repair_partitions.py`, `wipe_nodes_for_redo.py` as operations helpers | `03_topic_alt.sh` | 3.4.4 |
| `04_index/` (pilot) | `build_index.py` (sentence-level inverted index), `create_stopword_filtered_catalog.py`, `build_semantic_index.py` (exhaustive sentence embeddings) | `04_index.sh`, `04_stopword_filtered_catalog.sh`, `04_semantic_index.sh` | 3.4.3 |
| `04_semantic_index/` (whole corpus) | `04a_compute_embeddings.py`, `04aa_*` (tokenize/embed/compute remaining partitions, repair), `04b_build_codebooks.py` (partition-wise codebooks), `create_embeddings.py`, `patch_empty_docids.py`, `semantic_index_common.py` | `04*.sh` | 3.4.4, App. A.7 |
| `05_tracing/` (pilot) | `precompute_{tfidf,kgram,semantic}_representations.py`, `trace_sparse_tfidf.py`, `trace_sparse_kgram.py`, `trace_semantic.py`, `create_topk_matches.py`, `filter_junk_matches.py` (non-prose filter), `create_evaluation_jsonl.py`; helpers `sparse_trace_common.py`, `tracing_common.py`, `tracing_cache.py` | `05_*.sh`, `06_filter_junk_matches.sh` | 3.4.3, App. A.6.3 |
| `05_alt_tracing/` (whole corpus) | `sem_trace_codebook.py` (codebook-routed search, n_probe=6, k_pool=50, k_doc=3), `finish_sem_trace_codebook.py` | `05_trace_semantic_alt.sh`, `05_finish_alt_trace.sh` | 3.4.4 |
| `06_analysis/` (pilot NLI) | `checkEntailmentWiki{,Gemma4}.py` (pairwise), `checkEntailmentConcatenatedWiki{,Gemma4}.py` (concatenated top-k), one `.sh` per retrieval method (semantic / TF-IDF / k-gram) and judge | `*.sh` in the folder | 3.4.5, 4.3 |
| `06_alt_analysis/` (whole corpus + analysis) | `rerank_matched_docs.py` (sentence-level reranking), `checkEntailment{,Gemma4}.py`, `checkEntailmentConcatenated{,Gemma4}.py`, `factTracingData.py`, `plot_style.py`; notebooks `01_entailment_sampling_annotation`, `02_tfidf_kgram_analysis_annotation`, `03_thesis_figures_fact_tracing` | `slurm/06_rerank_matched_docs.sh`, `*.sh` in the folder | 4.3, App. D |
| `olmo2ir/` | shared library: normalization, stopwords, topic classifier, embedding models, pipeline utilities | | |
| `tests/` | unit tests (`pytest`) | | |

NLI scripts require the separate vLLM environment in `06_alt_analysis/vLLMVenvRequirements.txt`. The concatenated-NLI Slurm scripts call a helper `analyzeNliLengthsConcatenated.py`, which does not exist in `original/` either.

## Data included

| Path | Content |
|---|---|
| `02_vocabulary/inputData/` | the generated sentences, as cleaned triple files per run (= `TinyLLMKnowledgeExploration/cleaned/data/triples_cleaned/`) |
| `02_vocabulary/outputs/` | query-entity vocabularies, target topic collection, topic labels of the facts (`topic_sentences.jsonl`, 77 MB, omitted since it can be regenerated) |
| `03_subcorpus/outputs/` | manifests of the pilot topic filter and semantic rescue |
| `06_alt_analysis/annotated_results/` | sentences with confidence scores (from TinyLLM) |
| `06_alt_analysis/annotation/` | manual NLI annotation (taxonomy in App. B.5) |
| `06_alt_analysis/outputs/whole_corpus_entailment_eval/` | whole-corpus NLI results (reduced form) |
| `06_alt_analysis/{analysis_output,tables,figures,RetrievalPlots,wikiVsWholeCorpusfigures}/`, `06_analysis/WikipilotPlots/` | figures and tables of Sec. 4.3 and App. D |

## Left in `original/` only
BM25 / fuzzy tracing variants not reported in the thesis (`trace_direct.py`, `trace_fuzzy.py`, `lexical_search.py`), exploratory notebooks, logs, agent notes (`AGENTS.md`, `POSSIBLE_THREADS.md`) and one-off helper scripts.

The original project README with the full HPC instructions is in `docs/original_README.md`, and the system description in `docs/architecture.md`.
