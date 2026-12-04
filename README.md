# 2026_Moritz_Small-LLMs

# Analysis of Factual Knowledge in Small Language Models using Domain-Constrained Materialization

---

## Repository layout

```
.
├── TinyLLMKnowledgeExploration/      # knowledge materialization + tuple branch
│   ├── original/                     # snapshot of the working repository (as used during the thesis)
│   └── cleaned/                      # minimal, documented subset needed to reproduce the thesis results
└── Olmo2IR/                          # fact tracing / information retrieval branch
    ├── original/                     # snapshot of the working repository (as used during the thesis)
    └── cleaned/                      # minimal, documented subset needed to reproduce the thesis results
```

| Project | Thesis chapters | Content |
|---|---|---|
| `TinyLLMKnowledgeExploration` | Sec. 3.1–3.3, 4.1–4.2, App. A–C, E | Materialization pipeline (subcrawls), triple/quadruple extraction, triple cleaning, canonicalization, confidence annotation, case study and crawl comparison |
| `Olmo2IR` | Sec. 3.4, 4.3, App. A.6–A.7, D | Subcorpus construction, inverted and semantic indexes, Wiki-pilot and whole-corpus retrieval, NLI evaluation, fact-tracing analysis |

### `original/` vs. `cleaned/`

- **`original/`** contains the repositories as they were during the thesis, including exploratory code, superseded script versions, notebooks, Slurm logs and intermediate outputs. Nothing was refactored, so paths and script names match the state in which the results were produced. It is kept for provenance, not for ease of use.
- **`cleaned/`** contains only the scripts, configurations and result files needed to reproduce the results reported in the thesis, with additional documentation. If the two ever disagree, `original/` is the version that was actually run.

---

## What is (and is not) in this repository

### Included
- All code used for the materialization pipeline, tuple extraction, cleaning, canonicalization, confidence annotation, retrieval and NLI evaluation.
- The materialized facts (crawl outputs) of all runs reported in the thesis.
- Extracted triples/quadruples (raw and cleaned), canonicalization outputs, confidence annotations, manual annotations and LLM-judge results.
- Notebooks and generated figures/tables used in the thesis.

### Not included: large files submitted to the examination office
Some result files exceed GitHub's file-size limits. They were **submitted to the examination office together with the thesis** and are not part of this repository:

Essentially anything in 05_tracing/outputs and 06_*/outputs which is referenced somewhere.
Which are mostly fact-tracing and NLI results, which can be reproduced deterministically. 

### Not included: the processed pre-training corpus
The processed corpus was **never archived or submitted**, because it is far too large to store. This covers the downloaded `olmo-mix-1124` shards, the topic-filtered subcorpora (the whole-corpus topic filter alone keeps ≈1.8 billion documents), the inverted indexes, the chunk embeddings and the partition-wise codebooks. All of it can be **rebuilt with the scripts in `Olmo2IR`** from the public dataset [`allenai/olmo-mix-1124`](https://huggingface.co/datasets/allenai/olmo-mix-1124), using the materialized facts in this repository as input. Rebuilding it takes substantial HPC resources: the fact-tracing part of the thesis used about 2,450 GPU hours and 3,550 CPU core-hours on the ZIH clusters Alpha, Romeo and Capella.

---

## Pipeline overview and where to find each step

```
OLMo 2 Instruct (1B/7B/13B/32B)
   │  MaterializationPipeline (YAML-configured subcrawl, vLLM, light format enforcement)
   ▼
materialized sentences per entity (JSONL) ─────────────────────────────┐
   │  TupleCreation: triple/quadruple extraction (OLMo 2 32B)          │  Olmo2IR
   │  → triple cleaning → canonicalization (1BL run)                   │  02 vocabulary / topics / codebooks
   │  → self-reported confidence annotation                            │  03 subcorpus (topic + Aho-Corasick + semantic rescue)
   ▼                                                                   │  04 inverted index / chunk embeddings + codebooks
triples, quadruples, canonical clusters, confidence scores             │  05 tracing (TF-IDF, k-gram TF-IDF, dense; routed for whole corpus)
                                                                       ▼  06 reranking, NLI (Qwen3-32B, Gemma 4), analysis
                                                       traced facts with NLI labels
```

### Runs reported in the thesis

Run codes as in the thesis: model size + `E` (explanatory relevance check) or `L` (loose relevance check). `1BT` = raw sentences without light format enforcement, `1Bw32BE` = 1B query model with the 32B model as explanatory relevance judge. Crawl files are relative to `TinyLLMKnowledgeExploration/original/TinyLLMKnowledgeExplorationOriginal/MaterializationPipeline/`, triple files are in `TupleCreation/tuplesFromLightEnforcement/tupleCreationJobs/{finalOutput,cleanedOutput}/`.

| Topic | Run | Crawl output | Triples |
|---|---|---|---|
| Babylon | 1BE | `subcrawl_output/facts/relevanceCheck.jsonl` | `triplesBabylonExpRel1B.jsonl` |
| Babylon | 1BL | `subcrawl_output/facts/finallyDet.jsonl` | `triplesBabylonLooseRel1B.jsonl` |
| Babylon | 1BT | `subcrawl_output/sent_facts/rawSentsBabylonLooseRelDet1B.jsonl` | `triplesFromSents1BCleanFormat.jsonl` |
| Babylon | 1Bw32BE | `subcrawl_output/facts/finallyDet32BReJudge.jsonl` | `triplesBabylon32BHelpRel1B.jsonl` |
| Babylon | 7BE / 7BL | `subcrawl_output/facts7B/expRelDet7B.jsonl` / `looseRelDet7B.jsonl` | `triplesBabylon{Exp,Loose}Rel7B.jsonl` |
| Babylon | 13BE / 13BL | `subcrawl_output/facts13B/expRelDet13B.jsonl` / `looseRel13BDet.jsonl` | `triplesBabylon{Exp,Loose}Rel13B.jsonl` |
| Babylon | 32BE / 32BL | `subcrawl_output/facts32B/expRelDet32B.jsonl` / `looseRelDet32B.jsonl` | `triplesBabylon{Exp,Loose}Rel32B.jsonl` |
| DAX 40 | 1BL, 7BE, 13BE, 32BE | `subcrawl_output_DAX40/daxfacts*/...` | `triplesDAX{1,7,13,32}B.jsonl` |
| TBBT | 1BL, 7BE, 13BE, 32BE | `subcrawl_output_tbbt/tbbtfacts*/...` | `triplesTBBT{1,7,13,32}B.jsonl` |

The quadruple experiments and the canonicalization case study use the Babylon 1BL run.

---

## Environment

- Python 3.12 on the ZIH HPC (Slurm). GPU stages ran on Alpha/Capella, CPU stages on Romeo.
- Local inference with **vLLM**, using structured outputs for format enforcement. Crawls use temperature 0, seed 42, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `VLLM_BATCH_INVARIANT=1`, `enforce_eager=True` and the `FLASH_ATTN` backend. As stated in the thesis, results are reproducible only on a fixed hardware/software configuration.
- NER: spaCy `en_core_web_lg` (pipeline), `en_core_web_trf` (post-processing).
- Embeddings: `BAAI/bge-small-en-v1.5`. Topic classifier: WebOrganizer fastText (`allenai/dolma3-fasttext-weborganizer-topic-classifier`). NLI judges: `Qwen/Qwen3-32B`, `google/gemma-4-26B-A4B-it`.
- Dependencies: `TinyLLMKnowledgeExploration/.../requirements.txt`, `Olmo2IR/.../requirements.txt`, and a separate vLLM environment (`Olmo2IR/.../06_alt_analysis/vLLMVenvRequirements.txt`).
- Slurm scripts contain absolute workspace paths of the ZIH cluster (e.g. `/data/quokka/ws/...`) and module loads. Adapt them before running elsewhere.

---

## Code that did not make it into the thesis

`TinyLLMKnowledgeExploration/original/` also contains work that was done during the thesis or the preceding research project but is **not part of the reported results**. It is kept for completeness only:

- `DataSparseLMs/`: experiments with data-sparse models (BabyLM). These models could not produce coherent text, so they were ruled out as query models (Sec. 3.1.1).
- `PromptTestPipeline/`, `FirstTestAndMiscellaneous/`, `FirstEntityPipeline/`, `MiniCrawl/`, `MaterializationStratTest/`: earlier pipeline versions and the preliminary prompt and format-enforcement experiments (App. E).
- `OlmoOnWiki/`, `TrainingCorpusExploration/`, `WikipediaCount/`, `TupleAndGraphInspection/`: early corpus and tracing explorations that preceded `Olmo2IR`.

---
