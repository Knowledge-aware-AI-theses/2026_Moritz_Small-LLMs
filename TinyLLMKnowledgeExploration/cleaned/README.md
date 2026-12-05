# TinyLLMKnowledgeExploration (cleaned)

Knowledge materialization from OLMo 2 Instruct models (1B–32B) and the tuple branch of the thesis: triple/quadruple extraction, triple cleaning, canonicalization, confidence annotation and the analysis of the crawls (thesis Sec. 3.1–3.3, 4.1–4.2, App. A–C).

> ⚠️ **Paths are probably broken.** These files were copied out of `../original/TinyLLMKnowledgeExplorationOriginal/` and partly renamed after the thesis was finished, and they were **not re-run** afterwards. Relative paths in Slurm scripts and notebooks (e.g. `../../../MaterializationPipeline/subcrawl_output/...`), hard-coded file names, and absolute cluster paths and module loads of the ZIH HPC still refer to the old layout. The tables below give the original location of every file, so inputs and outputs can be matched again. The code itself was not changed.

## Layout

```
cleaned/
├── src/
│   ├── materialization_pipeline/   # YAML-configured crawl pipeline (entry point: ConfigParser.py)
│   └── tuple_creation/
│       ├── triples/                # (s,p,o) extraction with OLMo 2 32B
│       ├── quadruples/             # temporal / spatial / free-choice quadruples
│       ├── canonicalization/       # model-based entity + predicate canonicalization
│       └── confidence/             # self-reported confidence of the query model
├── configs/materialization/        # pipeline configurations
├── slurm/                          # job scripts (ZIH HPC), grouped by step
├── notebooks/                      # cleaning, evaluation and plotting notebooks (numbered in pipeline order)
├── data/                           # crawl outputs, tuples, annotations, judge results
├── results/                        # figures and generated LaTeX tables used in the thesis
└── requirements.txt
```

## 1. Materialization pipeline

Run from `src/materialization_pipeline/`:

```bash
python -u ConfigParser.py --config_path <config.yaml>
```

The YAML file defines the stages (`nodes`), their resources and their connections (`edges`). See App. A.1 of the thesis for an annotated example. Processing steps are registered in `ProcessingStepCollection.py`. The steps used in the thesis are `no_db_dedup`, `light_enforced_fact_gen`, `fact_gen_sents` (1BT only), `language_filter`, `immediate_hallucination_filter`, `agnostic_ner_spacy` / `agnostic_ner_spacy_sents`, `write_back`, `relatedness` (loose check) and `relatedness_exp` (explanatory check). The other registered steps belong to earlier pipeline versions.

The vLLM settings for reproducibility (seed 42, temperature 0, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `VLLM_BATCH_INVARIANT=1`, `enforce_eager=True`, `FLASH_ATTN`) are set in the code and Slurm scripts. See thesis Sec. 3.1.6.

### Configs → runs

| Config | Topic | Query model | Used for |
|---|---|---|---|
| `basicConfigLightEnforcement.yaml` | Babylon | 1B | 1BE, 1BL, 1Bw32BE (see note) |
| `basicConfigLightEnforcement{7B,13B,32B}.yaml` | Babylon | 7B / 13B / 32B | xBE, xBL (see note) |
| `basicConfigSentences.yaml` | Babylon | 1B | 1BT (raw sentences, no light format enforcement) |
| `basicConfigLightEnforcementDAX40*.yaml` | DAX 40 | 1B / 7B / 13B / 32B | DAX runs |
| `basicConfigLightEnforcementTBBT*.yaml` | TBBT | 1B / 7B / 13B / 32B | TBBT runs |
| `basicConfigLightEnforcementNoFilter.yaml` | Babylon | 1B | language-drift example without language filter (App. A.3) |

**Note:** The Babylon configs were switched between the loose (`relatedness`) and explanatory (`relatedness_exp`) check, and for 1Bw32BE between judge models, by editing the YAML before each run. The files contain only the state of their last run. To reproduce a run, set the relevance step and its model according to the run code.

The Slurm scripts in `slurm/materialization/` are the originals. Each is hard-wired to one config, and in the archived state all four point to the TBBT configs, so edit `--config_path` before submitting.

### Crawl outputs (`data/crawls/`)

| File | Original location (`MaterializationPipeline/…`) |
|---|---|
| `babylon_1BE.jsonl` | `subcrawl_output/facts/relevanceCheck.jsonl` |
| `babylon_1BL.jsonl` | `subcrawl_output/facts/finallyDet.jsonl` |
| `babylon_1BT.jsonl` | `subcrawl_output/sent_facts/rawSentsBabylonLooseRelDet1B.jsonl` |
| `babylon_1Bw32BE.jsonl` | `subcrawl_output/facts/finallyDet32BReJudge.jsonl` |
| `babylon_7BE.jsonl` / `babylon_7BL.jsonl` | `subcrawl_output/facts7B/expRelDet7B.jsonl` / `looseRelDet7B.jsonl` |
| `babylon_13BE.jsonl` / `babylon_13BL.jsonl` | `subcrawl_output/facts13B/expRelDet13B.jsonl` / `looseRel13BDet.jsonl` |
| `babylon_32BE.jsonl` / `babylon_32BL.jsonl` | `subcrawl_output/facts32B/expRelDet32B.jsonl` / `looseRelDet32B.jsonl` |
| `dax40_1BL.jsonl` | `subcrawl_output_DAX40/daxfacts/detLoosRelDax401B.jsonl` |
| `dax40_7BE.jsonl` | `subcrawl_output_DAX40/daxfacts7B/detRelExpDax407B.jsonl` |
| `dax40_13BE.jsonl` | `subcrawl_output_DAX40/daxfacts13B/detDax4013B.jsonl` |
| `dax40_32BE.jsonl` | `subcrawl_output_DAX40/daxfacts32B/detRelExpDAX4032B.jsonl` |
| `tbbt_1BL.jsonl` | `subcrawl_output_tbbt/tbbtfacts/detLooseRelTBBT1B.jsonl` |
| `tbbt_7BE.jsonl` | `subcrawl_output_tbbt/tbbtfacts7B/detRelExpTBBT7B.jsonl` |
| `tbbt_13BE.jsonl` | `subcrawl_output_tbbt/tbbtfacts13B/detRelExpTBBT13B.jsonl` |
| `tbbt_32BE.jsonl` | `subcrawl_output_tbbt/tbbtfacts32B/detRelExpTBBT32B.jsonl` |

Each line is one entity state: query entity, parent, depth, generated facts and extracted named entities. The language-drift crawl (`subcrawl_output_no_filter/`, 89 MB) is only in `original/`.

## 2. Tuple creation

`TJ` = `original/…/TupleCreation/tuplesFromLightEnforcement/tupleCreationJobs/`, `TL` = its parent folder.

| Step (thesis) | Code / job scripts | Input | Output | Original location |
|---|---|---|---|---|
| Triple extraction (3.2.1) | `src/tuple_creation/triples/createTriplesVLLM.py`, `slurm/triples/createTriples*.sh` | `data/crawls/*` (the job scripts reference the original crawl paths) | `data/triples_raw/` | `TJ/createTriplesVLLM.py`, `TJ/finalOutput/` |
| Triples from raw sentences (1BT) | `notebooks/01_triples_from_raw_sentences_1BT.ipynb` | `babylon_1BT` | `data/triples_raw/triplesFromSents1BCleanFormat*.jsonl` | `TJ/tuplesFromSents.ipynb` |
| Quadruple extraction (3.2.2) | `src/tuple_creation/quadruples/createQuadruples{Temporal,Spatial,FreeChoice}.py`, `slurm/quadruples/` | `babylon_1BL` | `data/quadruples/quadruples_babylon_1BL_*.jsonl` | `TL/createQuadruples*Alt.py` (renamed, the `Alt` versions are the ones the job scripts call), `TJ/quadruples/*Alt.jsonl` |
| Fourth-slot classification | `notebooks/04_quadruple_fourth_slot.ipynb` | free-choice quadruples | `data/quadruples/freeChoiceQuadruplesClassified.jsonl` | `TL/fourthSlotInspect.ipynb`, `TJ/quadruples/` |
| Triple cleaning (3.2.3, App. A.4) | `notebooks/02_triple_cleaning.ipynb` | `data/triples_raw/` | `data/triples_cleaned/`, `cleaning_stats.tex` | `TJ/tripleCleaningCombined.ipynb`, `TJ/cleanedOutput/` |
| IE evaluation, Gemma 4 judge + manual annotation | `notebooks/03_ie_evaluation_llm_judge.ipynb` | cleaned triples | `data/ie_evaluation/` | `TJ/tripleContentCheck.ipynb`, `TJ/llm_judge_results_v2.jsonl`, `TJ/manual_annotation_filled.csv`, … |
| Canonicalization (3.2.4, App. A.5) | `src/tuple_creation/canonicalization/caseStudyCanonicalization{QEE,QERE}.py`, `slurm/canonicalization/` | `data/triples_cleaned/triplesBabylonLooseRel1B.jsonl` | `data/canonicalization/output/` | `TJ/caseStudyCanonicalization*.py`, `TJ/canonicalizationOutputEx/` |
| Canonicalization evaluation | `notebooks/05_canonicalization_plots.ipynb`, `06_canonicalization_examples.ipynb` | canonicalization output | `data/canonicalization/evaluation/` | `TJ/canonicalizationEvaluationEx/` |
| Confidence annotation (3.3) | `src/tuple_creation/confidence/confidenceAnnotateSentences.py`, `slurm/confidence/` | `data/triples_cleaned/` | `data/confidence_annotations/` (input for `Olmo2IR`) | `TJ/confidenceAnnotateSentences.py`, `TJ/annotated_results/` |
| Case study and crawl comparison (4.1–4.2, App. B) | `notebooks/07_babylon_case_study.ipynb`, `08_crawl_comparison_plots.ipynb`, `09_qualitative_analysis.ipynb` | crawls, cleaned triples | `results/` | `TJ/caseStudyBetterFont.ipynb`, `TJ/resultInspectionPlots.ipynb`, `TJ/qualitativeAnalysis.ipynb`, plot folders in `TJ/` |

`QERE` canonicalizes query entities and predicates (with predicate-clustering-assisted examples). `QEE` canonicalizes query entities only, with examples. Together they give the "with vs. without relation clustering" comparison of Sec. 4.1.

Triple files are named after the runs: `triplesBabylon{Exp,Loose}Rel{1B,7B,13B,32B}` (Babylon E/L), `triplesBabylon32BHelpRel1B` (1Bw32BE), `triplesDAX*`, `triplesTBBT*`, `triplesFromSents1BCleanFormat*` (1BT).

## Not included here
Earlier pipeline versions, intermediate crawls, superseded script versions, `DataSparseLMs/` and the preliminary experiments are only in `../original/`. See the repository README.
