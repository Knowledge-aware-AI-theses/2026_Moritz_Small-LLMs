# 00 Environment

This subproject owns the Python environment and dependency setup.

Recommended shared HPC setup:

```bash
module load release/25.06
module load CUDA/12.8.0
module load GCCcore/13.3.0
module load Python/3.12.3

cd /data/quokka/ws/13/komo978d-fact_tracing/Olmo2IR
python -m venv /data/quokka/ws/13/komo978d-fact_tracing/.venv
source /data/quokka/ws/13/komo978d-fact_tracing/.venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

Submit jobs with the venv path:

```bash
export OLMO2IR_VENV=/data/quokka/ws/13/komo978d-fact_tracing/.venv
```

CPU Slurm scripts run on Romeo and load `release/25.06`, `GCCcore/13.3.0`,
and `Python/3.12.3` before activating the venv. CUDA is needed for Alpha GPU
stages and can be loaded when building the shared environment; the dataset
download, topic prefilter, Aho-Corasick matching, and lexical index jobs remain
CPU jobs.

Submit jobs from a login node attached to the target Slurm controller. In
practice, Romeo login nodes can submit Romeo jobs, but may reject Alpha scripts
with `invalid partition specified: alpha`; submit Alpha GPU wrappers from an
Alpha login node unless `sinfo` on the current login node lists `alpha`.

The second-stage vocabulary filter uses `en_core_web_trf`. This model pulls in
PyTorch and is larger than the small spaCy model, so install it once in the
shared project environment rather than repeatedly inside jobs. Keep NumPy on the
1.x line (`numpy>=1.26,<2`) for compatibility with the local PyTorch build used
by the transformer pipeline.

The subcorpus scanner requires `pyahocorasick` for boundary-aware multi-pattern
query-entity matching; there is no regex fallback path.

The topic-prefilter stage uses the Ai2 WebOrganizer fastText topic classifier:

```text
https://huggingface.co/allenai/dolma3-fasttext-weborganizer-topic-classifier/tree/main
```

Treat it as a required dependency for the topic-first pipeline. The Hugging
Face `model.bin` is about 4.2 GB. The topic Slurm wrappers resolve it through
the shared Hugging Face cache and download it on demand once per workspace
cache. This stage should run on Romeo with CPU parallelism.

The semantic-rescue stage runs on Alpha. The default embedding model is
`BAAI/bge-small-en-v1.5`; use one model consistently for both codebook vectors
and document first-sentence embeddings. Revisit the choice after measuring GPU
throughput, recall behavior, and input signature quality.

On HPC, create the environment on durable project storage rather than temporary node-local storage.
