# 01 Dataset

This subproject records how `allenai/olmo-mix-1124` is selected and staged for
the retrieval pipeline. The dataset stage owns Hugging Face mirroring and
source mapping only; vocabulary filtering, subcorpus creation, and indexing are
later stages.

The dataset card reports approximately:

- 3.90T tokens
- 22.4 TB uncompressed
- 7.48 TB stored on Hugging Face

The Hugging Face repository exposes named data folders for `algebraic-stack`,
`arxiv`, `dclm`, `open-web-math`, `pes2o`, `starcoder`, and `wiki`, plus a
`default` config. Mirror named `data/<subset>/` folders explicitly. Avoid the
ambiguous `default` config unless there is a specific experiment reason to
test it.

## Download Policy

Run Hugging Face downloads as Romeo CPU Slurm jobs, not on login nodes and
not on GPU clusters. The Slurm job sources `slurm/hf_cache_env.sh`, which sets:

```bash
OLMO2IR_WORKSPACE_ROOT=$(dirname "$PROJECT_ROOT")
HF_HOME=$OLMO2IR_WORKSPACE_ROOT/_hf_home
HF_HUB_CACHE=$HF_HOME/hub
HF_XET_CACHE=$HF_HOME/xet
```

This keeps Hugging Face cache state out of `/home` and inside the workspace
that contains the `Olmo2IR` checkout. Override `OLMO2IR_WORKSPACE_ROOT` or
`HF_HOME` if the checkout is not inside the active `quokka` workspace.

Pass the dataset destination explicitly with `OLMO2IR_DATA_ROOT`; the cache root
and dataset mirror root are intentionally separate.

The Slurm script activates the project environment from `OLMO2IR_VENV`, falling
back to `.venv` next to the repository if `OLMO2IR_VENV` is not set.

References:

- https://compendium.hpc.tu-dresden.de/software/llm_inference/#hugging-face-hub
- https://compendium.hpc.tu-dresden.de/jobs_and_resources/alpha_centauri/#cluster-specific-filesystem-quokka
- https://compendium.hpc.tu-dresden.de/jobs_and_resources/romeo/#filesystems

## Workspace

Use the active `quokka` workspace:

```bash
cd /mnt/quokka/ws/ws_13/komo978d-fact_tracing
```

`quokka` is the active workspace because this project needs Romeo for CPU-only
dataset, topic-filter, Aho-Corasick, and index work, plus Alpha for GPU-only
semantic-rescue and embedding work. Store only actively used data on `quokka`; move completed
artifacts to longer-lived storage when needed.

## Wiki Pilot Download

Submit the wiki-only pilot download to a CPU partition:

```bash
cd /mnt/quokka/ws/ws_13/komo978d-fact_tracing/Olmo2IR
mkdir -p logs
sbatch \
  --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSET_POLICY_NAME=wiki_pilot \
  slurm/01_dataset_hf_download.sh
```

The job runs:

```bash
hf download allenai/olmo-mix-1124 \
  --repo-type=dataset \
  --revision main \
  --include "data/wiki/**" \
  --local-dir /mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124
```

## Mirror Each Named Source Subset

To mirror all named source subsets, excluding the ambiguous `default` config:

```bash
cd /mnt/quokka/ws/ws_13/komo978d-fact_tracing/Olmo2IR
mkdir -p logs
sbatch \
  --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSETS="algebraic-stack arxiv dclm open-web-math pes2o starcoder wiki" \
  slurm/01_dataset_hf_download.sh
```

To mirror the active experiment policy from `01_dataset/subset_policy.csv`:

```bash
cd /mnt/quokka/ws/ws_13/komo978d-fact_tracing/Olmo2IR
mkdir -p logs
sbatch \
  --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSET_POLICY_NAME=ordinary_world_knowledge_initial \
  slurm/01_dataset_hf_download.sh
```

The wrapper is resumable through the Hugging Face CLI. If a job hits the
walltime, resubmit the same command with the same `OLMO2IR_DATA_ROOT`.

Each subset writes a small TSV manifest under:

```text
$OLMO2IR_DATA_ROOT/_download_manifests/
```

## Why Not Git Clone

Hugging Face suggests `git clone` with `git-xet`, and that can mirror the whole
dataset repository. For this project, `hf download --include "data/<subset>/**"`
is the safer default because:

- It mirrors exactly the source subsets selected for the experiment.
- It avoids accidentally pulling the ambiguous `default` config.
- It keeps the on-disk layout expected by downstream code.
- It resumes cleanly through the Hugging Face CLI when the same Slurm job is
  resubmitted.

Use `git clone` only when you intentionally want a Git/Xet working copy of the
entire dataset repository and have already planned the storage and resume
strategy for that clone.

## Validated OLMo-Mix Schema

The Hugging Face dataset server schema and sample rows indicate that `text` is
the canonical document-text column for the OLMo-mix configs. The `doc`, `id`,
and `metadata` columns exist in the schema, but they are not reliable as
normalized fields:

- `doc` may be null or a source-specific JSON blob rather than document text.
- `id` may be populated for some rows, but should be treated as source
  provenance rather than the retrieval key.
- `metadata` may be null or source-specific JSON.

Therefore downstream stages should always create an internal `doc_id` during
subcorpus materialization and preserve source identifiers separately as
metadata.

## Source Mapping

Create a mapping table with one row per dataset subset:

| column | meaning |
| --- | --- |
| `subset` | OLMo mix subset/config name |
| `split` | dataset split, expected to be `train` |
| `text_column` | column containing document text, expected to be `text` |
| `source_doc_id_column` | original id column if present and populated; preserve but do not rely on it |
| `fallback_doc_id` | deterministic internal id recipe for `doc_id` |
| `metadata_columns` | columns to preserve as metadata |
| `validation_status` | whether the row was validated from schema, sample rows, or still needs follow-up |
| `notes` | irregularities or normalization notes |

Downstream stages should consume this mapping instead of hard-coding source
columns.

## Subset Policy Artifact

`01_dataset/subset_policy.csv` records named include/exclude policies with one
row per policy/subset pair:

| column | meaning |
| --- | --- |
| `policy_name` | experiment or run policy name |
| `subset` | OLMo mix subset/config name |
| `include` | boolean include/exclude decision |
| `rationale` | short reason for the decision |
| `status` | whether the policy is active, draft, or needs review |

`slurm/01_dataset_hf_download.sh` resolves the included subsets from this
file when `OLMO2IR_SUBSETS` is not set.
