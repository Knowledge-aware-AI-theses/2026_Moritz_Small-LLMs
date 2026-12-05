#!/usr/bin/env python
"""
Stage A recovery - CPU tokenization stage.

This script is the CPU-only half of the split:
  - runs on a CPU partition, with as many cores as you can get
  - figures out, per document, whether Stage A truncated it (same doc_id
    diff against the existing Stage-A embeddings the combined script used)
  - tokenizes the *entire* document (no truncation) and builds the
    overlapping recovery token windows, exactly as before
  - writes only token ids + bookkeeping metadata to disk - no GPU, no
    model forward pass, nothing that needs a GPU allocation

04aa_embed_rest.py is the paired GPU-only stage: it reads what this script
writes and does nothing but batch-padding + forward passes.

Output per partition:

    <output-dir>/<partition-stem>/
        chunks.npz
        manifest_tokenize.json

chunks.npz contains one entry per recovery chunk:
    input_ids     - dtype=object array of variable-length int32 arrays
    doc_ids       - dtype=object array of str
    chunk_ids     - int32
    token_starts  - int64 (token index into the full, untruncated document)
    token_ends    - int64
    char_starts   - int64 (character offset into the original doc text -
                     lets a query-time hit be sliced directly out of the
                     source text, instead of only reconstructible via
                     lossy tokenizer.decode())
    char_ends     - int64
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_index_common import StageCheckpointManager, assign_partitions


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OVERLAP = 64
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"

WORKER_TOKENIZER = None
WORKER_MAX_SEQ_LENGTH = None


# ---------------------------------------------------------------------------
# CPU worker init
# ---------------------------------------------------------------------------

def init_tokenize_worker(embedding_model_path: str) -> None:
    """
    Runs once per CPU worker process.

    Loads only the fast Hugging Face tokenizer. No SentenceTransformer
    model weights are loaded because this stage never performs inference.
    """
    global WORKER_TOKENIZER, WORKER_MAX_SEQ_LENGTH

    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    from transformers import AutoTokenizer

    WORKER_TOKENIZER = AutoTokenizer.from_pretrained(
        embedding_model_path,
        use_fast=True,
    )
    WORKER_MAX_SEQ_LENGTH = WORKER_TOKENIZER.model_max_length

    if WORKER_MAX_SEQ_LENGTH > 100000:
        # BGE-small's SentenceTransformer configuration uses 512 tokens.
        WORKER_MAX_SEQ_LENGTH = 512


    print(
        f"[tokenize-worker] pid={os.getpid()} "
        f"max_seq_length={WORKER_MAX_SEQ_LENGTH}",
        flush=True,
    )

# ---------------------------------------------------------------------------
# Special-token handling (version-robust)
#
# Duplicated from 04aa_compute_rest.py / 04aa_embed_rest.py rather than
# imported from either: this script runs on a different partition/venv
# (CPU cluster) and should have zero import-time dependency on the
# GPU-side script.
# ---------------------------------------------------------------------------

def add_special_tokens(tokenizer, content_ids: list[int]) -> dict[str, list[int]]:
    """
    Wrap already-tokenized content ids with the model's normal special
    tokens (e.g. [CLS] ... [SEP]), without depending on
    `PreTrainedTokenizerBase.prepare_for_model`.

    transformers>=5 removed `prepare_for_model` from the "fast"
    (tokenizers-library-backed) tokenizer classes, e.g. the current
    `BertTokenizer`; it now only exists on the legacy slow implementation.
    This helper works with both, and with the transformers>=5 fast path.
    """

    if hasattr(tokenizer, "prepare_for_model"):
        prepared = tokenizer.prepare_for_model(
            content_ids,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
        )
        return {"input_ids": prepared["input_ids"]}

    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        return {"input_ids": tokenizer.build_inputs_with_special_tokens(content_ids)}

    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    if cls_id is not None and sep_id is not None:
        input_ids = [cls_id] + content_ids + [sep_id]
    elif bos_id is not None and eos_id is not None:
        input_ids = [bos_id] + content_ids + [eos_id]
    else:
        raise RuntimeError(
            "Tokenizer exposes neither prepare_for_model / "
            "build_inputs_with_special_tokens nor a recognizable "
            "cls/sep or bos/eos special-token pair; cannot safely "
            "add special tokens for this model."
        )

    expected = len(content_ids) + tokenizer.num_special_tokens_to_add(pair=False)

    if len(input_ids) != expected:
        raise RuntimeError(
            f"Special-token fallback produced {len(input_ids)} ids, "
            f"expected {expected}. This model's special-token layout "
            "does not match the assumed single [CLS]/.../[SEP] or "
            "[BOS]/.../[EOS] structure - extend add_special_tokens() "
            "for this tokenizer before using it here."
        )

    return {"input_ids": input_ids}


# ---------------------------------------------------------------------------
# Exact token-window construction (identical logic to the combined script,
# but takes tokenizer/max_seq_length explicitly instead of reading a GPU
# worker's global model)
# ---------------------------------------------------------------------------

def make_recovery_chunks(
    tokenizer,
    max_seq_length: int,
    text: str,
    overlap: int,
) -> list[tuple[list[int], int, int, int, int]]:
    """
    Tokenize the complete document without truncation and create only the
    windows after the first model window.

    Also tracks each chunk's character span in the original text
    (char_start, char_end), via the fast tokenizer's offset mapping, so a
    recovery-chunk hit at query time can be sliced directly out of the
    original document string instead of only reconstructible via
    (lossy) token decoding.

    Returns:
        [(input_ids, token_start, token_end, char_start, char_end), ...]
    """

    if max_seq_length is None:
        raise RuntimeError(
            "Model does not expose max_seq_length; cannot safely "
            "construct recovery windows."
        )

    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(
            "Character-offset tracking for recovery chunks requires a "
            "fast (Rust-backed) tokenizer that supports "
            f"return_offsets_mapping; {type(tokenizer).__name__} does "
            "not report itself as fast (tokenizer.is_fast is False)."
        )

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_window = max_seq_length - special_tokens

    if content_window <= 0:
        raise RuntimeError(
            f"Invalid content window: max_seq_length={max_seq_length}, "
            f"special_tokens={special_tokens}"
        )

    if overlap >= content_window:
        raise ValueError(
            f"overlap={overlap} must be smaller than "
            f"content_window={content_window}"
        )

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]  # list of (char_start, char_end) per token
    n_tokens = len(token_ids)

    # The original Stage A already processed this part.
    if n_tokens <= content_window:
        return []

    stride = content_window - overlap
    chunks = []
    start = content_window - overlap

    while start < n_tokens:
        end = min(start + content_window, n_tokens)
        content_ids = token_ids[start:end]
        content_offsets = offsets[start:end]
        char_start = content_offsets[0][0]
        char_end = content_offsets[-1][1]

        prepared = add_special_tokens(tokenizer, content_ids)
        chunks.append((prepared["input_ids"], start, end, char_start, char_end))

        if end >= n_tokens:
            break

        start += stride

    return chunks


# ---------------------------------------------------------------------------
# Partition processing
# ---------------------------------------------------------------------------

def process_partition_tokenize(
    partition_path: str,
    input_dir: str,
    existing_stageA_dir: str,
    tokenized_output_dir: str,
    overlap: int,
) -> dict[str, Any]:

    partition_path = Path(partition_path)
    input_dir = Path(input_dir)
    existing_stageA_dir = Path(existing_stageA_dir)
    tokenized_output_dir = Path(tokenized_output_dir)

    part_key = str(partition_path.resolve().relative_to(input_dir.resolve()))
    part_stem = part_key.replace(os.sep, "__").rsplit(".", 1)[0]

    existing_dir = existing_stageA_dir / part_stem
    existing_npz = existing_dir / "embeddings.npz"

    if not existing_npz.exists():
        return {
            "partition": part_key,
            "status": "missing_original_embeddings",
            "documents": 0,
            "documents_needing_recovery": 0,
            "recovery_chunks": 0,
        }

    out_dir = tokenized_output_dir / part_stem
    chunks_npz = out_dir / "chunks.npz"
    manifest_path = out_dir / "manifest_tokenize.json"

    # Safe restart: skip partitions already tokenized.
    if chunks_npz.exists() and manifest_path.exists():
        return {
            "partition": part_key,
            "status": "already_done",
            "documents": 0,
            "documents_needing_recovery": 0,
            "recovery_chunks": 0,
        }

    df = pd.read_parquet(partition_path)
    texts = df["text"].tolist()

    if "doc_id" in df.columns:
        doc_ids = df["doc_id"].astype(str).tolist()
    else:
        doc_ids = [f"{partition_path.stem}_{i}" for i in range(len(texts))]

    existing = np.load(existing_npz, allow_pickle=True)
    existing_doc_ids = [str(x) for x in existing["doc_ids"]]
    del existing

    if existing_doc_ids != doc_ids:
        raise RuntimeError(
            f"doc_id mismatch in {part_key}.\n"
            f"Existing embeddings: {len(existing_doc_ids)} docs\n"
            f"Input parquet:       {len(doc_ids)} docs"
        )

    all_input_ids: list[np.ndarray] = []
    all_doc_ids: list[str] = []
    all_chunk_ids: list[int] = []
    all_starts: list[int] = []
    all_ends: list[int] = []
    all_char_starts: list[int] = []
    all_char_ends: list[int] = []

    documents_needing_recovery = 0

    for doc_id, text in zip(doc_ids, texts):
        chunks = make_recovery_chunks(WORKER_TOKENIZER, WORKER_MAX_SEQ_LENGTH, text, overlap=overlap)

        if not chunks:
            continue

        documents_needing_recovery += 1

        for chunk_index, (input_ids, token_start, token_end, char_start, char_end) in enumerate(chunks, start=1):
            all_input_ids.append(np.asarray(input_ids, dtype=np.int32))
            all_doc_ids.append(doc_id)
            all_chunk_ids.append(chunk_index)
            all_starts.append(token_start)
            all_ends.append(token_end)
            all_char_starts.append(char_start)
            all_char_ends.append(char_end)

    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        chunks_npz,
        input_ids=np.asarray(all_input_ids, dtype=object),
        doc_ids=np.asarray(all_doc_ids, dtype=object),
        chunk_ids=np.asarray(all_chunk_ids, dtype=np.int32),
        token_starts=np.asarray(all_starts, dtype=np.int64),
        token_ends=np.asarray(all_ends, dtype=np.int64),
        char_starts=np.asarray(all_char_starts, dtype=np.int64),
        char_ends=np.asarray(all_char_ends, dtype=np.int64),
    )

    manifest = {
        "partition": part_key,
        "documents": len(doc_ids),
        "documents_needing_recovery": documents_needing_recovery,
        "recovery_chunks": len(all_doc_ids),
        "max_seq_length": int(WORKER_MAX_SEQ_LENGTH),
        "overlap": overlap,
        "status": "complete",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "partition": part_key,
        "status": "complete",
        "documents": len(doc_ids),
        "documents_needing_recovery": documents_needing_recovery,
        "recovery_chunks": len(all_doc_ids),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(...)

    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--existing-stageA-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    parser.add_argument("--num-workers", type=int, default=0)

    # NEW
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--num-nodes", type=int, default=1)

    parser.add_argument(
        "--multiprocessing-start-method",
        default=DEFAULT_MULTIPROCESSING_START_METHOD,
    )

    args = parser.parse_args()

    if not 0 <= args.node_id < args.num_nodes:
        raise ValueError(
            f"--node-id ({args.node_id}) must be in [0, {args.num_nodes})"
        )

    input_dir = Path(args.input_dir).resolve()
    existing_stageA_dir = Path(args.existing_stageA_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find ALL partitions.
    all_partitions = sorted(
        str(p) for p in input_dir.rglob("*.parquet")
    )

    if not all_partitions:
        raise RuntimeError(
            f"No parquet files found in {input_dir}"
        )

    # Give this node only its share.
    partitions = assign_partitions(
        all_partitions,
        args.node_id,
        args.num_nodes,
    )

    # Determine local worker count.
    if args.num_workers > 0:
        num_workers = args.num_workers
    else:
        try:
            num_workers = len(os.sched_getaffinity(0))
        except AttributeError:
            num_workers = os.cpu_count() or 1

    print(
        f"[tokenize] node={args.node_id}/{args.num_nodes} "
        f"all={len(all_partitions)} "
        f"assigned={len(partitions)} "
        f"num_workers={num_workers} "
        f"overlap={args.overlap} "
        f"model={args.embedding_model}",
        flush=True,
    )

    if not partitions:
        print(
            f"[tokenize] node {args.node_id} has no partitions.",
            flush=True,
        )
        return

    import multiprocessing as mp

    mp_context = mp.get_context(
        args.multiprocessing_start_method
    )

    executor = ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=init_tokenize_worker,
        initargs=(args.embedding_model,),
        mp_context=mp_context,
    )

    try:
        futures = {
            executor.submit(
                process_partition_tokenize,
                partition,
                str(input_dir),
                str(existing_stageA_dir),
                str(output_dir),
                args.overlap,
            ): partition
            for partition in partitions
        }

        completed = 0

        for future in as_completed(futures):
            result = future.result()
            completed += 1

            print(
                f"[tokenize] "
                f"node={args.node_id} "
                f"{completed}/{len(futures)} "
                f"{result}",
                flush=True,
            )

    finally:
        executor.shutdown(
            wait=True,
            cancel_futures=True,
        )


if __name__ == "__main__":
    main()