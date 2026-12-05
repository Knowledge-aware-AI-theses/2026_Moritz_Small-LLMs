#!/usr/bin/env python
"""Build a sentence embedding index over a built OLMo2IR lexical index."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from olmo2ir.embedding_models import DEFAULT_EMBEDDING_MODEL, ensure_sentence_transformer_model
from olmo2ir.pipeline_utils import hash_embedding, write_json

WORKER_MODEL = None
WORKER_BATCH_SIZE = 1024
WORKER_DEVICE: str | None = None
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"


def duckdb_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def init_embedding_worker(
    embedding_model_path: str,
    batch_size: int,
    device_queue: Any | None = None,
    device: str | None = None,
) -> None:
    global WORKER_MODEL, WORKER_BATCH_SIZE, WORKER_DEVICE

    from sentence_transformers import SentenceTransformer

    WORKER_BATCH_SIZE = batch_size
    if device_queue is not None:
        WORKER_DEVICE = device_queue.get()
    else:
        WORKER_DEVICE = device
    model_kwargs = {}
    if WORKER_DEVICE:
        model_kwargs["device"] = WORKER_DEVICE
    WORKER_MODEL = SentenceTransformer(embedding_model_path, **model_kwargs)
    print(
        f"[semantic-index-worker] pid={os.getpid()} device={WORKER_DEVICE or 'sentence-transformers-default'}",
        flush=True,
    )


def encode_texts_in_worker(texts: list[str]) -> np.ndarray:
    if WORKER_MODEL is None:
        raise RuntimeError("Semantic-index embedding worker was not initialized.")
    return WORKER_MODEL.encode(
        texts,
        batch_size=WORKER_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)


def write_metadata_part(metadata_parts_dir: Path, part_index: int, rows: list[tuple[Any, ...]], vector_index: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    metadata_rows = []
    for offset, row in enumerate(rows):
        metadata_rows.append(
            {
                "vector_index": vector_index + offset,
                "sentence_id": row[0],
                "doc_id": row[1],
                "sentence_index": row[2],
                "char_start": row[3],
                "char_end": row[4],
                "sentence_text": row[5],
            }
        )
    table = pa.Table.from_pylist(metadata_rows)
    pq.write_table(table, metadata_parts_dir / f"part-{part_index:06d}.parquet", compression="zstd")


def clear_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def write_build_state(
    state_path: Path,
    signature: dict[str, Any],
    completed_rows: int,
    next_part_index: int,
    vector_dim: int,
    chunk_size: int,
) -> None:
    write_json(
        state_path,
        {
            "signature": signature,
            "completed_rows": completed_rows,
            "next_part_index": next_part_index,
            "vector_dim": vector_dim,
            "chunk_size": int(chunk_size),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-sentence embeddings for semantic retrieval.")
    parser.add_argument("--index", required=True, help="Index directory or explicit index.duckdb path.")
    parser.add_argument("--output-dir", help="Defaults to <index-dir>/semantic_sentence_index.")
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"SentenceTransformers model name/path. Defaults to {DEFAULT_EMBEDDING_MODEL}.",
    )
    parser.add_argument("--hash-dim", type=int, help="Use deterministic hashed vectors for smoke tests.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="SentenceTransformer encode batch size per worker/device.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        help=(
            "Number of sentence rows fetched and encoded per outer chunk. "
            "Defaults to batch_size * visible_device_count * 8."
        ),
    )
    parser.add_argument(
        "--device",
        action="append",
        help=(
            "SentenceTransformer device. Repeat or comma-separate for multi-GPU, "
            "for example --device cuda:0,cuda:1. Use 'auto' or omit to use all visible CUDA GPUs."
        ),
    )
    parser.add_argument("--duckdb-threads", type=int)
    parser.add_argument(
        "--multiprocessing-start-method",
        choices=("spawn", "forkserver", "fork"),
        default=DEFAULT_MULTIPROCESSING_START_METHOD,
        help="Start method for multi-GPU embedding workers. Defaults to spawn so CUDA is initialized inside workers.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Inspect an existing sentence_vectors.npy and resume from the first invalid or unwritten vector row.",
    )
    parser.add_argument(
        "--resume-scan-chunk-size",
        type=int,
        default=1_000_000,
        help="Number of existing vectors to scan at once when inferring a resume point.",
    )
    parser.add_argument("--force", action="store_true", help="Remove existing semantic-index artifacts before rebuilding.")
    parser.add_argument(
        "--order-by",
        choices=("none", "sentence_id"),
        default="none",
        help="Optional deterministic sentence ordering. 'sentence_id' can require a large DuckDB sort.",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive.")
    if args.chunk_size is not None and args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive when set.")
    if args.hash_dim is not None and args.hash_dim <= 0:
        raise SystemExit("--hash-dim must be positive when set.")
    if args.resume_scan_chunk_size <= 0:
        raise SystemExit("--resume-scan-chunk-size must be positive.")
    if args.force and args.resume:
        raise SystemExit("Use either --force or --resume, not both.")

    try:
        import duckdb
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("duckdb and pyarrow are required to build the semantic index.") from exc

    index_path = Path(args.index).expanduser().resolve()
    if index_path.is_dir():
        duckdb_path = index_path / "index.duckdb"
        index_dir = index_path
    else:
        duckdb_path = index_path
        index_dir = duckdb_path.parent
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = index_dir / "semantic_sentence_index"
    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(duckdb_path))
    if args.duckdb_threads:
        con.execute(f"PRAGMA threads={int(args.duckdb_threads)}")
    sentence_columns = set()
    for row in con.execute("PRAGMA table_info(sentences)").fetchall():
        sentence_columns.add(str(row[1]))
    if "sentence_id" not in sentence_columns or "doc_id" not in sentence_columns or "sentence_text" not in sentence_columns:
        raise SystemExit("The lexical index catalog must expose a sentences view with sentence_id, doc_id, and sentence_text.")

    sentence_count = int(con.execute("SELECT COUNT(*) FROM sentences").fetchone()[0])
    if sentence_count == 0:
        raise SystemExit("No sentences found in the lexical index catalog.")
    if "sentence_index" in sentence_columns:
        sentence_index_expr = "sentence_index"
    else:
        sentence_index_expr = "NULL AS sentence_index"
    if "char_start" in sentence_columns:
        char_start_expr = "char_start"
    else:
        char_start_expr = "NULL AS char_start"
    if "char_end" in sentence_columns:
        char_end_expr = "char_end"
    else:
        char_end_expr = "NULL AS char_end"

    started = time.perf_counter()
    model_preflight: dict[str, str] | None = None
    model: Any = None
    if args.hash_dim:
        vector_model = f"hash-dim-{args.hash_dim}"
    else:
        vector_model = args.embedding_model
    devices: list[str] = []
    if not args.hash_dim:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("Install sentence-transformers to use --embedding-model.") from exc

        requested_devices: list[str] = []
        auto_devices = not args.device
        for raw_value in args.device or []:
            for raw_item in raw_value.split(","):
                item = raw_item.strip()
                if not item:
                    continue
                if item.casefold() == "auto":
                    auto_devices = True
                    continue
                if item.isdigit():
                    requested_devices.append(f"cuda:{item}")
                else:
                    requested_devices.append(item)
        if requested_devices and auto_devices and args.device:
            raise SystemExit("Use either explicit --device values or --device auto, not both.")

        if auto_devices:
            try:
                import torch
            except ImportError:
                devices = []
            else:
                if torch.cuda.is_available():
                    devices = []
                    for index in range(torch.cuda.device_count()):
                        devices.append(f"cuda:{index}")
                else:
                    devices = []
        else:
            devices = requested_devices

        model_preflight = ensure_sentence_transformer_model(args.embedding_model)
        if len(devices) <= 1:
            model_kwargs = {}
            if devices:
                model_kwargs["device"] = devices[0]
            model = SentenceTransformer(model_preflight["path"], **model_kwargs)

    device_count_for_chunks = max(1, len(devices))
    chunk_size = args.chunk_size or args.batch_size * device_count_for_chunks * 8
    print(
        "[semantic-index] "
        f"sentences={sentence_count} batch_size={args.batch_size} chunk_size={chunk_size} "
        f"devices={devices or ['sentence-transformers-default']} duckdb_threads={args.duckdb_threads or 'default'} "
        f"order_by={args.order_by}",
        flush=True,
    )

    vectors_path = output_dir / "sentence_vectors.npy"
    metadata_path = output_dir / "sentence_vector_metadata.parquet"
    metadata_tmp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    metadata_parts_dir = output_dir / "sentence_vector_metadata_parts.tmp"
    state_path = output_dir / "semantic_index_build_state.tmp.json"

    if args.force:
        for path in (vectors_path, metadata_path, metadata_tmp, state_path):
            clear_path(path)
        clear_path(metadata_parts_dir)

    if state_path.exists():
        if not metadata_parts_dir.exists():
            raise SystemExit("Semantic-index build state exists, but metadata parts are missing. Use --force to rebuild.")
    elif args.resume:
        if not vectors_path.exists():
            raise SystemExit(f"Cannot resume: vector file not found at {vectors_path}.")
        for path in (metadata_path, metadata_tmp):
            clear_path(path)
        clear_path(metadata_parts_dir)
    elif metadata_path.exists() or vectors_path.exists() or metadata_parts_dir.exists():
        raise SystemExit(
            "Semantic index artifacts already exist. Use --force to rebuild, or --resume "
            "to inspect an existing sentence_vectors.npy prefix from an interrupted run."
        )
    else:
        clear_path(metadata_tmp)

    metadata_parts_dir.mkdir(parents=True, exist_ok=True)

    vector_store = None
    vector_dim = 0
    vector_index = 0
    part_index = 0
    query_offset = 0
    inferred_resume_from_count = None
    resume_scan_rows_checked = 0
    state_signature = {
        "duckdb": str(duckdb_path),
        "sentence_count": sentence_count,
        "vector_model": vector_model,
        "order_by": args.order_by,
        "normalized_embeddings": True,
    }
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("signature") != state_signature:
            raise SystemExit("Existing semantic-index build state does not match this run. Use --force to rebuild.")
        vector_index = int(state["completed_rows"])
        part_index = int(state["next_part_index"])
        query_offset = vector_index
        vector_dim = int(state["vector_dim"])
        if vector_index:
            vector_store = np.load(vectors_path, mmap_mode="r+")
            if vector_store.ndim != 2 or int(vector_store.shape[0]) != sentence_count or int(vector_store.shape[1]) != vector_dim:
                raise SystemExit("Existing vector file does not match the semantic-index build state.")
            print(f"[semantic-index] resuming from checkpoint row {vector_index}", flush=True)
    elif args.resume:
        vector_store = np.load(vectors_path, mmap_mode="r+")
        if vector_store.ndim != 2 or int(vector_store.shape[0]) != sentence_count:
            raise SystemExit(f"Existing vector file shape {vector_store.shape} does not match sentence count {sentence_count}.")
        vector_dim = int(vector_store.shape[1])
        resume_row = sentence_count
        for start_index in range(0, sentence_count, args.resume_scan_chunk_size):
            end_index = min(start_index + args.resume_scan_chunk_size, sentence_count)
            vectors = np.asarray(vector_store[start_index:end_index], dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1)
            invalid = np.where((~np.isfinite(norms)) | (norms < 0.5) | (norms > 1.5))[0]
            resume_scan_rows_checked += int(end_index - start_index)
            if len(invalid):
                resume_row = start_index + int(invalid[0])
                break
        inferred_resume_from_count = resume_row
        print(
            f"[semantic-index] inferred resume row {resume_row} after scanning {resume_scan_rows_checked} existing vectors",
            flush=True,
        )

    order_clause = ""
    if args.order_by == "sentence_id":
        order_clause = "\n        ORDER BY sentence_id"
    offset_clause = ""
    if query_offset:
        offset_clause = f"\n        OFFSET {query_offset}"
    result = con.execute(
        f"""
        SELECT
            sentence_id,
            doc_id,
            {sentence_index_expr},
            {char_start_expr},
            {char_end_expr},
            sentence_text
        FROM sentences{order_clause}{offset_clause}
        """
    )

    executor = None
    try:
        if model is None and model_preflight is not None and len(devices) > 1:
            print(
                f"[semantic-index] starting {len(devices)} embedding workers on {', '.join(devices)} "
                f"with {args.multiprocessing_start_method}",
                flush=True,
            )
            mp_context = mp.get_context(args.multiprocessing_start_method)
            device_queue = mp_context.Queue()
            for device in devices:
                device_queue.put(device)
            executor = ProcessPoolExecutor(
                max_workers=len(devices),
                initializer=init_embedding_worker,
                initargs=(model_preflight["path"], args.batch_size, device_queue, None),
                mp_context=mp_context,
            )

        while True:
            rows = result.fetchmany(chunk_size)
            if not rows:
                break
            texts = []
            for row in rows:
                texts.append(str(row[5]))
            embedding_start_index = vector_index
            if inferred_resume_from_count is not None and vector_index < inferred_resume_from_count:
                resume_count = min(inferred_resume_from_count - vector_index, len(rows))
                rows_to_write = rows[:resume_count]
                write_metadata_part(metadata_parts_dir, part_index, rows_to_write, vector_index)
                vector_index += resume_count
                part_index += 1
                if resume_count == len(rows):
                    write_build_state(state_path, state_signature, vector_index, part_index, vector_dim, chunk_size)
                    print(f"[semantic-index] restored metadata {vector_index}/{sentence_count}", flush=True)
                    continue
                rows = rows[resume_count:]
                texts = texts[resume_count:]
                embedding_start_index = vector_index

            if args.hash_dim:
                hashed_vectors = []
                for text in texts:
                    hashed_vectors.append(hash_embedding(text, args.hash_dim))
                vectors = np.vstack(hashed_vectors).astype(np.float32)
            elif executor is not None:
                shard_count = min(len(devices), len(texts))
                shard_size = (len(texts) + shard_count - 1) // shard_count
                futures = []
                for shard_start in range(0, len(texts), shard_size):
                    shard_texts = texts[shard_start : shard_start + shard_size]
                    futures.append(executor.submit(encode_texts_in_worker, shard_texts))
                shard_vectors = []
                for future in futures:
                    shard_vectors.append(future.result())
                vectors = np.vstack(shard_vectors).astype(np.float32)
            else:
                vectors = model.encode(
                    texts,
                    batch_size=args.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).astype(np.float32)
            if vector_store is None:
                vector_dim = int(vectors.shape[1])
                vector_store = np.lib.format.open_memmap(
                    vectors_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(sentence_count, vector_dim),
                )
            vector_store[embedding_start_index : embedding_start_index + len(rows)] = vectors
            vector_store.flush()
            # The order is the index contract: vector row N belongs to metadata row N.
            write_metadata_part(metadata_parts_dir, part_index, rows, embedding_start_index)
            vector_index = embedding_start_index + len(rows)
            part_index += 1
            write_build_state(state_path, state_signature, vector_index, part_index, vector_dim, chunk_size)
            print(f"[semantic-index] embedded {vector_index}/{sentence_count}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if vector_store is not None:
            vector_store.flush()

    if vector_index != sentence_count:
        raise SystemExit(f"Embedded {vector_index} rows, expected {sentence_count}.")
    part_paths = sorted(metadata_parts_dir.glob("part-*.parquet"))
    if not part_paths:
        raise SystemExit("No semantic metadata parts were written.")
    observed_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in part_paths)
    if observed_rows != sentence_count:
        raise SystemExit(f"Semantic metadata row count {observed_rows} does not match expected {sentence_count}.")
    if metadata_tmp.exists():
        metadata_tmp.unlink()
    writer = None
    try:
        for part_path in part_paths:
            parquet_file = pq.ParquetFile(part_path)
            for batch in parquet_file.iter_batches(batch_size=65_536):
                table = pa.Table.from_batches([batch])
                if writer is None:
                    writer = pq.ParquetWriter(metadata_tmp, table.schema, compression="zstd")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    metadata_tmp.replace(metadata_path)
    shutil.rmtree(metadata_parts_dir)
    if state_path.exists():
        state_path.unlink()

    manifest = {
        "index_version": "sentence-embedding-v1",
        "lexical_index": str(index_dir),
        "duckdb": str(duckdb_path),
        "output_dir": str(output_dir),
        "vectors": str(vectors_path),
        "metadata": str(metadata_path),
        "vector_count": sentence_count,
        "vector_dim": vector_dim,
        "vector_model": vector_model,
        "model_preflight": model_preflight,
        "devices": devices,
        "batch_size": int(args.batch_size),
        "chunk_size": int(chunk_size),
        "duckdb_threads": args.duckdb_threads,
        "inferred_resume_from_count": inferred_resume_from_count,
        "resume_scan_rows_checked": resume_scan_rows_checked,
        "order_by": args.order_by,
        "normalized_embeddings": True,
        "distance": "cosine",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    con.execute(
        "CREATE OR REPLACE TABLE semantic_index_metadata AS "
        f"SELECT * FROM read_json_auto({duckdb_string(str(output_dir / 'manifest.json'))})"
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW semantic_sentence_metadata AS
        SELECT * FROM read_parquet({duckdb_string(str(metadata_path))})
        """
    )
    con.close()
    print(f"Wrote {sentence_count} sentence vectors to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
