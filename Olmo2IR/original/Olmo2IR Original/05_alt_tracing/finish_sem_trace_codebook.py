from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

import numpy as np
import pyarrow.parquet as pq
import torch

T = TypeVar("T")
R = TypeVar("R")


def trim_host_memory() -> None:
    """Release Python garbage where possible."""
    gc.collect()


def bounded_process_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    max_workers: int,
    window_multiplier: int = 4,
) -> Iterator[R]:
    items_iter = iter(items)
    window = max(1, max_workers * window_multiplier)
    in_flight: set = set()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:

        def _submit_next() -> None:
            try:
                item = next(items_iter)
            except StopIteration:
                return
            in_flight.add(executor.submit(fn, item))

        for _ in range(window):
            _submit_next()

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                yield fut.result()
                _submit_next()


def merge_worker_topk(
    worker_results: list[dict[str, Any]],
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score_blocks = []
    name_blocks = []
    row_blocks = []

    for wr in worker_results:
        scores = wr["top_scores"]
        part_local = wr["top_part_idx"]
        row_idx = wr["top_row_idx"]

        partition_names = list(wr["partition_names"])
        names = np.array(partition_names + [""], dtype=object)
        safe_local = np.where(part_local < 0, len(partition_names), part_local)

        score_blocks.append(scores)
        name_blocks.append(names[safe_local])
        row_blocks.append(row_idx)

    combined_scores = np.concatenate(score_blocks, axis=1)
    combined_names = np.concatenate(name_blocks, axis=1)
    combined_rows = np.concatenate(row_blocks, axis=1)

    order = np.argsort(-combined_scores, axis=1, kind="stable")[:, :top_k]

    final_scores = np.take_along_axis(combined_scores, order, axis=1)
    final_names = np.take_along_axis(combined_names, order, axis=1)
    final_rows = np.take_along_axis(combined_rows, order, axis=1)

    return (final_scores, final_names, final_rows)


def load_phase2_results(cache_dir: Path, top_k: int) -> list[dict[str, Any]]:
    final_files = sorted(cache_dir.glob("doc_scan_final_rank_*.pt"))

    if not final_files:
        raise SystemExit(f"No completed Phase-2 files found in {cache_dir}")

    results = []
    expected_num_queries = None

    for path in final_files:
        payload = torch.load(path, map_location="cpu")
        num_queries = int(payload["num_queries"])

        if expected_num_queries is None:
            expected_num_queries = num_queries
        elif num_queries != expected_num_queries:
            raise RuntimeError(f"{path}: num_queries={num_queries}, expected {expected_num_queries}")

        results.append({
            "rank": int(path.stem.rsplit("_", 1)[1]),
            "partition_names": list(payload["partition_names"]),
            "top_scores": (payload["top_scores"].numpy()),
            "top_part_idx": (payload["top_part_idx"].numpy()),
            "top_row_idx": (payload["top_row_idx"].numpy()),
        })
        del payload

    results.sort(key=lambda x: x["rank"])
    return results


def load_partition_with_recovery(stage_a_dir: Path, recovery_dir: Path | None, pname: str):
    primary_path = stage_a_dir / pname / "embeddings.npz"
    primary_npz = np.load(primary_path, allow_pickle=True)
    
    vecs = primary_npz["vectors"]
    doc_ids = list(primary_npz["doc_ids"])
    chunk_ids = [0] * len(doc_ids)
    
    if recovery_dir is not None:
        rec_path = recovery_dir / pname / "recovery_embeddings.npz"
        if rec_path.exists():
            rec_npz = np.load(rec_path, allow_pickle=True)
            vecs = np.concatenate([vecs, rec_npz["vectors"]], axis=0)
            doc_ids.extend(list(rec_npz["doc_ids"]))
            chunk_ids.extend(list(rec_npz["chunk_ids"]))
            
    return vecs, doc_ids, chunk_ids


def deduplicate_query_matches(matches: list[dict], top_k: int) -> list[dict]:
    seen_docs = set()
    unique_results = []

    for match in matches:
        doc_id = match["doc_id"]
        if doc_id in seen_docs:
            continue
            
        seen_docs.add(doc_id)
        match["rank"] = len(unique_results) + 1
        unique_results.append(match)

        if len(unique_results) == top_k:
            break

    return unique_results


def build_needed_matches(final_names: np.ndarray, final_rows: np.ndarray, search_k: int) -> dict[str, set[int]]:
    needed: dict[str, set[int]] = defaultdict(set)
    for q_idx in range(final_names.shape[0]):
        for ki in range(search_k):
            pname = final_names[q_idx, ki]
            row = int(final_rows[q_idx, ki])
            if pname == "" or row < 0:
                continue
            needed[pname].add(row)
    return dict(needed)


# Top-level worker function for metadata extraction (ProcessPoolExecutor picklable)
def _resolve_partition_item(
    args: tuple[Path, str, set[int]]
) -> dict[tuple[str, int], dict[str, Any]]:
    index_dir, pname, rows = args
    rows_list = sorted(rows)

    mapping_path = index_dir / pname / "mapping.parquet"
    documents_path = index_dir / pname / "documents.parquet"

    mapping_table = pq.read_table(mapping_path, columns=["doc_id"])

    # Staleness check
    if max(rows, default=-1) >= len(mapping_table):
        raise RuntimeError(
            f"{pname}: row index {max(rows)} matched but mapping.parquet only has {len(mapping_table)} rows."
        )

    # Inverted logic: slice ONLY the target matched rows directly via PyArrow .take()
    needed_mapping = mapping_table.take(rows_list)
    doc_ids = needed_mapping["doc_id"].to_pylist()

    if documents_path.exists():
        # New schema: load documents.parquet and extract text for unique needed doc_ids only
        unique_doc_ids = set(doc_ids)
        documents_table = pq.read_table(documents_path, columns=["doc_id", "text"])

        doc_id_to_text = {}
        for d_id, txt in zip(documents_table["doc_id"].to_pylist(), documents_table["text"].to_pylist()):
            if d_id in unique_doc_ids:
                doc_id_to_text[d_id] = txt
    else:
        # Old schema fallback
        mapping_full = pq.read_table(mapping_path, columns=["doc_id", "text"])
        doc_id_to_text = dict(zip(mapping_full["doc_id"].to_pylist(), mapping_full["text"].to_pylist()))

    out = {}
    for r, doc_id in zip(rows_list, doc_ids):
        sentence = doc_id_to_text.get(doc_id, "")
        out[(pname, r)] = {"doc_id": doc_id, "sentence": sentence}

    return out


def resolve_metadata(
    index_dir: Path,
    needed: dict[str, set[int]],
    reader_workers: int = 8,
) -> dict[tuple[str, int], dict[str, Any]]:
    total = len(needed)
    print(f"[finish] Need metadata from {total} distinct partitions.", flush=True)

    work_items = [(index_dir, pname, rows) for pname, rows in sorted(needed.items())]

    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    start_time = time.time()
    completed = 0
    log_every = max(1, total // 200)

    for partial in bounded_process_map(_resolve_partition_item, work_items, max_workers=reader_workers):
        lookup.update(partial)
        completed += 1
        if completed % log_every == 0 or completed == total:
            elapsed = time.time() - start_time
            rate = completed / elapsed if elapsed > 0 else 0.0
            remaining = (total - completed) / rate if rate > 0 else float("inf")
            print(
                f"[finish] Metadata {completed}/{total} partitions "
                f"({rate:.1f} p/s, ~{remaining / 60:.1f} min remaining)",
                flush=True,
            )
    return lookup


def collect_unique_matches(final_names: np.ndarray, final_rows: np.ndarray, search_k: int) -> list[tuple[str, int]]:
    unique = set()
    for q_idx in range(final_names.shape[0]):
        for ki in range(search_k):
            pname = final_names[q_idx, ki]
            row = int(final_rows[q_idx, ki])
            if pname == "" or row < 0:
                continue
            unique.add((pname, row))
    return sorted(unique)


# Top-level worker function for vector loading
def _load_vector_item(
    args: tuple[Path, Path | None, str, list[int]]
) -> tuple[str, list[tuple[int, np.ndarray]]]:
    stage_a_dir, recovery_dir, pname, rows = args
    vecs, _, _ = load_partition_with_recovery(stage_a_dir, recovery_dir, pname)
    return pname, [(row, vecs[row].copy()) for row in rows]


def write_match_vectors(
    output_file: Path,
    stage_a_dir: Path,
    recovery_dir: Path | None,
    unique_matches: list[tuple[str, int]],
    reader_workers: int = 8,
) -> None:
    if not unique_matches:
        np.savez(output_file, match_ids=np.array([], dtype=object), vectors=np.zeros((0, 0), dtype=np.float32))
        return

    by_partition: dict[str, list[int]] = defaultdict(list)
    for pname, row in unique_matches:
        by_partition[pname].append(row)

    first_pname = next(iter(by_partition))
    first_vecs, _, _ = load_partition_with_recovery(stage_a_dir, recovery_dir, first_pname)
    dim = first_vecs.shape[1]

    temporary_vectors = output_file.with_suffix(".vectors.tmp.npy")
    vectors_memmap = np.lib.format.open_memmap(temporary_vectors, mode="w+", dtype=np.float32, shape=(len(unique_matches), dim))

    row_to_output_index = {match: i for i, match in enumerate(unique_matches)}
    match_ids = np.empty(len(unique_matches), dtype=object)

    for i, (pname, row) in enumerate(unique_matches):
        match_ids[i] = f"{pname}::{row}"

    vector_work_items = [
        (stage_a_dir, recovery_dir, pname, rows)
        for pname, rows in sorted(by_partition.items())
    ]

    total = len(by_partition)
    start_time = time.time()
    completed = 0
    log_every = max(1, total // 200)

    for pname, row_vec_pairs in bounded_process_map(_load_vector_item, vector_work_items, max_workers=reader_workers):
        for row, vec in row_vec_pairs:
            output_idx = row_to_output_index[(pname, row)]
            vectors_memmap[output_idx] = vec
        completed += 1
        if completed % log_every == 0 or completed == total:
            elapsed = time.time() - start_time
            rate = completed / elapsed if elapsed > 0 else 0.0
            remaining = (total - completed) / rate if rate > 0 else float("inf")
            print(
                f"[finish] Vectors {completed}/{total} partitions "
                f"({rate:.1f} p/s, ~{remaining / 60:.1f} min remaining)",
                flush=True,
            )

    vectors_memmap.flush()
    del vectors_memmap

    np.savez(output_file, match_ids=match_ids, vectors=np.load(temporary_vectors, mmap_mode="r"))
    temporary_vectors.unlink()


def write_final_jsonl(
    output_file: Path,
    query_records: list[dict[str, Any]],
    final_scores: np.ndarray,
    final_names: np.ndarray,
    final_rows: np.ndarray,
    metadata: dict[tuple[str, int], dict[str, Any]],
    search_k: int,
    top_k: int,
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as handle:
        for q_idx, record in enumerate(query_records):
            raw_matches = []
            for ki in range(search_k):
                pname = final_names[q_idx, ki]
                row = int(final_rows[q_idx, ki])
                score = float(final_scores[q_idx, ki])

                if pname == "" or row < 0 or not np.isfinite(score):
                    continue

                meta = metadata.get((pname, row), {})
                raw_matches.append({
                    "match_id": f"{pname}::{row}",
                    "score": round(score, 6),
                    "partition": pname,
                    "row_index": row,
                    "sentence": meta.get("sentence", ""),
                    "doc_id": meta.get("doc_id", None),
                })

            matches = deduplicate_query_matches(raw_matches, top_k)

            row_out = dict(record)
            row_out["top_matches"] = matches
            row_out["top_matches_by_method"] = {"semantic_codebook": matches}

            handle.write(json.dumps(row_out, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Finish semantic codebook tracing from completed Phase-2 checkpoints.")
    parser.add_argument("--cache-dir", default="05_alt_tracing/outputs/cache")
    parser.add_argument("--representations-dir", default="05_tracing/outputs/semantic_representations")
    parser.add_argument("--index-dir", default="04_semantic_index/outputs")
    parser.add_argument("--stage-a-dir", required=True)
    parser.add_argument("--recovery-dir", default=None, help="Directory containing recovery_embeddings.npz per partition.")
    parser.add_argument("--output-file", default="05_alt_tracing/outputs/semantic_codebook_topk_matches.jsonl")
    parser.add_argument("--match-vectors-output-file", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--reader-workers", type=int, default=8)

    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).resolve()
    reps_dir = Path(args.representations_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    stage_a_dir = Path(args.stage_a_dir).resolve()
    recovery_dir = Path(args.recovery_dir).resolve() if args.recovery_dir else None

    output_file = Path(args.output_file).expanduser().resolve()
    vectors_output_file = Path(args.match_vectors_output_file).expanduser().resolve() if args.match_vectors_output_file else output_file.with_name(f"{output_file.stem}_vectors.npz")

    # Read checkpoint metadata to extract candidate pool depth
    sample_pt = next(cache_dir.glob("doc_scan_final_rank_*.pt"))
    checkpoint_payload = torch.load(sample_pt, map_location="cpu")
    search_k = checkpoint_payload.get("top_k", args.top_k)

    worker_results = load_phase2_results(cache_dir, search_k)
    (final_scores, final_names, final_rows) = merge_worker_topk(worker_results, search_k)
    del worker_results

    query_sent_path = reps_dir / "sentences.jsonl" if (reps_dir / "sentences.jsonl").exists() else reps_dir / "query_sentences.jsonl"
    query_records = [json.loads(line) for line in query_sent_path.open("r", encoding="utf-8") if line.strip()]

    needed = build_needed_matches(final_names, final_rows, search_k)
    metadata = resolve_metadata(index_dir, needed, reader_workers=args.reader_workers)

    print("[finish] Writing final JSONL...", flush=True)
    write_final_jsonl(output_file, query_records, final_scores, final_names, final_rows, metadata, search_k, args.top_k)

    print("[finish] Collecting unique matches for vector output...", flush=True)
    unique_matches = collect_unique_matches(final_names, final_rows, search_k)
    print(f"[finish] Writing vectors for {len(unique_matches)} unique matches...", flush=True)
    write_match_vectors(vectors_output_file, stage_a_dir, recovery_dir, unique_matches, reader_workers=args.reader_workers)
    print("[finish] Done.", flush=True)


if __name__ == "__main__":
    main()