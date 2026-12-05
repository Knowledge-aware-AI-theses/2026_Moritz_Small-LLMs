#!/usr/bin/env python
"""
Single-node multi-GPU sentence-level reranking script.
Decoupled CPU sentence segmentation pipeline to keep GPUs fully saturated.

Progress is reported by a monitor thread in the main process, reading two
shared counters populated by the workers:
  - consumed: input records the CPU segmenter pool has picked up off the
    input queue. Reaches 100% once the input file is exhausted, even if
    the GPU side is still churning through queued work.
  - written:  records the writer process has durably appended to the
    output file(s). This is the number that represents actual completion.
A gap between the two is expected whenever the GPU workers are the
bottleneck; a persistent gap where consumed is stuck means the input side
(or queue backpressure) is the limiter.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.multiprocessing as mp
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

PROGRESS_INTERVAL_S = 5.0


def load_spacy_nlp():
    import spacy

    nlp = spacy.blank("en")
    nlp.max_length = 10_000_000
    nlp.add_pipe("sentencizer")

    return nlp


def _count_lines(path: Path) -> int:
    """Fast newline count. Only used to size the progress bar; a couple of
    seconds on a multi-GB JSONL and negligible compared to the model load."""
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def cpu_segmenter_worker(
    input_queue: mp.Queue,
    gpu_queues: List[mp.Queue],
    num_gpus: int,
    processed_ids: set[str],
    consumed_counter: Any,
) -> None:
    """CPU Worker: Reads raw records, segments sentences via spaCy, routes to GPU queues."""
    nlp = load_spacy_nlp()

    while True:
        batch_data = input_queue.get()
        if batch_data is None:
            break

        with consumed_counter.get_lock():
            consumed_counter.value += 1

        line_idx, rec = batch_data
        source_file = rec.get("source_file", "")
        vector_index = rec.get("vector_index")
        rec["doc_id"] = f"{source_file}::{vector_index}"

        if rec["doc_id"] in processed_ids:
            continue

        query_text = rec.get("text", "").strip()
        q_sents = [query_text] if query_text else []

        doc_matches = rec.get("top_matches", [])
        doc_texts = [m.get("sentence", "") for m in doc_matches]

        parsed_docs = list(nlp.pipe(doc_texts, batch_size=64))

        d_sents = []
        d_meta = []

        for doc, meta in zip(parsed_docs, doc_matches):
            sents = [s.text.strip() for s in doc.sents if s.text.strip()]

            for s_idx, sent_text in enumerate(sents):
                d_sents.append(sent_text)
                d_meta.append({
                    "doc_match_id": meta.get("match_id", ""),
                    "partition": meta.get("partition", ""),
                    "sentence_index": s_idx,
                    "sentence_text": sent_text,
                })

        prepared_record = {
            "record": rec,
            "q_sents": q_sents,
            "d_sents": d_sents,
            "d_meta": d_meta,
        }

        target_gpu = line_idx % num_gpus
        gpu_queues[target_gpu].put(prepared_record)


def gpu_worker(
    gpu_id: int,
    gpu_queue: mp.Queue,
    write_queue: mp.Queue,
    embedding_model: str,
    top_k: int,
    record_batch_size: int,
    gpu_batch_size: int,
) -> None:
    """GPU Worker: Pure tensor operations without CPU segmentation bottlenecks."""
    try:
        device = f"cuda:{gpu_id}"
        model = SentenceTransformer(embedding_model, device=device)

        buffer: List[Dict[str, Any]] = []

        while True:
            item = gpu_queue.get()
            if item is None:
                break

            buffer.append(item)

            if len(buffer) >= record_batch_size:
                meta_recs, emb_recs = process_gpu_batch(buffer, model, top_k, gpu_batch_size)
                for m_rec, e_rec in zip(meta_recs, emb_recs):
                    write_queue.put((m_rec, e_rec))
                buffer.clear()

        if buffer:
            meta_recs, emb_recs = process_gpu_batch(buffer, model, top_k, gpu_batch_size)
            for m_rec, e_rec in zip(meta_recs, emb_recs):
                write_queue.put((m_rec, e_rec))

    except Exception:
        logging.exception("GPU %d worker failed", gpu_id)
        raise
    finally:
        write_queue.put(None)


def process_gpu_batch(
    batch: List[Dict[str, Any]],
    model: SentenceTransformer,
    top_k: int,
    gpu_batch_size: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    flat_q: List[str] = []
    flat_d: List[str] = []

    q_slices = []
    d_slices = []

    q_off, d_off = 0, 0

    for item in batch:
        qs = item["q_sents"]
        ds = item["d_sents"]

        flat_q.extend(qs)
        flat_d.extend(ds)

        q_slices.append(slice(q_off, q_off + len(qs)))
        d_slices.append(slice(d_off, d_off + len(ds)))

        q_off += len(qs)
        d_off += len(ds)

    if not flat_q or not flat_d:
        return [], []

    q_emb = model.encode(
        flat_q,
        convert_to_tensor=True,
        batch_size=gpu_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    d_emb = model.encode(
        flat_d,
        convert_to_tensor=True,
        batch_size=gpu_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    meta_out = []
    emb_out = []

    for item, q_sl, d_sl in zip(batch, q_slices, d_slices):
        rec = item["record"]
        query_text = item["q_sents"][0] if item["q_sents"] else ""

        q_sub = q_emb[q_sl]
        d_sub = d_emb[d_sl]
        d_meta = item["d_meta"]

        if q_sub.numel() == 0 or d_sub.numel() == 0:
            continue

        q_vec = q_sub.squeeze(0).tolist()

        sim_scores = torch.mm(q_sub, d_sub.T).squeeze(0)

        k = min(top_k, sim_scores.size(0))
        top_scores, top_indices = torch.topk(
            sim_scores,
            k=k,
        )

        top_sentences = []
        top_sentence_vectors = []

        for rank, (score, idx) in enumerate(
            zip(top_scores.tolist(), top_indices.tolist()),
            start=1,
        ):
            cand = d_meta[idx]
            cand_vec = d_sub[idx].tolist()

            top_sentences.append({
                "rank": rank,
                "score": float(score),
                "doc_match_id": cand["doc_match_id"],
                "partition": cand["partition"],
                "sentence_index": cand["sentence_index"],
                "matched_sentence": cand["sentence_text"],
            })

            top_sentence_vectors.append({
                "rank": rank,
                "doc_match_id": cand["doc_match_id"],
                "sentence_index": cand["sentence_index"],
                "matched_sentence_vector": cand_vec,
            })

        meta_out.append({
            "doc_id": rec["doc_id"],
            "source_file": rec.get("source_file"),
            "query_text": query_text,
            "top_sentences": top_sentences,
        })

        emb_out.append({
            "doc_id": rec["doc_id"],
            "query_text": query_text,
            "query_vector": q_vec,
            "top_sentence_vectors": top_sentence_vectors,
        })

    return meta_out, emb_out


def writer_process(
    output_file: Path,
    embeddings_file: Path,
    write_queue: mp.Queue,
    num_gpu_workers: int,
    written_counter: Any,
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    embeddings_file.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    buffer_count = 0

    with open(output_file, "a", encoding="utf-8") as meta_out, open(embeddings_file, "a", encoding="utf-8") as emb_out:
        while completed < num_gpu_workers:
            item = write_queue.get()
            if item is None:
                completed += 1
                continue
            meta_rec, emb_rec = item
            meta_out.write(json.dumps(meta_rec) + "\n")
            emb_out.write(json.dumps(emb_rec) + "\n")
            
            buffer_count += 1
            if buffer_count % 500 == 0:
                meta_out.flush()
                emb_out.flush()

            with written_counter.get_lock():
                written_counter.value += 1
                
        meta_out.flush()
        emb_out.flush()


def load_processed_ids(output_file: Path, embeddings_file: Path) -> set[str]:
    def read_ids(path: Path) -> set[str]:
        if not path.exists():
            return set()
        ids = set()
        with open(path, "r", encoding="utf-8") as infile:
            for line in infile:
                if line.strip():
                    rec = json.loads(line)
                    if "doc_id" in rec:
                        ids.add(rec["doc_id"])
        return ids

    return read_ids(output_file) & read_ids(embeddings_file)


def _progress_monitor_loop(
    total: int,
    consumed_counter: Any,
    written_counter: Any,
    stop_event: threading.Event,
    interval_s: float,
) -> None:
    start = time.monotonic()
    while not stop_event.is_set():
        stop_event.wait(interval_s)
        if stop_event.is_set():
            break

        with consumed_counter.get_lock():
            c = int(consumed_counter.value)
        with written_counter.get_lock():
            w = int(written_counter.value)

        elapsed = time.monotonic() - start
        rate = w / elapsed if elapsed > 0 else 0.0
        if rate > 0 and w < total:
            eta = (total - w) / rate
            eta_str = f"{eta:6.0f}s"
        else:
            eta_str = "  done"

        pct_consumed = (100.0 * c / total) if total else 0.0
        pct_written = (100.0 * w / total) if total else 0.0

        print(
            f"[progress] consumed {c:,}/{total:,} ({pct_consumed:5.1f}%) "
            f"| written {w:,}/{total:,} ({pct_written:5.1f}%) "
            f"| {rate:6.1f} rec/s | elapsed {elapsed:6.0f}s | ETA {eta_str}",
            flush=True,
        )

    # One last line at final state, so the log ends with a clean summary.
    with consumed_counter.get_lock():
        c = int(consumed_counter.value)
    with written_counter.get_lock():
        w = int(written_counter.value)
    elapsed = time.monotonic() - start
    rate = w / elapsed if elapsed > 0 else 0.0
    print(
        f"[progress] final: consumed {c:,}/{total:,} | written {w:,}/{total:,} "
        f"| {rate:6.1f} rec/s | elapsed {elapsed:6.0f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--embeddings-file", type=Path, default=None)
    parser.add_argument("--embedding-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--record-batch-size", type=int, default=256)
    parser.add_argument("--gpu-batch-size", type=int, default=4096)
    parser.add_argument("--cpu-processes", type=int, default=3, help="Number of CPU segmenter processes")
    parser.add_argument("--progress-interval", type=float, default=PROGRESS_INTERVAL_S,
                        help=f"Seconds between progress lines (default: {PROGRESS_INTERVAL_S}).")

    args = parser.parse_args()

    if args.embeddings_file is None:
        args.embeddings_file = args.output_file.with_suffix(".embeddings.jsonl")

    processed_ids = load_processed_ids(args.output_file, args.embeddings_file)
    if processed_ids:
        print(f"[resume] {len(processed_ids):,} doc_id(s) already present in both output files; will skip those.", flush=True)

    print(f"[scan] counting input lines in {args.input_file}", flush=True)
    total_input_lines = _count_lines(args.input_file)
    print(f"[scan] {total_input_lines:,} input line(s).", flush=True)

    num_gpus = torch.cuda.device_count()
    print(f"[setup] cuda device count: {num_gpus}", flush=True)

    mp.set_start_method("spawn", force=True)

    # Shared counters. Locks are needed because the CPU segmenter pool has
    # several processes each incrementing `consumed`; `written` only has
    # one writer, but the same pattern is applied for uniformity.
    consumed_counter = mp.Value('L', 0)
    written_counter = mp.Value('L', 0)

    input_queue = mp.Queue(maxsize=5000)
    gpu_queues = [mp.Queue(maxsize=1000) for _ in range(num_gpus)]
    write_queue = mp.Queue(maxsize=10000)

    # Start progress monitor thread in the main process.
    stop_event = threading.Event()
    monitor = threading.Thread(
        target=_progress_monitor_loop,
        args=(total_input_lines, consumed_counter, written_counter, stop_event, args.progress_interval),
        daemon=True,
    )
    monitor.start()

    # 1. Start Writer
    writer = mp.Process(
        target=writer_process,
        args=(args.output_file, args.embeddings_file, write_queue, num_gpus, written_counter),
    )
    writer.start()

    # 2. Start GPU Workers
    gpu_workers = []
    for g_id in range(num_gpus):
        p = mp.Process(
            target=gpu_worker,
            args=(g_id, gpu_queues[g_id], write_queue, args.embedding_model, args.top_k,
                  args.record_batch_size, args.gpu_batch_size),
        )
        p.start()
        gpu_workers.append(p)

    # 3. Start CPU Segmenter Pool
    cpu_workers = []
    for _ in range(args.cpu_processes):
        p = mp.Process(
            target=cpu_segmenter_worker,
            args=(input_queue, gpu_queues, num_gpus, processed_ids, consumed_counter),
        )
        p.start()
        cpu_workers.append(p)

    # 4. Stream Input File into Input Queue
    with open(args.input_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                input_queue.put((idx, json.loads(line)))

    # Shutdown CPU Workers
    for _ in range(args.cpu_processes):
        input_queue.put(None)

    for p in cpu_workers:
        p.join()

    for q in gpu_queues:
        q.put(None)

    for p in gpu_workers:
        p.join()

    writer.join()

    # Stop monitor and let it print its final line.
    stop_event.set()
    monitor.join(timeout=10.0)


if __name__ == "__main__":
    main()