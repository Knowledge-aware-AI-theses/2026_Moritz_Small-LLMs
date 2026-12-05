#!/usr/bin/env python
"""Embed produced input sentences once so later stages can reuse them."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from olmo2ir.embedding_models import DEFAULT_EMBEDDING_MODEL, ensure_sentence_transformer_model
from olmo2ir.pipeline_utils import fact_texts, hash_embedding, jsonl_paths, read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reusable embeddings for produced input sentences.")
    parser.add_argument("--input", action="append", dest="inputs", help="Fact JSONL path. Repeatable.")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "02_vocabulary" / "inputData"))
    parser.add_argument("--input-glob", default="*.jsonl")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "02_vocabulary" / "outputs" / "sentence_embeddings"))
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"SentenceTransformers model name/path. Defaults to {DEFAULT_EMBEDDING_MODEL}.",
    )
    parser.add_argument("--hash-dim", type=int, help="Use deterministic hashed vectors for smoke tests.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", action="append", help="SentenceTransformer device. Repeat or comma-separate for multi-process encoding.")
    args = parser.parse_args()

    paths = jsonl_paths(args.inputs, args.input_dir, args.input_glob)
    if not paths:
        raise SystemExit("No fact JSONL files found.")

    #sentences: list[str] = []
    #for path in paths:
    #    for _, record in read_jsonl(path):
    #        for _, text in fact_texts(record, include_tuples=False):
    #            sentences.append(text)
    #if not sentences:
    #    raise SystemExit("No produced sentences found.")
    sentence_records = []

    for path in paths:
        for _, record in read_jsonl(path):
            for _, text in fact_texts(record, include_tuples=False):
                sentence_records.append({
                    "text": text,
                    "source_file": str(path),
                })

    sentences = [record["text"] for record in sentence_records]

    if not sentences:
        raise SystemExit("No produced sentences found.")

    started_at = time.time()
    devices = [
        item.strip()
        for value in (args.device or [])
        for item in value.split(",")
        if item.strip()
    ]
    if args.hash_dim:
        vectors = np.vstack([hash_embedding(text, args.hash_dim) for text in sentences]).astype(np.float32)
        vector_model = f"hash-dim-{args.hash_dim}"
        model_preflight = None
    else:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SystemExit("Install sentence-transformers to use --embedding-model.") from exc
        model_preflight = ensure_sentence_transformer_model(args.embedding_model)
        model_load_path = model_preflight["path"]
        model = SentenceTransformer(model_load_path, **({"device": devices[0]} if len(devices) == 1 else {}))
        if len(devices) > 1:
            pool = model.start_multi_process_pool(target_devices=devices)
            try:
                vectors = model.encode_multi_process(
                    sentences,
                    pool,
                    batch_size=args.batch_size,
                    normalize_embeddings=True,
                ).astype(np.float32)
            finally:
                model.stop_multi_process_pool(pool)
        else:
            vectors = model.encode(
                sentences,
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)
        vector_model = args.embedding_model

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "sentence_embeddings.npz", vectors=vectors)
    write_jsonl(
        output_dir / "sentences.jsonl",
        (
            {
                "vector_index": index,
                "text": record["text"],
                "source_file": record["source_file"],
            }
            for index, record in enumerate(sentence_records)
        ),
    )
    write_json(
        output_dir / "manifest.json",
        {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.time() - started_at, 3),
            "input_files": [str(path) for path in paths],
            "vector_count": int(vectors.shape[0]),
            "vector_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
            "vector_model": vector_model,
            "model_preflight": model_preflight,
            "devices": devices,
        },
    )
    print(f"Wrote {len(sentences)} reusable sentence embeddings to {output_dir}")


if __name__ == "__main__":
    main()
