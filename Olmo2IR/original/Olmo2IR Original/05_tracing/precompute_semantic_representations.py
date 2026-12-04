#!/usr/bin/env python3
"""Precompute semantic query vectors for raw generated sentences."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

TRACING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRACING_DIR.parent
for path in (PROJECT_ROOT, TRACING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

from olmo2ir.embedding_models import DEFAULT_EMBEDDING_MODEL, ensure_sentence_transformer_model
from tracing_common import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    TRACE_VERSION,
    discover_input_paths,
    load_query_sentences,
    query_context,
    write_json,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute semantic query vectors.")
    parser.add_argument("--facts", action="append", dest="inputs", help="Raw fact JSONL file or directory.")
    parser.add_argument("--input", action="append", dest="inputs", help="Raw fact JSONL file or directory.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--input-glob", default="*.jsonl")
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"SentenceTransformers model name/path. Defaults to {DEFAULT_EMBEDDING_MODEL}.",
    )
    parser.add_argument("--hash-dim", type=int, help="Use deterministic hashed vectors for smoke tests.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "semantic_representations"),
        help="Directory for semantic representation outputs.",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", help="SentenceTransformer device, for example cuda:0.")
    parser.add_argument("--limit-sentences", type=int)
    args = parser.parse_args()

    started = time.perf_counter()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive.")
    if args.hash_dim is not None and args.hash_dim <= 0:
        raise SystemExit("--hash-dim must be positive when set.")
    if args.limit_sentences is not None and args.limit_sentences <= 0:
        raise SystemExit("--limit-sentences must be positive when set.")

    input_paths = discover_input_paths(args.inputs, args.input_dir, args.input_glob)
    if not input_paths:
        raise SystemExit("No input JSONL files found.")
    query_rows, input_stats = load_query_sentences(input_paths, args.limit_sentences)
    if not query_rows:
        raise SystemExit("No raw sentences found in the selected inputs.")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("pyarrow is required to write semantic query metadata.") from exc

    model_preflight = None
    if args.hash_dim:
        from olmo2ir.pipeline_utils import hash_embedding

        query_vectors = np.vstack(
            [hash_embedding(row["query_text"], args.hash_dim) for row in query_rows]
        ).astype(np.float32)
        vector_model = f"hash-dim-{args.hash_dim}"
    else:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("Install sentence-transformers to precompute semantic query vectors.") from exc
        model_preflight = ensure_sentence_transformer_model(args.embedding_model)
        model_kwargs = {"device": args.device} if args.device else {}
        model = SentenceTransformer(model_preflight["path"], **model_kwargs)
        query_vectors = model.encode(
            [row["query_text"] for row in query_rows],
            batch_size=args.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        vector_model = args.embedding_model

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    query_sentence_path = output_dir / "query_sentences.jsonl"
    vector_path = output_dir / "query_vectors.npy"
    vector_metadata_path = output_dir / "query_vector_metadata.parquet"

    np.save(vector_path, query_vectors)
    write_jsonl(
        query_sentence_path,
        ({**row, "vector_index": index} for index, row in enumerate(query_rows)),
    )

    vector_metadata_rows = [
        {
            **query_context(row),
            "vector_index": index,
        }
        for index, row in enumerate(query_rows)
    ]
    tmp_vector_metadata_path = vector_metadata_path.with_suffix(vector_metadata_path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(vector_metadata_rows), tmp_vector_metadata_path, compression="zstd")
    tmp_vector_metadata_path.replace(vector_metadata_path)

    write_json(
        output_dir / "manifest.json",
        {
            "trace_version": TRACE_VERSION,
            "artifact": "semantic_representations",
            "representation_scope": "query_only",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "input_files": [str(path) for path in input_paths],
            "input_stats": input_stats,
            "vector_model": vector_model,
            "vector_dim": int(query_vectors.shape[1]),
            "vector_count": int(query_vectors.shape[0]),
            "normalized_embeddings": True,
            "model_preflight": model_preflight,
            "outputs": {
                "query_sentences": str(query_sentence_path),
                "query_vectors": str(vector_path),
                "query_vector_metadata": str(vector_metadata_path),
            },
        },
    )
    print(f"Wrote {len(query_rows)} semantic query vectors to {vector_path}", flush=True)


if __name__ == "__main__":
    main()
