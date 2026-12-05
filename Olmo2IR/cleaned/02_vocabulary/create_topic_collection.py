#!/usr/bin/env python
"""Create a fact-derived topic collection from produced sentences."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from olmo2ir.pipeline_utils import fact_texts, jsonl_paths, read_jsonl, write_json, write_jsonl
from olmo2ir.topic_classifier import build_topic_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify produced sentences into target topics.")
    parser.add_argument("--input", action="append", dest="inputs", help="Fact JSONL path. Repeatable.")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "02_vocabulary" / "inputData"))
    parser.add_argument("--input-glob", default="*.jsonl")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "02_vocabulary" / "outputs"))
    parser.add_argument("--fasttext-model", help="Path to WebOrganizer fastText model.bin.")
    parser.add_argument("--keyword-topic-map", help="Small JSON keyword topic map for smoke tests.")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()

    paths = jsonl_paths(args.inputs, args.input_dir, args.input_glob)
    if not paths:
        raise SystemExit("No fact JSONL files found.")

    classifier = build_topic_classifier(args.fasttext_model, args.keyword_topic_map)
    output_dir = Path(args.output_dir).expanduser().resolve()
    sentence_rows = []
    topic_counts: Counter[str] = Counter()
    started_at = time.time()

    for path in paths:
        for row_index, record in read_jsonl(path):
            for text_index, (source_field, text) in enumerate(fact_texts(record)):
                topics = classifier.predict(text, top_k=args.top_k, min_score=args.min_score)
                for topic in topics:
                    topic_counts[str(topic["label"])] += 1
                sentence_rows.append(
                    {
                        "input_file": str(path),
                        "row_index": row_index,
                        "text_index": text_index,
                        "source_field": source_field,
                        "text": text,
                        "topics": topics,
                    }
                )

    topic_rows = [
        {"topic": topic, "count": int(count)}
        for topic, count in sorted(topic_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    sentence_count = write_jsonl(output_dir / "topic_sentences.jsonl", sentence_rows)
    write_json(
        output_dir / "topic_collection.json",
        {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.time() - started_at, 3),
            "input_files": [str(path) for path in paths],
            "sentence_count": sentence_count,
            "top_k": args.top_k,
            "min_score": args.min_score,
            "topics": topic_rows,
        },
    )
    print(f"Wrote {sentence_count} topic sentence rows and {len(topic_rows)} topics to {output_dir}")


if __name__ == "__main__":
    main()
