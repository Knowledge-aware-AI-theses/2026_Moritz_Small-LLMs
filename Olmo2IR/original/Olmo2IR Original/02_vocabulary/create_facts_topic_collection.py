#!/usr/bin/env python
"""Create a topic collection from crawl fact blocks."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from olmo2ir.pipeline_utils import jsonl_paths, read_jsonl, write_json, write_jsonl
from olmo2ir.topic_classifier import build_topic_classifier


def facts_texts(record: dict[str, Any]) -> list[str]:
    facts = record.get("facts")
    if isinstance(facts, str) and facts.strip():
        return [facts.strip()]
    if isinstance(facts, list):
        return [value.strip() for value in facts if isinstance(value, str) and value.strip()]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify crawl fact blocks into target topics.")
    parser.add_argument("--input", action="append", dest="inputs", help="Crawl JSONL path. Repeatable.")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "02_vocabulary" / "topicClassificationInputData"))
    parser.add_argument("--input-glob", default="*.jsonl")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "02_vocabulary" / "outputs" / "facts_topic_collection"),
    )
    parser.add_argument("--fasttext-model", help="Path to WebOrganizer fastText model.bin.")
    parser.add_argument("--keyword-topic-map", help="Small JSON keyword topic map for smoke tests.")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")

    paths = jsonl_paths(args.inputs, args.input_dir, args.input_glob)
    if not paths:
        raise SystemExit("No crawl JSONL files found.")

    classifier = build_topic_classifier(args.fasttext_model, args.keyword_topic_map)
    output_dir = Path(args.output_dir).expanduser().resolve()
    fact_rows = []
    topic_counts: Counter[str] = Counter()
    started_at = time.time()

    for path in paths:
        for row_index, record in read_jsonl(path):
            for fact_index, text in enumerate(facts_texts(record)):
                topics = classifier.predict(text, top_k=args.top_k, min_score=args.min_score)
                for topic in topics:
                    topic_counts[str(topic["label"])] += 1
                fact_rows.append(
                    {
                        "input_file": str(path),
                        "row_index": row_index,
                        "fact_index": fact_index,
                        "source_field": "facts",
                        "query_entity": record.get("query_entity"),
                        "parent_entity": record.get("parent_entity"),
                        "depth": record.get("depth"),
                        "text": text,
                        "topics": topics,
                    }
                )

    if not fact_rows:
        raise SystemExit("No non-empty facts fields found.")

    topic_rows = [
        {"topic": topic, "count": int(count)}
        for topic, count in sorted(topic_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    output_suffix = f"k{args.top_k}"
    facts_path = output_dir / f"topic_facts_{output_suffix}.jsonl"
    collection_path = output_dir / f"topic_collection_{output_suffix}.json"
    fact_count = write_jsonl(facts_path, fact_rows)
    write_json(
        collection_path,
        {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.time() - started_at, 3),
            "input_files": [str(path) for path in paths],
            "source_field": "facts",
            "fact_block_count": fact_count,
            "top_k": args.top_k,
            "min_score": args.min_score,
            "topics": topic_rows,
        },
    )
    print(f"Wrote {fact_count} topic fact rows to {facts_path} and {len(topic_rows)} topics to {collection_path}")


if __name__ == "__main__":
    main()
