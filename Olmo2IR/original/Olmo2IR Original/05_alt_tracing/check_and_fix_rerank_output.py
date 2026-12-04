#!/usr/bin/env python
"""
Diagnose (and optionally fix) gaps between rerank_matched_docs.py's two
output files and its original input.

Memory-safe two-pass design:
  Pass 1 walks the input file once, extracting only doc_ids into a set.
         Peak memory is O(number of unique doc_ids), not O(number of
         records) - a 40GB JSONL costs ~25MB of RAM instead of ~150GB,
         because the full record dicts (and, for recovery hits, their
         whole-document `sentence` strings) are discarded as soon as the
         doc_id has been extracted.
  Pass 2 (only when --write-remainder is set) re-walks the input file
         and streams the small subset of records that need reprocessing
         to the remainder file, one at a time.

This is why the SLURM script can now request a single CPU with modest
memory: reading a 40GB file sequentially is I/O-bound, not CPU-bound,
and the working set no longer depends on the input size.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def doc_id_of(rec: dict) -> str:
    """Exact same formula cpu_segmenter_worker uses, so ids line up."""
    source_file = rec.get("source_file", "")
    vector_index = rec.get("vector_index")
    return f"{source_file}::{vector_index}"


def load_doc_id_counts(path: Path) -> Counter:
    counts: Counter = Counter()
    if not path.exists():
        return counts
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            doc_id = rec.get("doc_id")
            if doc_id:
                counts[doc_id] += 1
    return counts


def collect_expected_ids(input_file: Path) -> set[str]:
    """Pass 1: read only doc_ids from the input file.

    Each line's full record is discarded immediately after doc_id is
    extracted, so peak memory is bounded by the number of unique doc_ids,
    not by the size of the input file.
    """
    ids: set[str] = set()
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids.add(doc_id_of(rec))
    return ids


def write_remainder(
    input_file: Path, remainder_file: Path, needs_reprocessing: set[str]
) -> int:
    """Pass 2: re-read input, stream matching records to the remainder file."""
    remainder_file.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(input_file, "r", encoding="utf-8") as fin, \
         open(remainder_file, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if doc_id_of(rec) in needs_reprocessing:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
    return written


def dedupe_file(path: Path) -> tuple[int, int]:
    """Rewrite path keeping only the first line for each doc_id."""
    if not path.exists():
        return 0, 0

    seen: set[str] = set()
    kept = 0
    dropped = 0
    tmp = path.with_name(f".{path.name}.dedup_tmp")

    with open(path, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            doc_id = rec.get("doc_id")
            if doc_id in seen:
                dropped += 1
                continue
            seen.add(doc_id)
            fout.write(line if line.endswith("\n") else line + "\n")
            kept += 1

    tmp.replace(path)
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-file", required=True, type=Path,
                     help="The original rerank input (semantic_codebook_topk_matches_complete.jsonl).")
    ap.add_argument("--output-file", required=True, type=Path)
    ap.add_argument("--embeddings-file", type=Path, default=None)
    ap.add_argument("--remainder-file", type=Path, default=None,
                     help="Where to write records that need (re)processing. Default: "
                     "<output-file stem>_remainder.jsonl next to --output-file.")
    ap.add_argument("--write-remainder", action="store_true",
                     help="Actually write the remainder file. Without this flag, only reports.")
    ap.add_argument("--dedupe", action="store_true",
                     help="Rewrite output/embeddings files in place, dropping duplicate doc_id "
                     "lines (keeps the first occurrence of each).")
    args = ap.parse_args()

    output_file = args.output_file
    embeddings_file = args.embeddings_file or output_file.with_suffix(".embeddings.jsonl")
    remainder_file = args.remainder_file or output_file.with_name(output_file.stem + "_remainder.jsonl")

    print(f"[pass 1] scanning {args.input_file} for expected doc_ids "
          f"(discarding records as we go, memory stays small)...", flush=True)
    expected_ids = collect_expected_ids(args.input_file)
    print(f"[pass 1] collected {len(expected_ids):,} unique expected doc_id(s).", flush=True)

    print(f"[scan] reading {output_file.name}...", flush=True)
    meta_counts = load_doc_id_counts(output_file)
    print(f"[scan] reading {embeddings_file.name}...", flush=True)
    emb_counts = load_doc_id_counts(embeddings_file)

    meta_ids = set(meta_counts)
    emb_ids = set(emb_counts)

    missing_from_meta = expected_ids - meta_ids
    missing_from_emb = expected_ids - emb_ids
    extra_in_meta = meta_ids - expected_ids
    extra_in_emb = emb_ids - expected_ids
    dup_in_meta = {k: v for k, v in meta_counts.items() if v > 1}
    dup_in_emb = {k: v for k, v in emb_counts.items() if v > 1}

    print()
    print(f"Expected total (from input file):     {len(expected_ids):,}")
    print(f"{output_file.name}: {sum(meta_counts.values()):,} lines, {len(meta_ids):,} unique doc_id(s)")
    print(f"{embeddings_file.name}: {sum(emb_counts.values()):,} lines, {len(emb_ids):,} unique doc_id(s)")
    print()
    print(f"Missing from {output_file.name}:      {len(missing_from_meta):,}")
    print(f"Missing from {embeddings_file.name}:  {len(missing_from_emb):,}")
    print(f"Duplicated doc_id(s) in {output_file.name}:     {len(dup_in_meta):,}")
    print(f"Duplicated doc_id(s) in {embeddings_file.name}: {len(dup_in_emb):,}")
    if extra_in_meta:
        print(f"WARNING: {len(extra_in_meta):,} doc_id(s) in {output_file.name} don't match any input record")
    if extra_in_emb:
        print(f"WARNING: {len(extra_in_emb):,} doc_id(s) in {embeddings_file.name} don't match any input record")

    needs_reprocessing = missing_from_meta | missing_from_emb

    print()
    if needs_reprocessing:
        print(f"{len(needs_reprocessing):,} record(s) genuinely need (re)processing.")
        if args.write_remainder:
            print(f"[pass 2] streaming matching records to {remainder_file}...", flush=True)
            written = write_remainder(args.input_file, remainder_file, needs_reprocessing)
            print(f"[pass 2] wrote {written:,} record(s) to {remainder_file}")
            print()
            print("Feed this back in with the SAME --output-file/--embeddings-file:")
            print(f"  python rerank_matched_docs.py \\")
            print(f"      --input-file {remainder_file} \\")
            print(f"      --output-file {output_file} \\")
            print(f"      --embeddings-file {embeddings_file} \\")
            print(f"      ... (same --embedding-model/--top-k/etc as before)")
        else:
            print("Rerun with --write-remainder to actually produce that file.")
    else:
        print("Nothing missing - every expected doc_id is present in both output files.")

    if dup_in_meta or dup_in_emb:
        if args.dedupe:
            print()
            for path, dups in ((output_file, dup_in_meta), (embeddings_file, dup_in_emb)):
                if not dups:
                    continue
                kept, dropped = dedupe_file(path)
                print(f"Deduped {path.name}: kept {kept:,} line(s), dropped {dropped:,} duplicate line(s)")
        else:
            print()
            print(f"{len(dup_in_meta) + len(dup_in_emb):,} duplicated doc_id(s) total across both files - "
                  f"rerun with --dedupe to clean them up (keeps the first occurrence of each).")


if __name__ == "__main__":
    main()