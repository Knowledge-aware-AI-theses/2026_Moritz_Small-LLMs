import io
import gzip
import json
import argparse
from pathlib import Path
import pyarrow.parquet as pq

try:
    import zstandard as zstd
except ImportError:
    zstd = None


def open_shard(path: Path):
    """Utility function to stream compressed raw shards (matches pipeline logic)."""
    if path.name.endswith((".zst", ".zstd")):
        if zstd is None:
            raise ImportError("Install `zstandard` to process .zst/.zstd files.")
        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8")
    else:
        return gzip.open(path, "rt", encoding="utf-8")


def compute_filter_stats(
    input_dir: Path, 
    output_dir: Path = None, 
    export_discarded_path: Path = None,
    total_kept_override: int = None
):
    kept_ids = set()

    # Step 1: Read kept IDs or use fast override count
    if total_kept_override is not None:
        if export_discarded_path:
            raise ValueError(
                "Cannot use --export-discarded alongside --total-kept override. "
                "Step 1 must load actual doc_ids to perform membership lookups."
            )
        print(f"Step 1: Skipped Parquet scanning (using provided override: {total_kept_override:,} kept docs)\n")
        total_kept_count = total_kept_override
    else:
        if not output_dir:
            raise ValueError("--output-dir is required when --total-kept is not provided.")
            
        print("Step 1: Reading kept document IDs from output Parquet files...")
        parquet_files = list(output_dir.rglob("*.parquet"))
        
        for idx, pfile in enumerate(parquet_files, 1):
            if pfile.name.endswith(".tmp.parquet"):
                continue  # Ignore lingering temporary files
            
            table = pq.read_table(pfile, columns=["doc_id"])
            kept_ids.update(table["doc_id"].to_pylist())
            
            if idx % 500 == 0 or idx == len(parquet_files):
                print(f"  Processed {idx}/{len(parquet_files)} parquet files...")

        total_kept_count = len(kept_ids)
        print(f"--> Total kept documents found in Parquet output: {total_kept_count:,}\n")

    # Step 2: Scan raw input shards
    print("Step 2: Scanning raw input shards to identify discarded documents...")
    
    shard_extensions = (".json.gz", ".jsonl.gz", ".json.zst", ".jsonl.zst", ".json.zstd", ".jsonl.zstd")
    data_root = input_dir / "data" if (input_dir / "data").is_dir() else input_dir
    input_shards = [p for p in data_root.rglob("*") if p.is_file() and p.name.endswith(shard_extensions)]

    total_input_docs = 0
    discarded_count = 0
    
    export_fh = None
    if export_discarded_path:
        export_discarded_path.parent.mkdir(parents=True, exist_ok=True)
        export_fh = open(export_discarded_path, "w", encoding="utf-8")

    try:
        for idx, shard in enumerate(input_shards, 1):
            with open_shard(shard) as f:
                for line in f:
                    if not line.strip():
                        continue
                    total_input_docs += 1

                    # If kept_ids is available, evaluate exact ID membership
                    if kept_ids:
                        doc = json.loads(line)
                        doc_id = doc.get("id") or doc.get("doc_id")

                        if doc_id not in kept_ids:
                            discarded_count += 1
                            if export_fh:
                                export_fh.write(json.dumps({"doc_id": doc_id, "shard": str(shard)}) + "\n")

            if idx % 50 == 0 or idx == len(input_shards):
                print(f"  Scanned {idx}/{len(input_shards)} input shards...")
                
    finally:
        if export_fh:
            export_fh.close()

    # Calculate discarded count directly if Step 1 Parquet set was bypassed
    if not kept_ids and total_kept_override is not None:
        discarded_count = total_input_docs - total_kept_count

    print("\n" + "=" * 45)
    print(" FILTERING SUMMARY STATS ")
    print("=" * 45)
    print(f"Total Input Documents:     {total_input_docs:>12,}")
    print(f"Total Kept Documents:      {total_kept_count:>12,} ({total_kept_count/total_input_docs:.2%})")
    print(f"Total Discarded Documents: {discarded_count:>12,} ({discarded_count/total_input_docs:.2%})")
    print("=" * 45)
    
    if export_discarded_path:
        print(f"Discarded document IDs saved to: {export_discarded_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate kept vs discarded filtering statistics.")
    parser.add_argument("--input-dir", required=True, help="Path to raw dataset shards root (OLMO2IR_DATA_ROOT)")
    parser.add_argument("--output-dir", required=False, default=None, help="Path to processed output dir (OLMO2IR_LEXICAL_SUBCORPUS_DIR)")
    parser.add_argument("--export-discarded", type=str, default=None, help="Optional output JSONL file path to save discarded document IDs")
    parser.add_argument("--total-kept", type=int, default=None, help="Bypass Step 1 Parquet scan by supplying known kept count (e.g. 14136503)")

    args = parser.parse_args()
    
    compute_filter_stats(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        export_discarded_path=Path(args.export_discarded) if args.export_discarded else None,
        total_kept_override=args.total_kept
    )