#note: the first file was bugged: e.g. rank0 was not waiting for the other to finish

import duckdb
import os

DB_PATH = "../../TrainingCorpusExploration/wikiSubset.duckdb"
PARQUET_DIR = "topic_label_parquets"
PARQUET_GLOB = f"{PARQUET_DIR}/labels_rank*.parquet"


def main():
    if not os.path.exists(PARQUET_DIR):
        raise RuntimeError(f"Parquet directory not found: {PARQUET_DIR}")

    print("Connecting to DuckDB...")
    con = duckdb.connect(DB_PATH)

    print("Loading parquet files...")
    merged_count = con.execute(f"""
        SELECT COUNT(*) 
        FROM read_parquet('{PARQUET_GLOB}')
    """).fetchone()[0]

    if merged_count == 0:
        print("No rows found in parquet files — nothing to merge.")
        return

    print(f"Rows to merge: {merged_count}")

    print("Creating temporary updates table...")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE updates AS
        SELECT * FROM read_parquet('{PARQUET_GLOB}')
    """)

    print("Updating wikiSubset.topic_label...")
    con.execute("""
        UPDATE wikiSubset
        SET topic_label = updates.topic_label
        FROM updates
        WHERE wikiSubset.custom_id = updates.doc_id
    """)

    updated_rows = con.execute("""
        SELECT COUNT(*)
        FROM wikiSubset
        WHERE topic_label IS NOT NULL
    """).fetchone()[0]

    total_rows = con.execute("""
        SELECT COUNT(*)
        FROM wikiSubset
    """).fetchone()[0]

    print(f"Merge complete")
    print(f"Total labeled rows now: {updated_rows}")
    print(f"Total rows in wikiSubset: {total_rows}")

    con.close()


if __name__ == "__main__":
    main()
