import os
import duckdb

inDir = "embedding_dbs"
mainDB = "sentence_embeddings_merged.duckdb"

con = duckdb.connect(mainDB)

con.execute("SET threads=1")  
con.execute("SET preserve_insertion_order=false")

# Create the merged table once
con.execute("""
    CREATE TABLE IF NOT EXISTS sentence_embeddings_merged (
        doc_id BIGINT,
        sentence_id INTEGER,
        sentence_text TEXT,
        embedding DOUBLE[],
        UNIQUE(doc_id, sentence_id)
    )
""")

chunk_size = 50000

for rank in range(8):
    miniDB = os.path.join(inDir, f"sentence_embeddings_{rank}.duckdb")
    
    con.execute(f"ATTACH DATABASE '{miniDB}' AS mini_{rank}")
    
    '''con.execute(f"""
        INSERT OR IGNORE INTO sentence_embeddings_merged
        SELECT * FROM mini_{rank}.sentence_embeddings
    """)'''

    total = con.execute(
        f"SELECT COUNT(*) FROM mini_{rank}.sentence_embeddings"
    ).fetchone()[0]

    already = con.execute(f"""
        SELECT COUNT(*)
        FROM mini_{rank}.sentence_embeddings AS m
        JOIN sentence_embeddings_merged AS t USING(doc_id, sentence_id)
    """).fetchone()[0]
    print(f"[merge] rank={rank} total_in_mini={total} already_merged={already}")

    if already >= total:
        print(f"[merge] rank={rank} already fully merged, skipping")
        con.execute(f"DETACH DATABASE mini_{rank}")
        continue

    offset = 0
    while offset < total:
        con.execute(f"""
            INSERT OR IGNORE INTO sentence_embeddings_merged
            SELECT * FROM mini_{rank}.sentence_embeddings
            LIMIT {chunk_size} OFFSET {offset}
        """)
        offset += chunk_size
    
    con.execute(f"DETACH DATABASE mini_{rank}")

con.close()
