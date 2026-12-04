import duckdb

con = duckdb.connect("sentence_embeddings_merged.duckdb")

con.execute("""
    EXPORT DATABASE 'sentence_embeddings_merged_parquet_export' (FORMAT PARQUET);
""")

con.close()