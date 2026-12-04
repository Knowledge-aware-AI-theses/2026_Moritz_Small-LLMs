import duckdb
import pandas as pd

con = duckdb.connect("embedding_dbs/sentence_embeddings_0.duckdb")

docCount = con.execute("SELECT COUNT(*) FROM sentence_embeddings WHERE doc_id IS NOT NULL")

print("Documents with non-null doc_id:", docCount.fetchone()[0])

someDocs = con.execute("SELECT DISTINCT doc_id FROM sentence_embeddings LIMIT 10").fetchdf()
print("Some distinct doc_ids:")
print(someDocs)

res = con.execute("SELECT MAX(doc_id) FROM sentence_embeddings").fetchone()

print("MAX doc_id:", res[0])

count = con.execute("SELECT COUNT(*) FROM sentence_embeddings").fetchone()

print("Total rows:", count[0])

someRows = con.execute("SELECT * FROM sentence_embeddings LIMIT 5").fetchdf()
print("Some rows:")
print(someRows)

con.close()

con = duckdb.connect("wikiSubset.duckdb")

someIDs = con.execute("SELECT custom_id FROM wikiSubset LIMIT 5;")
print("Some custom_ids from wikiSubset:")
print(someIDs.fetchdf())

nullIDs = con.execute("SELECT custom_id FROM wikiSubset ORDER BY RANDOM() LIMIT 5;")
print("Some random custom_ids from wikiSubset:")
print(nullIDs.fetchdf())

df = con.execute("PRAGMA table_info('wikiSubset')").fetchdf()

print(df)

con.close()