import duckdb
import pandas as pd 

wiki_db_path = "../../TrainingCorpusExploration/wikiSubset.duckdb"
con = duckdb.connect(wiki_db_path, read_only=True)
con.execute("SET memory_limit='100GB';")
df = con.execute("SELECT COUNT(*) AS total_documents FROM wikiSubset").fetchdf()
con.close()
print("Total documents:", int(df['total_documents'][0]))

# sentence_embeddings DB (count sentences)
mainDB_path = "../../TrainingCorpusExploration/sentence_embeddings_merged.duckdb"
con2 = duckdb.connect(mainDB_path, read_only=True)
con2.execute("SET memory_limit='100GB';")
df2 = con2.execute("SELECT COUNT(*) AS total_sentences FROM sentence_embeddings_merged").fetchdf()
con2.close()
print("Total sentences:", int(df2['total_sentences'][0]))