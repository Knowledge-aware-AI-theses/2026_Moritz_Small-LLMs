import duckdb
import json
import pandas as pd

con = duckdb.connect("../../TrainingCorpusExploration/wikiSubset.duckdb")

df = con.execute("""
    SELECT topic_label, COUNT(*) AS count
    FROM wikiSubset
    WHERE topic_label IS NOT NULL
    GROUP BY topic_label
    ORDER BY topic_label
""").fetchdf()

con.close()

counts = dict(zip(df["topic_label"], df["count"]))

with open("category_counts.json", "w") as f:
    json.dump(counts, f, indent=4)
