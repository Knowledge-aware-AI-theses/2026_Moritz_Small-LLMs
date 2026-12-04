import duckdb
import pandas as pd
import json
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

rows = []
with open("promptsWithClosestSentence.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))
df = pd.DataFrame(rows)

embeddingRows = []
with open("promptsWithEmbeddings.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        embeddingRows.append(json.loads(line))
dfWithEmbeddings = pd.DataFrame(embeddingRows)

merge_keys = ["promptTemplate", "entity", "category", "popularity", "response", "model"]

df = dfWithEmbeddings.merge(df, on=merge_keys, how="inner")

rows = df.to_dict(orient="records")

mainDB = "sentence_embeddings_merged.duckdb"
duck = duckdb.connect(mainDB, read_only=True)
duck.execute("SET memory_limit='400GB';")

#note: those are actually similarities, since I use duckdb for this
def compute_distances_duckdb(row):
    sentences = row["closest_sentences"]
    embeddings = row["embeddings"]

    dists = []

    for emb, sent in zip(embeddings, sentences):
        embVec = np.asarray(emb, dtype=np.float32)
        result = duck.execute(
            """
            SELECT list_cosine_similarity(embedding, ?) 
            FROM sentence_embeddings_merged
            WHERE sentence_text = ?
            """,
            [embVec, sent]
        ).fetchone()

        dists.append(result[0] if result is not None else None)

    return dists

all_distances = []

for row in tqdm(rows):
    all_distances.append(compute_distances_duckdb(row))

df["distances"] = all_distances

with open("promptsWithEmbeddingsAndDistances.jsonl","w") as f:
    for _, row in df.iterrows():
        f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
