import json
import duckdb
import numpy as np
import os
import pickle
from annoy import AnnoyIndex
from tqdm import tqdm
import pandas as pd


annoy_dir = "../../TrainingCorpusExploration/annoy_shards"
mainDB = "../../TrainingCorpusExploration/sentence_embeddings_merged.duckdb"


shard_ids = sorted([
    int(f.split("_")[1].split(".")[0])
    for f in os.listdir(annoy_dir)
    if f.startswith("embeddings_") and f.endswith(".ann")
])

print("Found shards:", shard_ids)

rows = []
with open("responsesWithEmbeddings.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))

annoyFiles = []
idMaps = []

for sid in shard_ids:
    print(f"Loading shard {sid}...")
    ann = AnnoyIndex(768, "angular")
    ann.load(os.path.join(annoy_dir, f"embeddings_{sid}.ann"))
    annoyFiles.append(ann)

    with open(
        os.path.join(annoy_dir, f"id_map_{sid}.pkl"),
        "rb"
    ) as f:
        id_map = pickle.load(f)
    idMaps.append(id_map)

df = pd.DataFrame(rows)

duck = duckdb.connect(mainDB, read_only=True)
duck.execute("SET memory_limit='100GB';")

def getMostSimilarSentence(vec):
    vec = np.asarray(vec, dtype=np.float32)

    best_dist = float("inf")
    best_key = None

    for sid in shard_ids:
        ann = annoyFiles[sid]
        id_map = idMaps[sid]
        '''ids, dists = ann.get_nns_by_vector(vec, 1, include_distances=True)
        if len(ids) == 0:
            continue

        local_id = ids[0]
        dist = dists[0]'''
        ids, dists = ann.get_nns_by_vector(vec, 10, include_distances=True)

        for local_id, dist in zip(ids, dists):
            if dist < best_dist:
                best_dist = dist
                best_key = id_map[local_id]

        '''if dist < best_dist:
            best_dist = dist
            best_key = id_map[local_id]'''

    if best_key is None:
        return None

    doc_id, sent_id = map(int, best_key.split("_"))

    '''row = duck.execute(
        "SELECT sentence_text FROM sentence_embeddings_merged "
        "WHERE doc_id=? AND sentence_id=?",
        [doc_id, sent_id]
    ).fetchone()

    return row[0] if row else None'''
    row = duck.execute(
        """
        SELECT sentence_text, embedding
        FROM sentence_embeddings_merged
        WHERE doc_id = ? AND sentence_id = ?
        """,
        [doc_id, sent_id]
    ).fetchone()

    if row is None:
        return None, None

    sentence_text, sentence_emb = row
    return sentence_text, sentence_emb

closest_sentences = []
closest_embeddings = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    sent_texts = []
    sent_embs = []

    for emb in row["embeddings"]:
        sentence, sent_emb = getMostSimilarSentence(emb)
        sent_texts.append(sentence)
        sent_embs.append(sent_emb)

    closest_sentences.append(sent_texts)
    closest_embeddings.append(sent_embs)

df["closest_sentences"] = closest_sentences
df["closest_sentence_embeddings"] = closest_embeddings

#df.drop(columns=["embeddings"], inplace=True)

with open("responsesWithClosestSentence.jsonl", "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
duck.close()