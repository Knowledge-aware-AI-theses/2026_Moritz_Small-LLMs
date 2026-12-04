import json
import torch
from sentence_transformers import SentenceTransformer
import pandas as pd
from tqdm import tqdm

input_file = "../ProduceTriplets/entities_with_docs_and_sentences.jsonl"
output_file = "responsesWithEmbeddings.jsonl"

def parse_triples(response_str):
    try:
        obj = json.loads(response_str)
        triples = obj.get("triples", [])
        sentences = []
        for t in triples:
            s = f"{t.get('subject', '')} {t.get('predicate', '')} {t.get('object', '')}"
            if s:
                sentences.append(s)
        return sentences
    except Exception:
        return []

rows = []
with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))

df = pd.DataFrame(rows)

model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2",
    device="cuda"
)

def embed_batch(sentences):
    with torch.no_grad():
        return model.encode(
            sentences,
            batch_size=len(sentences),
            convert_to_numpy=True
        ).tolist()

embeddings_col = []

for i, row in tqdm(df.iterrows(), total=len(df)):
    sentences = parse_triples(row["response"])

    if sentences:
        emb = embed_batch(sentences)
        embeddings_col.append(emb)
    else:
        embeddings_col.append([])

df["embeddings"] = embeddings_col

with open(output_file, "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
