import json
import duckdb
import pandas as pd

inputDocs = "../SampleFromClusters/entities_with_docs_and_sentences.jsonl"
with open(inputDocs, "r") as f:
    doc_data = [json.loads(line) for line in f]
    doc_df = pd.DataFrame(doc_data)

mainDB = "../../TrainingCorpusExploration/sentence_embeddings_merged.duckdb"
mainCon = duckdb.connect(mainDB, read_only=True)
mainCon.execute("SET memory_limit='100GB';")

def fetchEmbeddingsForSentences(doc_id, sentences_dict):
    if not sentences_dict:
        return {}

    sentence_ids = list(sentences_dict.keys())
    placeholders = ",".join(["?"] * len(sentence_ids))

    query = f"""
        SELECT sentence_id, embedding
        FROM sentence_embeddings_merged
        WHERE doc_id = ?
          AND sentence_id IN ({placeholders})
        ORDER BY sentence_id
    """

    params = [doc_id] + sentence_ids
    rows = mainCon.execute(query, params).fetchall()

    # Return a dict keyed by sentence_id with embeddings only
    result = {}
    for sid, emb in rows:
        result[int(sid)] = emb

    return result

# Apply to DataFrame
doc_df["sentence_embeddings"] = doc_df.apply(
    lambda row: fetchEmbeddingsForSentences(row["doc_id"], row["sentences"]),
    axis=1
)

outputFile = "entities_with_docs_and_sentence_embeddings.jsonl"
with open(outputFile, "w", encoding="utf-8") as f:
    for _, row in doc_df.iterrows():
        f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")

mainCon.close()
