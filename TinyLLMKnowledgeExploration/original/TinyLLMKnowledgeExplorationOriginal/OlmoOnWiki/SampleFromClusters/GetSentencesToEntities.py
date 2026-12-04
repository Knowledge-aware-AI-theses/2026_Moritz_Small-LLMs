import json
import duckdb
from tqdm import tqdm

#Sadly I forgot to retrieve the doc_ids when sampling entities from clusters

ENTITIES_JSONL = "entities.jsonl"
SENTENCE_DB = "../../TrainingCorpusExploration/sentence_embeddings_merged.duckdb"
OUTPUT_JSONL = "entities_with_docs_and_sentences.jsonl"

duck = duckdb.connect(SENTENCE_DB, read_only=True)
duck.execute("SET memory_limit='100GB';")

def find_doc_id_for_entity(entity_name): 
    row = duck.execute(
        """
        SELECT doc_id
        FROM sentence_embeddings_merged
        WHERE sentence_id = 0
          AND sentence_text LIKE ?
        LIMIT 1
        """,
        [entity_name + "%"]
    ).fetchone()

    if row is not None:
        return row[0]

    return None


def fetch_all_sentences(doc_id):
    rows = duck.execute(
        """
        SELECT sentence_id, sentence_text
        FROM sentence_embeddings_merged
        WHERE doc_id = ?
        ORDER BY sentence_id
        """,
        [doc_id]
    ).fetchall()

    return {int(sid): text for sid, text in rows}

output_rows = []

with open(ENTITIES_JSONL, "r", encoding="utf-8") as f:
    entities = [json.loads(line) for line in f]

numOfFailures = 0

for category in tqdm(entities, desc="Processing categories"):
    for entity in category["samples"]:
        doc_id = find_doc_id_for_entity(entity)

        if doc_id is None:
            output_rows.append({
                "entity": entity,
                "category_id": category["category_id"],
                "category_name": category["category_name"],
                "doc_id": None,
                "sentences": {}
            })
            numOfFailures += 1
            continue

        sentences = fetch_all_sentences(doc_id)

        output_rows.append({
            "entity": entity,
            "category_id": category["category_id"],
            "category_name": category["category_name"],
            "doc_id": doc_id,
            "sentences": sentences
        })

with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
    for row in output_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

duck.close()
print(f"Wrote {len(output_rows)} entities to {OUTPUT_JSONL}")
print(f"Number of failures: {numOfFailures}")