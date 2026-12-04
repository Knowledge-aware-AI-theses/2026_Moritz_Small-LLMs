import duckdb
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

DB_PATH = "../../TrainingCorpusExploration/wikiSubset.duckdb"
BATCH_SIZE = 32


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_device(0)

    print(f"Using device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("WebOrganizer/TopicClassifier")
    model = AutoModelForSequenceClassification.from_pretrained(
        "WebOrganizer/TopicClassifier",
        trust_remote_code=True,
    ).to(device).eval()

    con = duckdb.connect(DB_PATH)

    total = con.execute("""
        SELECT COUNT(*) 
        FROM wikiSubset 
        WHERE topic_label IS NULL
    """).fetchone()[0]

    if total == 0:
        print("No remaining rows to label.")
        return

    print(f"🔍 Remaining unlabeled rows: {total}")

    pbar = tqdm(total=total, desc="Labeling remaining rows")

    while True:
        df = con.execute("""
            SELECT custom_id AS doc_id, text
            FROM wikiSubset
            WHERE topic_label IS NULL
            LIMIT ?
        """, [BATCH_SIZE]).fetchdf()

        if df.empty:
            break

        texts = df["text"].tolist()
        ids = df["doc_id"].tolist()

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            labels = model(**inputs).logits.argmax(dim=-1).cpu().tolist()

        con.executemany("""
            UPDATE wikiSubset
            SET topic_label = ?
            WHERE custom_id = ?
        """, list(zip(labels, ids)))

        pbar.update(len(ids))

    pbar.close()

    remaining = con.execute("""
        SELECT COUNT(*) 
        FROM wikiSubset 
        WHERE topic_label IS NULL
    """).fetchone()[0]

    print(f"Done. Remaining unlabeled rows: {remaining}")
    con.close()


if __name__ == "__main__":
    main()
