import os
import duckdb
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import time

BATCH_SIZE = 32
OUT_DIR = "topic_label_parquets"


def setup_rank():
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))

    ngpus = torch.cuda.device_count()
    gpu_id = rank % ngpus
    torch.cuda.set_device(gpu_id)

    device = f"cuda:{gpu_id}"
    return device, rank, world_size


def main():
    device, rank, world_size = setup_rank()

    print(f"[RANK {rank}] using {device}", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("WebOrganizer/TopicClassifier")
    model = AutoModelForSequenceClassification.from_pretrained(
        "WebOrganizer/TopicClassifier",
        trust_remote_code=True,
    ).to(device).eval()

    con = duckdb.connect("../../TrainingCorpusExploration/wikiSubset.duckdb", read_only=True)

    if rank == 0:
        con_rw = duckdb.connect("../../TrainingCorpusExploration/wikiSubset.duckdb")
        con_rw.execute("""
            ALTER TABLE wikiSubset
            ADD COLUMN IF NOT EXISTS topic_label INTEGER
        """)
        con_rw.close()

    time.sleep(5)

    total = con.execute(
        "SELECT COUNT(*) FROM wikiSubset WHERE topic_label IS NULL"
    ).fetchone()[0]

    rows_per_rank = total // world_size
    start = rank * rows_per_rank
    end = total if rank == world_size - 1 else (rank + 1) * rows_per_rank

    print(f"[RANK {rank}] processing rows {start} → {end}", flush=True)

    id_df = con.execute("""
        SELECT custom_id
        FROM wikiSubset
        WHERE topic_label IS NULL
        ORDER BY custom_id
        LIMIT ? OFFSET ?
    """, [end - start, start]).fetchdf()

    if id_df.empty:
        print(f"[RANK {rank}] nothing to do")
        return

    ids = id_df["custom_id"].tolist()
    out_rows = []

    pbar = tqdm(total=len(ids), desc=f"Rank {rank}", position=rank)

    for i in range(0, len(ids), BATCH_SIZE):
        batch_ids = ids[i:i + BATCH_SIZE]

        df = con.execute("""
            SELECT custom_id AS doc_id, text
            FROM wikiSubset
            WHERE custom_id IN ({})
            ORDER BY custom_id
        """.format(",".join("?" * len(batch_ids))), batch_ids).fetchdf()

        texts = df["text"].tolist()

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            labels = model(**inputs).logits.argmax(dim=-1).cpu().numpy()

        out_rows.extend(
            zip(df["doc_id"].tolist(), labels.tolist())
        )

        pbar.update(len(batch_ids))

    pbar.close()
    con.close()

    out_path = os.path.join(OUT_DIR, f"labels_rank{rank}.parquet")
    pd.DataFrame(out_rows, columns=["doc_id", "topic_label"]).to_parquet(out_path)

    print(f"[RANK {rank}] wrote {out_path}", flush=True)
    
    if rank == 0:
        print("[RANK 0] merging results", flush=True)
        con_rw = duckdb.connect("../../TrainingCorpusExploration/wikiSubset.duckdb")

        con_rw.execute(f"""
            CREATE TEMP TABLE updates AS
            SELECT * FROM read_parquet('{OUT_DIR}/labels_rank*.parquet')
        """)

        con_rw.execute("""
            UPDATE wikiSubset
            SET topic_label = updates.topic_label
            FROM updates
            WHERE wikiSubset.custom_id = updates.doc_id
        """)

        con_rw.close()
        print("[RANK 0] merge complete", flush=True)


if __name__ == "__main__":
    main()
