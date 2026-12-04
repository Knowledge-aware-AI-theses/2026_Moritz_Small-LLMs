import os
import duckdb
import torch
#import torch.distributed as dist
from sentence_transformers import SentenceTransformer
import spacy
from spacy.lang.en import English
import pandas as pd
from tqdm import tqdm 

CHUNK_SIZE = 3000
EMBED_BATCH = 32


'''def setup_ddp():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    device_str = f"cuda:{local_rank}"

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )

    return device_str, local_rank, rank, world_size'''

def setup_rank():
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))

    # assign GPU by modulo
    ngpus = torch.cuda.device_count()
    local_rank = rank % ngpus

    device_str = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)

    return device_str, local_rank, rank, world_size


def embed_batch(model, sentences):
    with torch.no_grad():
        return model.encode(
            sentences,
            batch_size=EMBED_BATCH,
            convert_to_numpy=True
        )


def main():
    #device_str, local_rank, rank, world_size = setup_ddp()
    device_str, local_rank, rank, world_size = setup_rank()
    #note: the local_rank is actually not needed


    # a small model should be sufficient for sentence splitting
    #nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "parser"])
    #nlp.add_pipe("sentencizer")

    nlp = English()            # blank English pipeline
    nlp.max_length = 5000000
    nlp.add_pipe("sentencizer")

    model = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2",
        device=device_str
    )

    # this is the wikisubset of omlomix stored in duck for efficiency 
    main_con = duckdb.connect("wikiSubset.duckdb", read_only=True)

    total = main_con.execute("SELECT COUNT(*) FROM wikiSubset").fetchone()[0]
    rows_per_rank = total // world_size

    start = rank * rows_per_rank
    #split up the data for each rank, e.g. each GPU
    end = total if rank == world_size - 1 else (rank + 1) * rows_per_rank

    print(f"[RANK {rank}] processing rows {start} → {end}")

    # Output DB for this GPU
    # we will merge the single DBs later
    out_dir = "embedding_dbs"
    os.makedirs(out_dir, exist_ok=True)               # ensure directory exists
    out_file = os.path.join(out_dir, f"sentence_embeddings_{rank}.duckdb")
    db_exists = os.path.exists(out_file)
    print("The DB seems to be existent: ", db_exists)
    out_con = duckdb.connect(out_file)
    #out_con.execute("""
    #    CREATE TABLE IF NOT EXISTS sentence_embeddings (
    #        doc_id BIGINT,
    #        sentence_id INTEGER,
    #        sentence_text TEXT,
    #        embedding DOUBLE[]
    #    )
    #""")

    if not db_exists:
        print(f"[RANK {rank}] Creating new DB file {out_file}")
        out_con.execute("""
            CREATE TABLE IF NOT EXISTS sentence_embeddings (
            doc_id BIGINT,
            sentence_id INTEGER,
            sentence_text TEXT,
            embedding DOUBLE[]
        )
    """)
    else:
        print(f"[RANK {rank}] Opening existing DB {out_file}")

    #for the sake of having a checkpoint

    res = out_con.execute("SELECT MAX(doc_id) FROM sentence_embeddings").fetchone()
    last_done = res[0] if res[0] is not None else None

    if last_done is not None:
        offset = last_done - 1  # because custom_id is 1-based
    else:
        offset = start

    print(f"[RANK {rank}] Starting at offset {offset}")

    #offset = start
    remaining = end - offset

    pbar = tqdm(total=remaining, desc=f"Rank {rank}", position=rank)

    while offset < end:
        #Note: the custom_id comes from createDB.py
        # it was introduced, because the original dataset did (/might) not have stable IDs
        '''df = main_con.execute(
            f"""
            SELECT custom_id AS doc_id, text
            FROM wikiSubset
            ORDER BY custom_id
            LIMIT {CHUNK_SIZE}
            OFFSET {offset}
            """
        ).fetchdf()'''

        offset_start = offset + 1   # because custom_id is 1-based
        offset_end = min(offset_start + CHUNK_SIZE, end)

        df = main_con.execute(
            """
            SELECT custom_id AS doc_id, text
            FROM wikiSubset
            WHERE custom_id >= ? AND custom_id < ?
            ORDER BY custom_id
            """,
            [offset_start, offset_end]
        ).fetchdf()

        if df.empty:
            break

        rows_to_insert = []

        for _, row in df.iterrows():
            doc_id = row["doc_id"]
            text = row["text"]

            # Split into sentences
            doc = nlp(text)
            sentences = [s.text.strip() for s in doc.sents if s.text.strip()]

            if not sentences:
                continue

            # Embed
            vectors = embed_batch(model, sentences)

            for i, (sent, vec) in enumerate(zip(sentences, vectors)):
                rows_to_insert.append((doc_id, i, sent, vec.tolist()))

        # Insert into this GPU’s file
        if rows_to_insert:
            out_con.executemany("""
                INSERT INTO sentence_embeddings
                (doc_id, sentence_id, sentence_text, embedding)
                VALUES (?, ?, ?, ?)
            """, rows_to_insert)

        pbar.update(len(df))
        offset += CHUNK_SIZE

    pbar.close()
    out_con.close()
    main_con.close()
    print(f"[RANK {rank}] finished writing {out_file}")


if __name__ == "__main__":
    main()
