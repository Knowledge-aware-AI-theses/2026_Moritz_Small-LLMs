import os
import pickle
import duckdb
import numpy as np
from annoy import AnnoyIndex
from tqdm import tqdm

mainDB = "sentence_embeddings_merged.duckdb"
con = duckdb.connect(mainDB)
con.execute("SET memory_limit = '200GB';")

total_rows = con.execute("SELECT COUNT(*) FROM sentence_embeddings_merged").fetchone()[0]

first_row = con.execute("""
    SELECT embedding FROM sentence_embeddings_merged
    ORDER BY doc_id, sentence_id
    LIMIT 1
""").fetchone()

dim = len(first_row[0])
print(f"Embedding dimension: {dim}")


def get_last_shard(out_dir):
    shard_files = [f for f in os.listdir(out_dir) if f.startswith('embeddings_') and f.endswith('.ann')]
    if not shard_files:
        return -1, 0  # no shards yet
    shard_indices = [int(f.split('_')[1].split('.')[0]) for f in shard_files]
    last_shard_idx = max(shard_indices)
    id_map_path = os.path.join(out_dir, f'id_map_{last_shard_idx}.pkl')
    if os.path.exists(id_map_path):
        with open(id_map_path, 'rb') as f:
            id_map = pickle.load(f)
        count_in_last_shard = len(id_map)
    else:
        count_in_last_shard = 0
    return last_shard_idx, count_in_last_shard

def start_new_shard(dim):
    return AnnoyIndex(dim, "angular"), {}


out_dir = "annoy_shards"
os.makedirs(out_dir, exist_ok=True)
SHARD_SIZE = 5000000  
N_TREES = 3

last_shard_idx, count_in_last_shard = get_last_shard(out_dir)

if last_shard_idx == -1:
    total_processed = 0
else:
    total_processed = last_shard_idx * SHARD_SIZE + count_in_last_shard

if last_shard_idx == -1:
    # No shards yet
    shard_idx = 0
    items_in_shard = 0
    annoy_index, id_map = start_new_shard(dim)
else:
    shard_idx = last_shard_idx + 1
    items_in_shard = 0
    annoy_index, id_map = start_new_shard(dim)

pbar = tqdm(total=total_rows, desc="embeddings", unit="vec", initial=total_processed)

print(f"Last shard: {last_shard_idx}, vectors in last shard: {count_in_last_shard}")
print(f"Total vectors processed: {total_processed}")

annoy_global_idx = total_processed


query = f"""
    SELECT doc_id, sentence_id, embedding
    FROM sentence_embeddings_merged
    ORDER BY doc_id, sentence_id
    OFFSET {total_processed}
"""

reader = con.execute(query).fetch_record_batch()


def save_shard(idx, index_obj, idmap_obj):
    ann_path = os.path.join(out_dir, f"embeddings_{idx}.ann")
    map_path = os.path.join(out_dir, f"id_map_{idx}.pkl")
    index_obj.build(N_TREES)
    index_obj.save(ann_path)
    with open(map_path, "wb") as f:
        pickle.dump(idmap_obj, f)

def process_rows(rows):
    global items_in_shard, shard_idx, annoy_index, id_map, annoy_global_idx
    for row in rows:
        key = f"{row['doc_id']}_{row['sentence_id']}"
        vec = np.array(row["embedding"], dtype=np.float32)
        annoy_index.add_item(items_in_shard, vec)
        id_map[items_in_shard] = key
        items_in_shard += 1
        annoy_global_idx += 1

        if items_in_shard >= SHARD_SIZE:
            save_shard(shard_idx, annoy_index, id_map)
            shard_idx += 1
            annoy_index, id_map = start_new_shard(dim)
            items_in_shard = 0
    pbar.update(len(rows))


first_batch = reader.read_next_batch()
process_rows(first_batch.to_pylist())

while True:
    batch = reader.read_next_batch()
    if batch is None:
        break
    process_rows(batch.to_pylist())

if items_in_shard > 0:
    save_shard(shard_idx, annoy_index, id_map)

pbar.close()
con.close()
