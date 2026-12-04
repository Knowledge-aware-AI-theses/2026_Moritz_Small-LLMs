from datasets import load_dataset
import duckdb
import pandas as pd 

dataset_path = "../../olmo-mix-1124" 
split = "train"
#ds = load_dataset(dataset_path, split=split, name="wiki") 

#df = pd.DataFrame(ds)


con = duckdb.connect("wikiSubset.duckdb")

#con.execute("CREATE TABLE IF NOT EXISTS wikiSubset AS SELECT * FROM df")

#con.execute("""
#    ALTER TABLE wikiSubset ADD COLUMN custom_id BIGINT;
#""")

#con.execute("""
#    CREATE TEMPORARY TABLE tmp_ids AS
#    SELECT rowid, row_number() OVER (ORDER BY text) AS rn
#    FROM wikiSubset;
#""")

#con.execute("""
#    UPDATE wikiSubset
#    SET custom_id = tmp_ids.rn
#    FROM tmp_ids
#    WHERE wikiSubset.rowid = tmp_ids.rowid;
#""")

con.execute("""CREATE INDEX idx_custom_id ON wikiSubset(custom_id);""")

con.close()


