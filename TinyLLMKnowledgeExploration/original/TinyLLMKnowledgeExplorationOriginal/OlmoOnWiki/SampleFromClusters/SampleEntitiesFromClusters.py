import duckdb
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import pandas as pd
import math
from transformers import AutoConfig

config = AutoConfig.from_pretrained("WebOrganizer/TopicClassifier", trust_remote_code=True)

con = duckdb.connect("../../TrainingCorpusExploration/wikiSubset.duckdb", read_only=True)

with open("../InspectClusters/category_counts.json", "r") as f:
    category_counts = json.load(f)

df = pd.DataFrame(category_counts.items(), columns=["category_id", "count"])
df["category_name"] = df["category_id"].apply(lambda cid: config.id2label[int(cid)])
df = df.sort_values(by="count", ascending=False)
totalCount = df["count"].sum()

output = []
entityCount = 1000
for idx, row in df.iterrows():
    countOfCategory = math.floor(1000/totalCount * row["count"])
    subResults = []
    maxIter = 10
    i = 0
    while len(subResults) < countOfCategory and i < maxIter:
        i += 1
        sampleDf = con.execute("""
            SELECT text
            FROM wikiSubset
            WHERE topic_label = ?
            ORDER BY RANDOM()
            LIMIT ?
        """, [int(row["category_id"]), countOfCategory - len(subResults)]).fetchdf()
        for _, sampleRow in sampleDf.iterrows():
            #get the first row of the text and check if it is less than 100 characters
            #if this is the case, then we assume we found the title which is then the entity name we want to save
            text = sampleRow["text"]
            firstLine = text.split("\n")[0]
            if len(firstLine) <= 100:
                subResults.append(firstLine)
    output.append({"category_id": row["category_id"], "category_name": row["category_name"], "samples": subResults})

#this should be a jsonl 
with open("entities.jsonl", "w") as f:
    for item in output:
        f.write(json.dumps(item) + "\n")
