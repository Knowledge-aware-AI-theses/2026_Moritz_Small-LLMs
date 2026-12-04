from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import pandas as pd

#does not work on my local machine and the jupyter notebooks wont load my venv

tokenizer = AutoTokenizer.from_pretrained("WebOrganizer/TopicClassifier")
model = AutoModelForSequenceClassification.from_pretrained(
        "WebOrganizer/TopicClassifier",
        trust_remote_code=True,
    )


with open("category_counts.json", "r") as f:
    category_counts = json.load(f)

df = pd.DataFrame(category_counts.items(), columns=["category_id", "count"])

df["category_name"] = df["category_id"].apply(lambda cid: model.config.id2label[int(cid)])
df = df.sort_values(by="count", ascending=False)

for idx, row in df.iterrows():
    print(f"{row['category_name']}: {row['count']}")