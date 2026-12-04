import pandas as pd

df = pd.read_parquet("entity_extraction_output/cloze_evaluation_pll_entities.parquet")
print(df.head())
print(df.columns)