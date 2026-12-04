import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

OUTPUT_DIR = "./entity_extraction_output"

CORPUS_PATH = os.path.join(OUTPUT_DIR, "sentence_entities.parquet")
CORPUS_TEXT_COLUMN = "sentence_text"

TFIDF_MODEL_PATH = os.path.join(OUTPUT_DIR, "tfidf_vectorizer.joblib")
COUNT_MODEL_PATH = os.path.join(OUTPUT_DIR, "count_vectorizer.joblib")

def main():
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(f"Missing input parquet: {CORPUS_PATH}")

    print(f"[+] Loading full sentence corpus from {CORPUS_PATH}...")
    df_corpus = pd.read_parquet(CORPUS_PATH, columns=[CORPUS_TEXT_COLUMN])

    # Extract unique sentences to build the global corpus index efficiently
    unique_sentences = df_corpus[CORPUS_TEXT_COLUMN].drop_duplicates().tolist()
    print(f"[+] Fitting TF and TF-IDF index across {len(unique_sentences):,} unique sentences "
          f"(full corpus, not just entity-bearing sentences)...")

    # 1. Term Frequency (Raw Counts) Index
    count_vec = CountVectorizer(lowercase=True)
    count_vec.fit(unique_sentences)
    
    # 2. TF-IDF Index
    tfidf_vec = TfidfVectorizer(lowercase=True)
    tfidf_vec.fit(unique_sentences)

    print("[+] Saving fitted vectorizer index models to disk...")
    joblib.dump(count_vec, COUNT_MODEL_PATH)
    joblib.dump(tfidf_vec, TFIDF_MODEL_PATH)

    print(f"[✓] Count Vectorizer Index saved to: {COUNT_MODEL_PATH}")
    print(f"[✓] TF-IDF Vectorizer Index saved to:  {TFIDF_MODEL_PATH}")

if __name__ == "__main__":
    main()