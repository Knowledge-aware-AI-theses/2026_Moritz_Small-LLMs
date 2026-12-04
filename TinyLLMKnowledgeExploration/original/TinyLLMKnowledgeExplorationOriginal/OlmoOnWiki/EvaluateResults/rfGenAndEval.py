from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, classification_report
import pandas as pd
import numpy as np
from collections import Counter
from collections import defaultdict
import json 
import spacy 
from rapidfuzz import fuzz
import argparse

parser = argparse.ArgumentParser(description="Run RF eval on full or short prompt data")
parser.add_argument("-p", "--prompt", choices=["full", "short"], default="short",
                    help="Which prompt dataset to use (default: short)")
parser.add_argument("-n", "--iterations", type=int, default=30,
                    help="Number of iterations / repeats (default: 30)")
parser.add_argument("-f", "--features", choices=["HL", "Emb", "Both"], default="HL",
                    help="Which sort of features to use (default: HL)")
args = parser.parse_args()

nlp = spacy.load("en_core_web_md")
#Note: I could compute the nlp(sentence) only once and store it, but for now this is fine

def count_stopwords(sentence):
    doc = nlp(sentence)
    return sum(token.is_stop for token in doc)

'''def compute_entity_match_distance(group):
    dis = 0
    distances = []

    for _, row in group.sort_values("sentencePos").iterrows():
        s = row["sentences"]
        similarity = fuzz.partial_ratio(
            row["entity"].strip().lower(),
            s.strip().lower()
        )

        if similarity >= 75:
            dis = 0
        else:
            dis += len(s)

        distances.append(dis)

    group = group.copy()
    group["entityMatchDisToPreviousOccurrenceFuzzy"] = distances
    return group'''

def compute_entity_match_distance(group):
    entity = group.name  

    dis = 0
    distances = []

    for _, row in group.sort_values("sentencePos").iterrows():
        s = row["sentences"]
        similarity = fuzz.partial_ratio(
            entity.strip().lower(),
            s.strip().lower()
        )

        if similarity >= 75:
            dis = 0
        else:
            dis += len(s)

        distances.append(dis)

    group = group.copy()
    group["entityMatchDisToPreviousOccurrenceFuzzy"] = distances
    return group


def calcPOSTags(sentence):
    doc = nlp(sentence)
    return [token.pos_ for token in doc]

def annotateSentencesAsGenerated(row):
    generatedTags = []
    #print(row["sentences"])
    for sent in row["sentences"].values():
        if sent in row["closest_sentences"]:
            #print("closeset sentence found: ", sent)
            generatedTags.append(1)
        else:
            generatedTags.append(0)
    return generatedTags


def parse_triples(response_str):
    try:
        response_json = json.loads(response_str)
        triples = response_json.get("triples", [])
        #print(triples)
        return len(triples)
    except Exception:
        return 0  # fallback if response is invalid JSON

# I want to know if I can decide from looking at a sentence if it is likely to be generated as a 
# triplet by Olmo or not. 
inputFile = "../CalcTripletEmbeddings/closestSentencesWrtEntity.jsonl"
with open(inputFile, "r") as f:
    data = [json.loads(line) for line in f]
    df = pd.DataFrame(data)

if args.prompt == "full":
    df = df[df["promptTemplate"] == "FullPrompt"]
else:
    df = df[df["promptTemplate"] == "ShortPrompt"]


df["num_triples"] = df["response"].apply(parse_triples)

print("Triplets parsed")

def annotateSentencesAsGeneratedWithThreshold(row, t=0.6):
    generatedTags = []
    #Note: for the closest sentences there might be a sentence which is the closest sentence for more than one triplet
    #which can in turn lead to the fact that there are difference similarity scores
    #but we are just interested if the sentence was the source for any triplet
    #therefore we take the max value for now. Other aggregates might be possible as well
    sentPosToMaxSim = defaultdict(int)
    for sent in row["closest_sentences"]:
        sentPosToMaxSim[sent["sentence_key"]] = max(sentPosToMaxSim[sent["sentence_key"]], sent["similarity"])

    for sent in row["sentences"].keys():
        if sent in sentPosToMaxSim.keys():
            if sentPosToMaxSim[sent] >= t:
                #print("closeset sentence found: ", sent)
                generatedTags.append(1)
            else: 
                generatedTags.append(0)
        else:
            generatedTags.append(0)
    return generatedTags

df["generated"] = df.apply(annotateSentencesAsGeneratedWithThreshold, axis=1)

print("Labels assigned")

df["sentencePos"] = (
    df["sentences"]
    .apply(lambda d: list(d.keys()))
)

print("Sentence positions extracted")

df["sentences"] = (
    df["sentences"]
    .apply(lambda d: list(d.values()))
)

df["sentence_embeddings"] = (
    df["sentence_embeddings"]
    .apply(lambda d: list(d.values()))
)

df = df.explode(
    ["sentencePos","sentences", "generated", "sentence_embeddings"]
).reset_index(drop=True)

df.dropna(subset=["sentences"], inplace=True)

emb_df = pd.DataFrame(
    df["sentence_embeddings"].tolist(),
    index=df.index
)

emb_df = emb_df.add_prefix("emb_")

df = pd.concat(
    [df.drop(columns=["sentence_embeddings"]), emb_df],
    axis=1
)

print("embeddings formatted")

df["sentenceLength"] = df["sentences"].apply(lambda x: len(x))


print("sentence lengths calculated")

df["entityLength"] = df["entity"].apply(lambda x: len(x))

print("entity lengths calculated")

df["posTags"] = df["sentences"].apply(calcPOSTags)

df["posCounts"] = (
    df["posTags"]
    .apply(Counter)
)

print("POS tags and counts calculated")

pos_counts_df = df["posCounts"].apply(pd.Series).fillna(0).astype(int)

# Optional: prefix columns to clarify origin
pos_counts_df = pos_counts_df.add_prefix("pos_")

# Concatenate with original df along columns (axis=1)
df = pd.concat([df, pos_counts_df], axis=1)


#df = df.groupby("entity").apply(compute_entity_match_distance).reset_index(drop=True)
df = (
    df.groupby("entity", group_keys=False)
      .apply(compute_entity_match_distance, include_groups=False)
      .reset_index(drop=True)
)

print("distances to previous entity occurrence calculated")

df["numStopwords"] = df["sentences"].apply(count_stopwords)

print("stopword counts calculated")

#starting to perform some training and evaluation
dfCopy = df.copy() #just in case

totalIterations = args.iterations
results = []

print("Start the calculations")

for i in range(totalIterations):
    print(f"Iteration {i+1}/{totalIterations}")
    df = dfCopy.copy()
    pos = df[df["generated"] == 1]
    neg = df[df["generated"] == 0]

    n_pos = len(pos)

    # downsample negatives (without replacement); use replace=True if not enough negatives
    neg_down = resample(neg, replace=False, n_samples=n_pos, random_state=42+i)

    # balanced dataframe
    df_bal = pd.concat([pos, neg_down]).sample(frac=1, random_state=42).reset_index(drop=True)

    
    X = df_bal.drop(columns=["mean_similarity", "generated", "category", "response", "model", "embeddings", "closest_sentences", "category_id", "category_name", "doc_id", "sentences", "promptTemplate", "posTags", "posCounts", "num_triples"])
    
    if args.features == "HL":
        X = X.drop(X.filter(regex=r"^emb_?\d+$").columns, axis=1)
    elif args.features == "Emb":
        X = X.filter(regex=r"^emb_?\d+$")
    
    y = df_bal["generated"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,       # important if classes are imbalanced
        random_state=42+i
    )

    X_train_curr = X_train.copy() #just in case
    X_test_curr  = X_test.copy()

    feature_names = np.array(X_train.columns)
    min_features = 5

    while X_train_curr.shape[1] > min_features:  # stop condition
        # Train
        rf = RandomForestClassifier(
            n_estimators=20,
            max_depth=None,
            min_samples_leaf=5,
            class_weight=None,
            random_state=42,
            n_jobs=3
        )
        rf.fit(X_train_curr, y_train)

        # Permutation importance
        perm = permutation_importance(
            rf,
            X_train_curr,
            y_train,
            n_repeats=5,
            scoring="roc_auc",
            random_state=42,
            n_jobs=1
        )

        importances = perm.importances_mean
        feature_ranking = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True
        )

        
        threshold = np.percentile(importances, 30)  # drop bottom 30%
        keep_mask = importances > threshold

        if keep_mask.sum() < min_features:
            top_idx = np.argsort(importances)[-min_features:]
            keep_mask = np.zeros_like(importances, dtype=bool)
            keep_mask[top_idx] = True

        X_train_curr = X_train_curr.loc[:, keep_mask]
        X_test_curr  = X_test_curr.loc[:, keep_mask]
        feature_names = feature_names[keep_mask]
    
    if X_train_curr.shape[1] > min_features:
        # use last permutation importances if available, else train a temp rf
        try:
            final_importances = importances
        except NameError:
            tmp = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            tmp.fit(X_train_curr, y_train)
            final_importances = tmp.feature_importances_

        top_idx = np.argsort(final_importances)[-min_features:]
        top_cols = X_train_curr.columns[top_idx]

        X_train_curr = X_train_curr.loc[:, top_cols]
        X_test_curr  = X_test_curr.loc[:, top_cols]
        feature_ranking = sorted(zip(top_cols, final_importances[top_idx]), key=lambda x: x[1], reverse=True)

    rf_final = RandomForestClassifier(
        n_estimators=20,
        max_depth=None,
        min_samples_leaf=5,
        class_weight=None,
        random_state=42,
        n_jobs=3
    )

    X_train_final = X_train_curr
    X_test_final  = X_test_curr.loc[:, X_train_curr.columns]

    rf_final.fit(X_train_final, y_train)

    y_prob = rf_final.predict_proba(X_test_final)[:, 1]
    y_pred = rf_final.predict(X_test_final)

    report = classification_report(
        y_test, y_pred, output_dict=True
    )

    auc = roc_auc_score(y_test, y_prob)

    final_perm = permutation_importance(
        rf_final,
        X_train_final,
        y_train,
        n_repeats=5,
        scoring="roc_auc",
        random_state=42,
        n_jobs=1
    )

    feature_ranking = sorted(
        zip(X_train_final.columns, final_perm.importances_mean),
        key=lambda x: x[1],
        reverse=True
    )

    results.append({
            "n_features": X_train_curr.shape[1],
            "roc_auc": auc,
            "precision_0": report["0"]["precision"],
            "recall_0": report["0"]["recall"],
            "f1_0": report["0"]["f1-score"],
            "precision_1": report["1"]["precision"],
            "recall_1": report["1"]["recall"],
            "f1_1": report["1"]["f1-score"],
            "accuracy": report["accuracy"],
            "feature_ranking": feature_ranking
        })
    
results_df = pd.DataFrame(results)
results_df.to_json(f"rfResult{args.prompt}{args.features}{args.iterations}.jsonl", orient="records", lines=True)