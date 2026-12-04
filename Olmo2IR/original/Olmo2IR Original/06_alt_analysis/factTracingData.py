"""
factTracingData.py
==================
Shared helpers for the three fact-tracing notebooks

    01_entailment_sampling_annotation.ipynb
    02_tfidf_kgram_analysis_annotation.ipynb
    03_thesis_figures_fact_tracing.ipynb

Put this file NEXT TO the notebooks (same directory as resultsCombined.ipynb), so
that the relative paths ("../06_analysis/...", "../05_alt_tracing/...") resolve
exactly as they do in resultsCombined.ipynb.  Use `ftd.set_root("/abs/path")` or
the environment variable FACT_TRACING_ROOT if your layout differs.

What is in here
---------------
1. Loading / joining      load_all(), load_entailment_table(), load_concat_table()
                          (same logic as resultsCombined.ipynb cells 0-10, 81-93,
                          but schema-agnostic: it understands BOTH the old Wiki
                          schema top_matches/sentence AND the whole-corpus schema
                          top_sentences/matched_sentence)
2. Text features          pair_features(), query_flags()
3. Statistics             wilson_ci(), cluster_bootstrap_*(), kappa helpers
4. Sampling               stratified_sample()
5. Annotation UI          AnnotationSession (ipywidgets, resumable, CSV-backed)
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0. Paths / constants
# ---------------------------------------------------------------------------

ROOT = Path(os.environ.get("FACT_TRACING_ROOT", ".."))


def set_root(path):
    """Change the project root (default '..', i.e. the notebooks live one level below it)."""
    global ROOT
    ROOT = Path(path)
    _refresh_paths()


def _refresh_paths():
    r = ROOT
    PATHS.clear()
    PATHS.update(
        wiki_retrieval_dirs=[
            r / "06_analysis/outputs/evaluation_filtered",
            r / "06_analysis/outputs/missing_evaluation_filtered",
        ],
        wiki_retrieval_files={
            "semantic": "semantic_top3_matches.jsonl",
            "kgram": "sparse_kgram_top3_matches.jsonl",
            "tfidf": "sparse_tfidf_top3_matches.jsonl",
        },
        # --- Qwen3 (what resultsCombined.ipynb uses) --------------------------
        wiki_entailment={
            "qwen": {
                "semantic": r / "06_analysis/WikiEntailmentResultsQwen/semantic",
                "kgram": r / "06_analysis/WikiEntailmentResultsQwen/kgram",
                "tfidf": r / "06_analysis/WikiEntailmentResultsQwen/tfidf",
            },
            # --- Gemma 4 (output dirs of the *Gemma4.sh scripts) ---------------
            "gemma": {
                "semantic": r / "06_analysis/WikiEntailmentResultsGemma4/semantic",
                "kgram": r / "06_analysis/WikiEntailmentResultsGemma4/kgram",
                "tfidf": r / "06_analysis/WikiEntailmentResultsGemma4/tfidf",
            },
        },
        wiki_entailment_concat={
            "qwen": {
                "semantic": r / "06_analysis/WikiEntailmentResultsQwen/semConcat",
                "kgram": r / "06_analysis/WikiEntailmentResultsQwen/kgramConcat",
                "tfidf": r / "06_analysis/WikiEntailmentResultsQwen/tfidfConcat",
            },
            "gemma": {
                "semantic": r / "06_analysis/WikiEntailmentResultsGemma4/semanticConcat",
                "kgram": r / "06_analysis/WikiEntailmentResultsGemma4/kgramConcat",
                "tfidf": r / "06_analysis/WikiEntailmentResultsGemma4/tfidfConcat",
            },
        },
        whole_dir=r / "05_alt_tracing/outputs_complete",
        whole_reranked="sentence_reranked_complete.jsonl",
        # file-name patterns inside whole_dir.  ADJUST the Gemma ones if your names differ.
        whole_nli_glob={"qwen": "nliQwen3_*.jsonl", "gemma": "nliGemma4_*.jsonl"},
        whole_nli_concat_glob={"qwen": "nliConcatQwen3_*.jsonl", "gemma": "nliConcatGemma4_*.jsonl"},
        triples_dir=r / "02_vocabulary/inputData",
    )


PATHS: dict = {}
_refresh_paths()

# Dataset-label mappings (copied from resultsCombined.ipynb, cell 0)
source_to_classification = {
    "triplesBabylon32BHelpRel1B.jsonl": "1Bw32BE",
    "triplesBabylonExpRel1B.jsonl": "1BE",
    "triplesBabylonExpRel7B.jsonl": "7BE",
    "triplesBabylonExpRel13B.jsonl": "13BE",
    "triplesBabylonExpRel32B.jsonl": "32BE",
    "triplesBabylonLooseRel1B.jsonl": "1BL",
    "triplesBabylonLooseRel7B.jsonl": "7BL",
    "triplesBabylonLooseRel13B.jsonl": "13BL",
    "triplesBabylonLooseRel32B.jsonl": "32BL",
    "triplesDAX1B.jsonl": "1BDL",
    "triplesDAX7B.jsonl": "7BDE",
    "triplesDAX13B.jsonl": "13BDE",
    "triplesDAX32B.jsonl": "32BDE",
    "triplesTBBT1B.jsonl": "1BTBBTL",
    "triplesTBBT7B.jsonl": "7BTBBTE",
    "triplesTBBT13B.jsonl": "13BTBBTE",
    "triplesTBBT32B.jsonl": "32BTBBTE",
    "triplesFromSents1BCleanFormat_trimmed.jsonl": "1BT",
}

source_to_classification_wiki = {
    "rawSentsBabylonLooseRelDet1B.jsonl": "1BT",
    "relevanceCheck.jsonl": "1BE",
    "expRelDet7B.jsonl": "7BE",
    "expRelDet13B.jsonl": "13BE",
    "expRelDet32B.jsonl": "32BE",
    "finallyDet.jsonl": "1BL",
    "looseRelDet7B.jsonl": "7BL",
    "looseRel13BDet.jsonl": "13BL",
    "looseRelDet32B.jsonl": "32BL",
    "detLoosRelDax401B.jsonl": "1BDL",
    "detRelExpDax407B.jsonl": "7BDE",
    "detDax4013B.jsonl": "13BDE",
    "detRelExpDAX4032B.jsonl": "32BDE",
    "detLooseRelTBBT1B.jsonl": "1BTBBTL",
    "detRelExpTBBT7B.jsonl": "7BTBBTE",
    "detRelExpTBBT13B.jsonl": "13BTBBTE",
    "detRelExpTBBT32B.jsonl": "32BTBBTE",
    "finallyDet32BReJudge.jsonl": "1Bw32BE",
}

SCORE_MAP = {"Entailment": 1.0, "Neutral": 0.0, "Contradiction": -1.0}
LABELS = ["Contradiction", "Neutral", "Entailment"]  # ordinal order (low -> high)

# retrieval tag -> (display name, corpus name, wiki-file key or None)
RETRIEVALS = {
    "kgram": ("K-gram", "Wiki pilot"),
    "tfidf": ("TFIDF", "Wiki pilot"),
    "semantic": ("Semantic", "Wiki pilot"),
    "semantic_whole": ("Semantic whole corpus", "Whole corpus"),
}
RETRIEVAL_ORDER = ["K-gram", "TFIDF", "Semantic", "Semantic whole corpus"]
CORPUS_OF = {v[0]: v[1] for v in RETRIEVALS.values()}


def normalize_query(text):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip().casefold()


def extract_model_size(label):
    m = re.search(r"(\d+)B", str(label))
    return int(m.group(1)) if m else 999


def parse_entailment(value):
    """Canonical label or None (UNPARSED / FILTERED_TOO_LONG / NaN ... -> None)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    value = str(value).strip()
    return value if value in SCORE_MAP else None


# ---------------------------------------------------------------------------
# 1. Loading / joining
# ---------------------------------------------------------------------------

def _read_jsonl(path):
    """Read a JSONL file.  Tolerates what a job that is STILL RUNNING (or was killed) leaves behind:
    a half-written last line (skipped, with a warning) and an empty file (-> empty frame)."""
    try:
        return pd.read_json(path, lines=True)
    except ValueError:
        rows, bad = [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        if bad:
            print(f"WARNING: {Path(path).name}: skipped {bad} unparsable line(s) (file still being written?)")
        return pd.DataFrame(rows)


def _concat_nonempty(frames):
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _read_dir(directory, pattern="*.jsonl"):
    return _concat_nonempty([_read_jsonl(f) for f in sorted(Path(directory).glob(pattern))])


def _annotate(df, tag, mapping, query_col="query_text"):
    """Same as add_dataset_annotation() in resultsCombined.ipynb."""
    df = df.copy()
    df["Retrieval_Type"] = tag
    df["Source_File_Name"] = df["source_file"].map(lambda x: Path(str(x)).name)
    df["Source_Dataset"] = df["Source_File_Name"].map(mapping)
    missing = df["Source_Dataset"].isna()
    if missing.any():
        print(f"[{tag}] WARNING: {missing.sum()} rows without dataset mapping, e.g. "
              f"{sorted(df.loc[missing, 'Source_File_Name'].dropna().unique())[:5]}")
    df["_normalized_query"] = df[query_col].map(normalize_query)
    return df


def _dedup(df, name):
    before = len(df)
    df = df.drop_duplicates(subset=["Source_Dataset", "_normalized_query"], keep="first").copy()
    return df          # (row counts before/after are reported in the audit table returned by load_all)


def _match_col(df):
    """Name of the column holding the list of matches (old Wiki vs. whole-corpus schema)."""
    for c in ("top_sentences", "top_matches"):
        if c in df.columns:
            return c
    raise KeyError(f"Neither 'top_sentences' nor 'top_matches' in columns {list(df.columns)}")


def sentence_of(m):
    """Sentence text of a match dict, old OR new schema."""
    if not isinstance(m, dict):
        return None
    return m.get("matched_sentence", m.get("sentence"))


def doc_of(m):
    if not isinstance(m, dict):
        return None
    return m.get("doc_match_id", m.get("doc_id"))


def _load_wiki_retrieval(tag):
    fname = PATHS["wiki_retrieval_files"][tag]
    parts = [_read_jsonl(d / fname) for d in PATHS["wiki_retrieval_dirs"] if (d / fname).exists()]
    if not parts:
        raise FileNotFoundError(f"No retrieval files for '{tag}' under {PATHS['wiki_retrieval_dirs']}")
    return pd.concat(parts, ignore_index=True)


def _load_entailment_frame(tag, model):
    if tag == "semantic_whole":
        return _concat_nonempty([_read_jsonl(f) for f in sorted(PATHS["whole_dir"].glob(PATHS["whole_nli_glob"][model]))])
    return _read_dir(PATHS["wiki_entailment"][model][tag])


def _load_concat_frame(tag, model):
    if tag == "semantic_whole":
        return _concat_nonempty([_read_jsonl(f) for f in sorted(PATHS["whole_dir"].glob(PATHS["whole_nli_concat_glob"][model]))])
    return _read_dir(PATHS["wiki_entailment_concat"][model][tag])


def _mapping_for(tag):
    return source_to_classification if tag == "semantic_whole" else source_to_classification_wiki


# ---------------------------------------------------------------------------
# 1b. Query cleaning rule  (IDENTICAL to the trimming script used for the later datasets)
#     A query is dropped if it is <= 10 characters, or a single alphabetic word, or a single number.
# ---------------------------------------------------------------------------

QUERY_FILTER = True          # default for load_all(); switch off only to reproduce pre-cleaning results
CACHE_VERSION = 4            # bump => every cache built by an older version is rebuilt automatically


def query_filter_reason(text):
    """None if the query is kept, otherwise why it is removed (same logic as should_delete())."""
    if not isinstance(text, str):
        return "not a string"
    t = text.strip()
    if len(t) <= 10:
        return "too short (<= 10 characters)"
    tokens_ = t.split()
    if len(tokens_) == 1:
        tok = tokens_[0].strip()
        if re.fullmatch(r"[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF]+", tok):
            return "single word"
        if re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
            return "single number"
    return None


def should_delete_query(text):
    return query_filter_reason(text) is not None


def _apply_query_filter(df, query_col="query_text"):
    """(kept, removed) - `removed` has the query text, the reason and the dataset."""
    reasons = df[query_col].map(query_filter_reason)
    bad = reasons.notna()
    removed = df.loc[bad, [query_col, "Source_Dataset"]].rename(columns={query_col: "query_text"}).assign(reason=reasons[bad])
    return df.loc[~bad].copy(), removed


def _prep(df, tag, mapping, qf, query_col="query_text"):
    """annotate -> (optional) query filter -> de-duplicate.  Returns (frame, stats, removed)."""
    a = _annotate(df, tag, mapping, query_col=query_col)
    n_raw = len(a)
    removed = pd.DataFrame(columns=["query_text", "Source_Dataset", "reason"])
    if qf:
        a, removed = _apply_query_filter(a, query_col)
    n_filtered = n_raw - len(a)
    a = _dedup(a, tag)
    return a, dict(rows_raw=n_raw, removed_by_query_filter=n_filtered, rows_after_dedup=len(a)), removed


def load_query_metadata(query_filter=None):
    """Triples input -> tripleCount / depth / query_entity per (Source_Dataset, Query_ID).
    Same source as resultsCombined.ipynb cells 81-87 (the 'sentence' column is the query)."""
    qf = QUERY_FILTER if query_filter is None else query_filter
    d = PATHS["triples_dir"]
    files = sorted(Path(d).glob("*.jsonl"))
    if not files:
        print(f"WARNING: no triples files in {d}; tripleCount/depth will be missing.")
        return pd.DataFrame(columns=["Source_Dataset", "Query_ID", "tripleCount", "depth", "query_entity"]), {}, None
    df = pd.concat([_read_jsonl(f).assign(source_file=f.name) for f in files], ignore_index=True)
    df["tripleCount"] = df["triples"].apply(lambda t: len(t) if isinstance(t, list) else np.nan)
    df, stats, removed = _prep(df, "triples", source_to_classification, qf, query_col="sentence")
    keep = ["Source_Dataset", "_normalized_query", "tripleCount"]
    for c in ("depth", "query_entity", "parent_entity"):
        if c in df.columns:
            keep.append(c)
    out = df[keep].rename(columns={"_normalized_query": "Query_ID"})
    return out, stats, removed


def _flatten(df, retr_col, ent_col, retrieval_name, k=3):
    """One row per (query, rank).  Similarity/sentence come from the retrieval list,
    labels/justification from the entailment list (same position), like the original notebook."""
    rows = []
    has_ent = ent_col in df.columns
    for ds, qid, qtext, matches, ents in zip(
        df["Source_Dataset"], df["_normalized_query"], df["query_text"],
        df[retr_col], df[ent_col] if has_ent else [None] * len(df),
    ):
        if not isinstance(matches, list):
            continue
        ents = ents if isinstance(ents, list) else []
        for pos, m in enumerate(matches[:k]):
            if not isinstance(m, dict):
                continue
            e = ents[pos] if pos < len(ents) and isinstance(ents[pos], dict) else None
            raw = e.get("entailment") if e else None
            lab = parse_entailment(raw)
            rows.append((
                retrieval_name, ds, qid, qtext, pos + 1, m.get("score"), sentence_of(m),
                lab, SCORE_MAP.get(lab, np.nan), raw,
                e.get("nli_reasoning") if e else None,
                e.get("nli_final_output") if e else None,
                m.get("matched_terms"), doc_of(m),
            ))
    cols = ["Retrieval", "Source_Dataset", "Query_ID", "Query_Text", "Rank", "Similarity",
            "Retrieved_Sentence", "Entailment", "Score", "NLI_Raw", "Justification",
            "Final_Output", "Matched_Terms", "Doc_ID"]
    out = pd.DataFrame(rows, columns=cols)
    out["Corpus"] = CORPUS_OF[retrieval_name]
    return out


def _restrict(df, keys):
    """Keep only rows whose (Source_Dataset, Query_ID) is in `keys` (a DataFrame with those two columns)."""
    if keys is None or df.empty:
        return df
    return df.merge(keys[KEY].drop_duplicates(), on=KEY, how="inner")


KEY = ["Source_Dataset", "Query_ID"]


def _source_fingerprint(model):
    """Hash of (path, size, mtime) of every input file the tables are built from.  If a job added rows
    since the cache was built, the fingerprint changes and the cache is rebuilt automatically."""
    files = []
    for d in PATHS["wiki_retrieval_dirs"]:
        files += [d / f for f in PATHS["wiki_retrieval_files"].values()]
    files.append(PATHS["whole_dir"] / PATHS["whole_reranked"])
    for tag in ("semantic", "kgram", "tfidf"):
        for group in ("wiki_entailment", "wiki_entailment_concat"):
            files += sorted(Path(PATHS[group][model][tag]).glob("*.jsonl"))
    files += sorted(PATHS["whole_dir"].glob(PATHS["whole_nli_glob"][model]))
    files += sorted(PATHS["whole_dir"].glob(PATHS["whole_nli_concat_glob"][model]))
    files += sorted(Path(PATHS["triples_dir"]).glob("*.jsonl"))
    items = sorted((str(f.resolve()), f.stat().st_size, int(f.stat().st_mtime)) for f in files if f.exists())
    return hashlib.sha1(json.dumps(items).encode()).hexdigest()[:16]


def load_all(model="qwen", cache_dir="cache", refresh=False, restrict_common=True, query_filter=None):
    """
    Build the analysis tables (cached as pickles in `cache_dir`; rebuilt automatically when the
    code version or the settings change).

    ONE common query universe: the cleaning rule (`query_filter`) is applied to EVERY source, then
    only queries present in ALL four retrieval sources are kept - in the match table, in the
    concatenated-NLI table and everywhere else.  NLI rows that are merely UNPARSED stay in (label
    NaN); the audit table shows queries for which an NLI source has no row at all.

    Returns dict with
      long, concat, queries      the analysis tables (all restricted to the common universe)
      common_keys                DataFrame(Source_Dataset, Query_ID) of the universe
      audit                      per-source row counts, removed / missing queries
      removed                    the distinct query texts removed by the cleaning rule
    """
    qf = QUERY_FILTER if query_filter is None else bool(query_filter)
    meta = dict(version=CACHE_VERSION, query_filter=qf, restrict_common=bool(restrict_common),
                sources=_source_fingerprint(model))
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    names = ("long", "concat", "queries", "audit", "removed", "common_keys")
    files = {n: cache / f"{n}_{model}.pkl" for n in names}
    f_meta = cache / f"meta_{model}.json"
    if not refresh and f_meta.exists() and all(f.exists() for f in files.values()):
        if json.loads(f_meta.read_text()) == meta:
            print(f"Loaded cached tables from {cache}/ (use refresh=True to rebuild)")
            return {n: pd.read_pickle(f) for n, f in files.items()}
        print("Cache is out of date (code version, settings, or the source files changed since it was built) -> rebuilding ...")

    print(f"Building tables for model='{model}' (query cleaning rule: {'ON' if qf else 'OFF'}) ...")
    retr, ent, cat = {}, {}, {}
    audit, removed_parts = [], []

    def log(source, stats, removed):
        audit.append(dict(source=source, **stats))
        if removed is not None and len(removed):
            removed_parts.append(removed.assign(source=source))

    for tag, (name, _corpus) in RETRIEVALS.items():
        if tag == "semantic_whole":
            r = pd.read_json(PATHS["whole_dir"] / PATHS["whole_reranked"], lines=True)
        else:
            r = _load_wiki_retrieval(tag)
        retr[tag], st, rm = _prep(r, tag, _mapping_for(tag), qf)
        log(f"retrieval: {name}", st, rm)
    for tag, (name, _corpus) in RETRIEVALS.items():
        e = _load_entailment_frame(tag, model)
        if e.empty:
            print(f"  [{tag}] no entailment files found for model '{model}'")
            ent[tag] = None
        else:
            ent[tag], st, rm = _prep(e, tag, _mapping_for(tag), qf)
            log(f"NLI: {name}", st, rm)
        c = _load_concat_frame(tag, model)
        if not c.empty:
            cat[tag], st, rm = _prep(c, tag, _mapping_for(tag), qf)
            log(f"concat NLI: {name}", st, rm)

    keyset = lambda f: set(zip(f.Source_Dataset, f._normalized_query))
    ret_keys = {tag: keyset(f) for tag, f in retr.items()}
    union = set.union(*ret_keys.values())
    common = set.intersection(*ret_keys.values()) if restrict_common else union
    print(f"  query universe: {len(common):,} queries in ALL retrieval sources "
          f"(union {len(union):,}; {len(union) - len(common):,} dropped because a retrieval source lacks them)")
    common_df = pd.DataFrame(sorted(common), columns=KEY)

    # ---- audit table -----------------------------------------------------------------------------------------
    names_of = {f"retrieval: {n}": ret_keys[t] for t, (n, _c) in RETRIEVALS.items()}
    for t, (n, _c) in RETRIEVALS.items():
        if ent.get(t) is not None: names_of[f"NLI: {n}"] = keyset(ent[t])
        if t in cat: names_of[f"concat NLI: {n}"] = keyset(cat[t])
    for row in audit:
        ks = names_of.get(row["source"])
        if ks is None: continue
        row["distinct_queries"] = len(ks)
        if row["source"].startswith("retrieval"):
            row["missing_vs_union"] = len(union - ks)          # rows literally missing from this retrieval source
        else:
            row["common_queries_without_row"] = len(common - ks)   # no NLI row at all (NOT the same as UNPARSED)
        row["in_common_universe"] = len(ks & common)

    # ---- match table -----------------------------------------------------------------------------------------
    longs = []
    for tag, (name, _corpus) in RETRIEVALS.items():
        r = retr[tag]
        rcol = _match_col(r)
        base = r[["Source_Dataset", "_normalized_query", "query_text", rcol]].copy()
        if ent[tag] is not None:
            ecol = _match_col(ent[tag])
            e = ent[tag][["Source_Dataset", "_normalized_query", ecol]].rename(columns={ecol: "_ent_matches"})
            base = base.merge(e, on=["Source_Dataset", "_normalized_query"], how="left", validate="one_to_one")
        else:
            base["_ent_matches"] = None
        base = base.merge(common_df.rename(columns={"Query_ID": "_normalized_query"}), on=["Source_Dataset", "_normalized_query"], how="inner")
        longs.append(_flatten(base, rcol, "_ent_matches", name))
        print(f"  {name}: {len(longs[-1]):,} match rows")
    df_long = pd.concat(longs, ignore_index=True)

    # ---- concatenated-NLI table (restricted to the SAME universe) --------------------------------------------
    concats = []
    for tag, (name, _c) in RETRIEVALS.items():
        if tag not in cat:
            continue
        c = cat[tag]
        c["Concat_Category"] = c["entailment"].map(parse_entailment)
        keep = c[["Source_Dataset", "_normalized_query", "entailment", "Concat_Category"]
                 + (["nli_reasoning"] if "nli_reasoning" in c.columns else [])].copy()
        keep = keep.rename(columns={"_normalized_query": "Query_ID", "entailment": "Concat_Raw", "nli_reasoning": "Concat_Reasoning"})
        keep = _restrict(keep, common_df)
        keep["Concat_Score"] = keep["Concat_Category"].map(SCORE_MAP)
        keep["Retrieval"] = name
        concats.append(keep)
    df_concat = pd.concat(concats, ignore_index=True) if concats else pd.DataFrame(
        columns=["Source_Dataset", "Query_ID", "Concat_Raw", "Concat_Category", "Concat_Score", "Retrieval"])

    # ---- query metadata (tripleCount, depth) ------------------------------------------------------------------
    df_q, st, rm = load_query_metadata(qf)
    if st:
        log("triples input (metadata)", st, rm)
        audit[-1]["distinct_queries"] = len(df_q)
        audit[-1]["common_queries_without_row"] = len(common - set(zip(df_q.Source_Dataset, df_q.Query_ID)))
        audit[-1]["in_common_universe"] = len(set(zip(df_q.Source_Dataset, df_q.Query_ID)) & common)
    df_q = _restrict(df_q, common_df)

    df_audit = pd.DataFrame(audit)
    removed = (pd.concat(removed_parts, ignore_index=True) if removed_parts else
               pd.DataFrame(columns=["query_text", "Source_Dataset", "reason", "source"]))
    removed_summary = (removed.groupby(["reason", "query_text"]).agg(
        n_rows=("source", "size"), n_datasets=("Source_Dataset", "nunique"),
        sources=("source", lambda s: len(set(s)))).reset_index().sort_values(["reason", "n_rows"], ascending=[True, False])
        if len(removed) else removed)

    out = dict(long=df_long, concat=df_concat, queries=df_q, audit=df_audit, removed=removed_summary, common_keys=common_df)
    for n, f in files.items():
        out[n].to_pickle(f)
    f_meta.write_text(json.dumps(meta))
    print(f"Cached to {cache}/")
    return out


def load_entailment_table(model, retrievals=None, k=3, keys=None, query_filter=None):
    """Entailment-only table (no retrieval join) for model comparison: one row per
    (retrieval, dataset, query, rank) with the model's label.  Pass keys=data['common_keys'] to
    restrict to the common query universe.  Returns an empty frame if the model's output does not exist."""
    qf = QUERY_FILTER if query_filter is None else query_filter
    out = []
    for tag, (name, _c) in RETRIEVALS.items():
        if retrievals and name not in retrievals:
            continue
        e = _load_entailment_frame(tag, model)
        if e.empty:
            continue
        e, _st, _rm = _prep(e, tag, _mapping_for(tag), qf)
        col = _match_col(e)
        rows = []
        for ds, qid, ents in zip(e.Source_Dataset, e._normalized_query, e[col]):
            if not isinstance(ents, list):
                continue
            for pos, m in enumerate(ents[:k]):
                if not isinstance(m, dict):
                    continue
                raw = m.get("entailment")
                lab = parse_entailment(raw)
                rows.append((name, ds, qid, pos + 1, raw, lab, SCORE_MAP.get(lab, np.nan),
                             m.get("nli_reasoning"), m.get("score")))
        out.append(pd.DataFrame(rows, columns=["Retrieval", "Source_Dataset", "Query_ID", "Rank",
                                               "NLI_Raw", "Entailment", "Score", "Justification",
                                               "Similarity"]))
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return _restrict(res, keys)


def load_concat_table(model, keys=None, query_filter=None):
    qf = QUERY_FILTER if query_filter is None else query_filter
    cs = []
    for tag, (name, _c) in RETRIEVALS.items():
        c = _load_concat_frame(tag, model)
        if c.empty:
            continue
        c, _st, _rm = _prep(c, tag, _mapping_for(tag), qf)
        c["Concat_Category"] = c["entailment"].map(parse_entailment)
        keep = c[["Source_Dataset", "_normalized_query", "entailment", "Concat_Category"]].rename(
            columns={"_normalized_query": "Query_ID", "entailment": "Concat_Raw"})
        keep["Concat_Score"] = keep["Concat_Category"].map(SCORE_MAP)
        keep["Retrieval"] = name
        cs.append(keep)
    return _restrict(pd.concat(cs, ignore_index=True), keys) if cs else pd.DataFrame()


def universe_report(data, show=True):
    """One-glance health check of the query universe, from the audit table: queries that a retrieval
    source lacks (dropped from the universe) and universe queries for which an NLI / concat file has NO
    row at all (the job never produced one - different from UNPARSED, which still has a row)."""
    a = data["audit"].to_dict("records")
    n = len(data["common_keys"])
    issues = []
    for r in a:
        for col, what in (("missing_vs_union", "queries missing from this retrieval source (therefore dropped from the universe)"),
                          ("common_queries_without_row", "universe queries with NO row in this source")):
            v = r.get(col)
            if v is not None and pd.notna(v) and v > 0:
                issues.append(dict(source=r["source"], issue=what, queries=int(v), share_pct=100 * v / n))
    out = pd.DataFrame(issues, columns=["source", "issue", "queries", "share_pct"])
    if show:
        print(f"query universe: {n:,} queries, identical for every retrieval method.")
        if out.empty:
            print("  no gaps: every source has a row for every universe query.")
        for r in out.itertuples(index=False):
            print(f"  ! {r.source}: {r.queries:,} {r.issue} = {r.share_pct:.4f} % of the universe")
        if len(out):
            print("  (ftd.list_missing_queries(data, '<retrieval name>') shows which queries are affected)")
    return out


def list_missing_queries(data, retrieval, limit=25):
    """Universe queries for which the concatenated-NLI output of `retrieval` has no row."""
    have = data["concat"].loc[data["concat"].Retrieval == retrieval, ["Source_Dataset", "Query_ID"]]
    miss = data["common_keys"].merge(have.assign(_h=1), on=["Source_Dataset", "Query_ID"], how="left")
    miss = miss[miss._h.isna()].drop(columns="_h")
    txt = data["long"].drop_duplicates(["Source_Dataset", "Query_ID"])[["Source_Dataset", "Query_ID", "Query_Text"]]
    return miss.merge(txt, on=["Source_Dataset", "Query_ID"], how="left").head(limit)


def coverage_table(reference, other, by=("Retrieval", "Source_Dataset"),
                   keys=("Retrieval", "Source_Dataset", "Query_ID", "Rank"), min_coverage=0.99):
    """How much of `reference` (e.g. all Qwen pairs) has a row in `other` (e.g. the Gemma output so far)?
    One row per cell of `by`: n_ref, n_other, coverage, complete (coverage >= min_coverage).
    A row counts as covered even if its label is UNPARSED - this measures rows that DO NOT EXIST YET
    (job still running / not started), not parse failures.  Cells absent from `other` get coverage 0."""
    keys, by = list(keys), list(by)
    ref = reference[keys].drop_duplicates()
    oth = other[keys].drop_duplicates().assign(_has=1) if len(other) else pd.DataFrame(columns=keys + ["_has"])
    m = ref.merge(oth, on=keys, how="left")
    out = m.groupby(by).agg(n_ref=("_has", "size"), n_other=("_has", lambda s: int(s.notna().sum())))
    out["coverage"] = out.n_other / out.n_ref
    out["complete"] = out.coverage >= min_coverage
    return out


# ---------------------------------------------------------------------------
# 2. Text features (cheap, regex-based proxies - say so in the thesis)
# ---------------------------------------------------------------------------

_STOP = set("""a an the of in on at to for from by with and or but nor so as is are was were be been being
has have had do does did this that these those it its it's his her their he she they them which who whom whose
what when where while than then there here also not no into onto over under after before during between about
against up down out off again further once only own same such too very can will just should would could may
might must shall""".split())

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")
_YEAR = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_MONTH = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|"
                    r"November|December)\b")
_NEG = re.compile(r"\b(?:not|no|never|none|neither|nor|without|cannot|nobody|nothing|nowhere|"
                  r"\w+n't)\b", re.I)
_CAPSPAN = re.compile(r"\b[A-Z][\w'-]*(?:\s+(?:of|the|de|von|van|und|and)\s+[A-Z][\w'-]*|\s+[A-Z][\w'-]*)*")
_SENT_START_STOP = {"The", "A", "An", "In", "On", "At", "It", "He", "She", "They", "This", "That",
                    "These", "Those", "His", "Her", "Their", "Its", "As", "By", "For", "From", "Of"}


def tokens(text):
    return _TOKEN.findall(str(text).lower()) if text is not None else []


def content_tokens(text):
    return [t for t in tokens(text) if t not in _STOP and not t.isdigit()]


def numbers_in(text):
    """Set of normalised numeric strings ('1,200' -> '1200', '12.0%' -> '12.0%')."""
    if text is None:
        return set()
    return {n.replace(",", "") for n in _NUM.findall(str(text))}


def entities_in(text):
    """Heuristic named-entity proxy: capitalised spans, minus sentence-initial function words."""
    if text is None:
        return set()
    text = str(text)
    out = set()
    for m in _CAPSPAN.finditer(text):
        span = m.group(0).strip()
        if span in _SENT_START_STOP:
            continue
        if m.start() == 0 and " " not in span and span in _SENT_START_STOP:
            continue
        out.add(span.casefold())
    return out


def query_flags(text):
    """Query-level flags used for the numeric/entity-sensitivity analysis."""
    t = "" if text is None else str(text)
    ents = entities_in(t)
    return dict(
        has_year=bool(_YEAR.search(t)),
        has_month=bool(_MONTH.search(t)),
        has_number=bool(_NUM.search(t)),
        n_numbers=len(numbers_in(t)),
        n_entities=len(ents),
        multi_entity=len(ents) >= 2,
        has_negation=bool(_NEG.search(t)),
        q_len_tok=len(tokens(t)),
    )


def pair_features(query, sentence):
    """Overlap features between a query and a retrieved sentence."""
    q, s = ("" if query is None else str(query)), ("" if sentence is None else str(sentence))
    qc, sc = set(content_tokens(q)), set(content_tokens(s))
    inter = qc & sc
    qn, sn = numbers_in(q), numbers_in(s)
    qe, se = entities_in(q), entities_in(s)
    s_chars = max(len(s), 1)
    alpha = sum(ch.isalpha() for ch in s)
    digit = sum(ch.isdigit() for ch in s)
    return dict(
        s_len_tok=len(tokens(s)),
        q_len_tok=len(tokens(q)),
        jaccard=len(inter) / len(qc | sc) if (qc | sc) else 0.0,
        q_cov=len(inter) / len(qc) if qc else np.nan,   # share of query content words found in sentence
        s_cov=len(inter) / len(sc) if sc else np.nan,   # share of sentence content words found in query
        n_shared_terms=len(inter),
        q_numbers=len(qn), s_numbers=len(sn), shared_numbers=len(qn & sn),
        missing_numbers=len(qn - sn),                    # query numbers NOT supported by the sentence
        extra_numbers=len(sn - qn),
        number_conflict=bool(qn and sn and not (qn & sn)),
        shared_entities=len(qe & se), q_entities=len(qe), missing_entities=len(qe - se),
        neg_q=bool(_NEG.search(q)), neg_s=bool(_NEG.search(s)),
        neg_mismatch=bool(_NEG.search(q)) != bool(_NEG.search(s)),
        s_alpha_ratio=alpha / s_chars, s_digit_ratio=digit / s_chars,
    )


def add_pair_features(df, query_col="Query_Text", sentence_col="Retrieved_Sentence"):
    feats = pd.DataFrame([pair_features(q, s) for q, s in zip(df[query_col], df[sentence_col])],
                         index=df.index)
    drop = [c for c in feats.columns if c in df.columns]
    return pd.concat([df.drop(columns=drop), feats], axis=1)


def add_query_flags(df, query_col="Query_Text"):
    flags = pd.DataFrame([query_flags(q) for q in df[query_col]], index=df.index)
    drop = [c for c in flags.columns if c in df.columns]
    return pd.concat([df.drop(columns=drop), flags], axis=1)


# ---------------------------------------------------------------------------
# 3. Statistics
# ---------------------------------------------------------------------------

def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a proportion (vectorised over k, n)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z ** 2 / n
        centre = (p + z ** 2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def make_bins(series, edges=None, labels=("low", "medium", "high")):
    """Bin a numeric series into len(labels) groups. `edges` = the (len(labels)-1) inner cut points;
    default: tertiles of the series itself.  Returns (binned series, edges used)."""
    s = pd.Series(series)
    if edges is None:
        qs = np.linspace(0, 1, len(labels) + 1)[1:-1]
        edges = list(s.dropna().quantile(qs))
    cuts = [-np.inf] + list(edges) + [np.inf]
    return pd.cut(s, bins=cuts, labels=list(labels)), list(edges)


def cluster_bootstrap_spearman(x, y, clusters, n_boot=500, seed=0):
    """Spearman rho with a CLUSTER bootstrap CI (resampling whole queries, because the 3 matches
    of one query are not independent).  Ranks are computed once on the full data (standard
    shortcut); each resample then only needs per-cluster sufficient statistics => fast."""
    d = pd.DataFrame({"x": x, "y": y, "c": clusters}).dropna()
    if len(d) < 10 or d.x.nunique() < 2 or d.y.nunique() < 2:
        return np.nan, np.nan, np.nan, len(d)
    d["rx"], d["ry"] = d.x.rank(), d.y.rank()
    d["rxx"], d["ryy"], d["rxy"] = d.rx ** 2, d.ry ** 2, d.rx * d.ry
    g = d.groupby("c")[["rx", "ry", "rxx", "ryy", "rxy"]].sum()
    g["n"] = d.groupby("c").size()
    S = g[["n", "rx", "ry", "rxx", "ryy", "rxy"]].to_numpy()

    def rho(s):
        n, sx, sy, sxx, syy, sxy = s
        num = n * sxy - sx * sy
        den = np.sqrt(max(n * sxx - sx ** 2, 0) * max(n * syy - sy ** 2, 0))
        return num / den if den > 0 else np.nan

    point = rho(S.sum(0))
    rng = np.random.default_rng(seed)
    boots = [rho(S[rng.integers(0, len(S), len(S))].sum(0)) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, lo, hi, len(d)


def confusion(a, b, labels=LABELS):
    """3x3 confusion counts (rows = a, cols = b)."""
    idx = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        if x in idx and y in idx:
            C[idx[x], idx[y]] += 1
    return C


def kappa_from_confusion(C, weights=None):
    """Cohen's kappa. weights=None (unweighted) or 'linear' (ordinal labels)."""
    C = np.asarray(C, float)
    n = C.sum()
    if n == 0:
        return np.nan
    k = C.shape[0]
    i, j = np.indices((k, k))
    W = np.zeros((k, k)) if weights is None else (np.abs(i - j) / (k - 1))
    po = (W * C).sum() / n if weights else 1 - np.trace(C) / n
    # expected disagreement under independence
    E = np.outer(C.sum(1), C.sum(0)) / n
    pe = (W * E).sum() / n if weights else 1 - np.trace(E) / n
    return 1 - po / pe if pe > 0 else np.nan


def cluster_bootstrap_kappa(df, a, b, cluster_cols, weights=None, n_boot=500, seed=0, labels=LABELS):
    """Kappa between columns a and b with a cluster bootstrap CI (clusters = queries)."""
    d = df[[a, b] + list(cluster_cols)].dropna()
    d = d[d[a].isin(labels) & d[b].isin(labels)]
    if d.empty:
        return np.nan, np.nan, np.nan, 0
    idx = {l: i for i, l in enumerate(labels)}
    d = d.assign(_i=d[a].map(idx), _j=d[b].map(idx))
    key = d[list(cluster_cols)].astype(str).agg("|".join, axis=1)
    codes, _ = pd.factorize(key)
    k = len(labels)
    flat = codes * k * k + d["_i"].to_numpy() * k + d["_j"].to_numpy()
    n_clusters = codes.max() + 1
    M = np.bincount(flat, minlength=n_clusters * k * k).reshape(n_clusters, k, k).astype(float)
    point = kappa_from_confusion(M.sum(0), weights)
    rng = np.random.default_rng(seed)
    boots = [kappa_from_confusion(M[rng.integers(0, n_clusters, n_clusters)].sum(0), weights)
             for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, lo, hi, len(d)


def cluster_bootstrap_stat(df, cluster_cols, stat_fn, n_boot=200, seed=0):
    """Generic cluster bootstrap: resample whole clusters (e.g. queries) with replacement and
    evaluate stat_fn(resampled_df).  Returns (point_estimate, ci_low, ci_high)."""
    groups = list(df.groupby(list(cluster_cols), sort=False).indices.values())
    rng = np.random.default_rng(seed)
    point = stat_fn(df)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        boots.append(stat_fn(df.iloc[idx]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, lo, hi


def partial_spearman(df, x, y, controls=()):
    """Spearman correlation of x and y after regressing the RANKS of `controls` out of both
    (partial rank correlation).  Returns (rho, n)."""
    controls = list(controls)
    d = df[[x, y] + controls].dropna()
    if len(d) < 10 or d[x].nunique() < 2 or d[y].nunique() < 2:
        return np.nan, len(d)
    R = d.rank()
    Z = np.column_stack([np.ones(len(R))] + [R[c].to_numpy() for c in controls])

    def resid(v):
        b, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ b

    rx, ry = resid(R[x].to_numpy()), resid(R[y].to_numpy())
    if rx.std() == 0 or ry.std() == 0:
        return np.nan, len(d)
    return float(np.corrcoef(rx, ry)[0, 1]), len(d)


def terms_str(x, limit=12):
    """Matched terms of a sparse match as a short string (list / dict / str / None tolerated)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, dict):
        x = list(x.keys())
    if isinstance(x, (list, tuple, set)):
        items = [str(i) for i in x]
        return ", ".join(items[:limit]) + (" …" if len(items) > limit else "")
    return str(x)[:200]


# ---------------------------------------------------------------------------
# 4. Stratified sampling with overlapping strata
# ---------------------------------------------------------------------------

def stratified_sample(cases, strata, quotas, group_col="Retrieval", seed=42, exclude_ids=(), keep=None):
    """
    Draw a sample with per-(group, stratum) quotas from `cases` (one row per case, column case_id).

    strata : {name: boolean mask (aligned with cases.index)}, in PRIORITY order (rarest first).
    quotas : {name: n per group}.
    keep   : optional {case_id: primary_stratum} of cases that are ALREADY in the sample (e.g. already
             annotated).  They are kept, count towards the quota of their stratum, and only the
             shortfall is drawn.  A stratum name of 'legacy' = kept but counts towards no quota.

    Every stratum draws its OWN quota from the cases that are not yet in the sample, so quota 8
    means 8 cases for that stratum (if enough are eligible).  Strata may overlap: a drawn case keeps
    the tags of ALL strata it belongs to (column `strata`); `primary_stratum` is the one it was drawn for.

    Note on base rates: the sample over-represents rare/hard cases ON PURPOSE.  Only the cases
    whose primary_stratum is 'random_baseline' are (approximately) a uniform sample of the
    population - use those, not the whole sample, if you want to quote population shares.
    """
    rng = np.random.default_rng(seed)
    exclude_ids = set(exclude_ids)
    keep = {c: s for c, s in (keep or {}).items() if c in set(cases.case_id)}
    picked, report = [], []
    for grp, gdf in cases.groupby(group_col, sort=False):
        gids = set(gdf.case_id)
        kept_here = {c: s for c, s in keep.items() if c in gids}
        chosen = set(kept_here)
        picked += list(kept_here.items())
        for name, mask in strata.items():
            elig = gdf[mask.reindex(gdf.index).fillna(False).to_numpy()]
            elig = elig[~elig.case_id.isin(exclude_ids)]
            have = sum(1 for s in kept_here.values() if s == name)
            pool = elig[~elig.case_id.isin(chosen)]
            need = max(quotas.get(name, 0) - have, 0)
            take = pool.sample(n=min(need, len(pool)), random_state=int(rng.integers(0, 2 ** 31 - 1)))
            for cid in take.case_id:
                chosen.add(cid)
                picked.append((cid, name))
            report.append(dict(group=grp, stratum=name, eligible=len(elig), quota=quotas.get(name, 0),
                               kept=have, drawn=len(take), short_by=max(quotas.get(name, 0) - have - len(take), 0)))
        n_legacy = sum(1 for s in kept_here.values() if s == "legacy")
        if n_legacy:
            report.append(dict(group=grp, stratum="legacy", eligible=np.nan, quota=0, kept=n_legacy, drawn=0, short_by=0))
    primary = dict(picked)
    sample = cases[cases.case_id.isin(primary)].copy()
    sample["primary_stratum"] = sample.case_id.map(primary)
    sample["strata"] = [
        "|".join(n for n, m in strata.items() if bool(m.get(i, False))) for i in sample.index
    ]
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle: no ordering bias
    return sample, pd.DataFrame(report)


def refresh_sample(old_sample, cases, strata, quotas, group_col="Retrieval", seed=42):
    """
    Re-validate a FROZEN sample against a rebuilt case table (e.g. after the query-cleaning rule
    removed queries) WITHOUT throwing the annotation work away.

      * old cases that still exist in `cases` are KEPT (their data is refreshed from `cases`);
        annotations are keyed by case_id, so they stay valid automatically
      * if a kept case no longer satisfies the stratum it was drawn for (cut points moved slightly),
        it stays in the sample as primary_stratum='legacy' (still annotated, counts towards no quota)
      * old cases that no longer exist (their query was cleaned away) are returned in `removed`
      * only the SHORTFALL per stratum is drawn anew (the old cases are never re-drawn)

    Returns (sample, report, removed).
    """
    exist = set(cases.case_id)
    removed = old_sample[~old_sample.case_id.isin(exist)].copy()
    kept_old = old_sample[old_sample.case_id.isin(exist)]
    pos = {c: i for i, c in zip(cases.index, cases.case_id)}
    keep = {}
    for cid, prim in zip(kept_old.case_id, kept_old.primary_stratum):
        m = strata.get(prim)
        keep[cid] = prim if (m is not None and bool(m.get(pos[cid], False))) else "legacy"
    sample, report = stratified_sample(cases, strata, quotas, group_col=group_col, seed=seed, keep=keep)
    return sample, report, removed


def freeze_or_refresh_sample(sample_pkl, cases, strata, quotas, ann_csv=None, group_col="Retrieval", seed=42,
                             resample=False, refresh=True, post=None):
    """
    The one entry point the notebooks use for their annotation sample.

      * no frozen sample yet (or resample=True)  -> draw a new stratified sample and freeze it
      * frozen sample exists, refresh=False      -> use it unchanged
      * frozen sample exists, refresh=True       -> re-validate it against the CURRENT case table
        (see refresh_sample): annotated cases that are still valid are kept, cases whose query was
        cleaned away are set aside (old sample + removed cases are backed up next to the pickle) and
        only the shortfall is drawn anew.

    `post(sample)` can add columns that are not part of `cases` (e.g. the match lists for the card).
    Returns (sample, report).
    """
    sample_pkl = Path(sample_pkl)
    post = post or (lambda d: d)
    ann = (pd.read_csv(ann_csv, dtype=str).fillna("") if ann_csv and Path(ann_csv).exists()
           else pd.DataFrame(columns=["case_id"]))
    done = set(ann.case_id)

    if resample or not sample_pkl.exists():
        sample, report = stratified_sample(cases, strata, quotas, group_col=group_col, seed=seed)
        sample = post(sample)
        sample.to_pickle(sample_pkl)
        print(f"Drew a new sample of {len(sample)} cases -> {sample_pkl}")
        return sample, report

    old = pd.read_pickle(sample_pkl)
    if not refresh:
        print(f"Loaded FROZEN sample: {len(old)} cases from {sample_pkl} (refresh disabled)")
        return old, None

    new, report, removed = refresh_sample(old, cases, strata, quotas, group_col=group_col, seed=seed)
    new = post(new)
    old_ids, new_ids = set(old.case_id), set(new.case_id)
    changed = old_ids != new_ids
    if changed:
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        backup = sample_pkl.with_name(f"{sample_pkl.stem}_backup_{stamp}.pkl")
        old.to_pickle(backup)
        removed_csv = None
        if len(removed):
            removed_csv = sample_pkl.with_name(f"{sample_pkl.stem}_removed_cases_{stamp}.csv")
            (removed.drop(columns=[c for c in ("matches",) if c in removed.columns])
             .merge(ann, on="case_id", how="left").to_csv(removed_csv, index=False))
    new.to_pickle(sample_pkl)

    kept = old_ids & new_ids
    print("Frozen sample re-validated against the current query universe:" if changed
          else "Frozen sample re-validated: nothing changed (data refreshed in place).")
    print(f"  kept                 : {len(kept):>4}   (already annotated: {len(kept & done)})")
    print(f"  removed (query gone) : {len(removed):>4}   (had been annotated: {len(set(removed.case_id) & done)})"
          + (f"  -> {removed_csv.name}" if changed and len(removed) else ""))
    print(f"  newly drawn          : {len(new_ids - old_ids):>4}")
    print(f"  legacy               : {int((new.primary_stratum == 'legacy').sum()):>4}   (annotated, but no longer in the stratum they were drawn for; count towards no quota)")
    print(f"  STILL TO ANNOTATE    : {len(new_ids - done):>4} of {len(new)}")
    if changed:
        print(f"  (previous sample backed up as {backup.name})")
    return new, report


def make_case_id(*parts):
    import hashlib
    return hashlib.sha1("||".join(map(str, parts)).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 5. HTML rendering + annotation UI
# ---------------------------------------------------------------------------

def esc(x):
    return _html.escape("" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))


def highlight_pair(query, sentence):
    """Return the sentence as HTML: shared content words <mark>, numbers coloured
    (green = also in query, red = NOT in query), so mismatches jump out."""
    q_tokens = set(content_tokens(query))
    q_nums = numbers_in(query)
    out, last = [], 0
    sentence = "" if sentence is None else str(sentence)
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?%?|[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", sentence):
        out.append(esc(sentence[last:m.start()]))
        w = m.group(0)
        if w[0].isdigit():
            ok = w.replace(",", "") in q_nums
            colour = "#1a7f37" if ok else "#cf222e"
            out.append(f'<b style="color:{colour}">{esc(w)}</b>')
        elif w.lower() in q_tokens and w.lower() not in _STOP:
            out.append(f'<mark>{esc(w)}</mark>')
        else:
            out.append(esc(w))
        last = m.end()
    out.append(esc(sentence[last:]))
    return "".join(out)


_LABEL_COLOUR = {"Entailment": "#1a7f37", "Neutral": "#9a6700", "Contradiction": "#cf222e"}


def label_badge(label, raw=None):
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return f'<span style="color:#888">[{esc(raw) or "n/a"}]</span>'
    return f'<b style="color:{_LABEL_COLOUR.get(label, "#555")}">{esc(label)}</b>'


def render_case_html(case, reveal=False, show_reasoning=True, reasoning_chars=1800, extra_rows=()):
    """
    Generic renderer. `case` needs: Query_Text, Source_Dataset, Retrieval and `matches`
    (list of dicts: rank, sim, sentence, label, label_raw, justification[, label_2]).
    Optional: tripleCount, depth, concat_label, focus_rank, strata, slice.
    Model labels/justification are hidden unless reveal=True (blind annotation).
    """
    c = case
    meta = [f"<b>{esc(c.get('Retrieval'))}</b>", f"dataset {esc(c.get('Source_Dataset'))}"]
    for key, lab in (("tripleCount", "triples"), ("depth", "depth")):
        v = c.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            meta.append(f"{lab}: {esc(int(v) if float(v).is_integer() else v)}")
    h = ['<div style="font-family:sans-serif;max-width:1100px">',
         f'<div style="color:#555;font-size:12px">{" · ".join(meta)}</div>',
         f'<div style="margin:8px 0;padding:8px;background:#eef3fb;border-left:4px solid #3b6fd4">'
         f'<b>Query</b> (hypothesis): {esc(c.get("Query_Text"))}</div>']
    focus = c.get("focus_rank")
    h.append('<table style="border-collapse:collapse;width:100%;font-size:13px">'
             '<tr style="background:#f3f3f3"><th style="text-align:left;padding:4px">#</th>'
             '<th>score</th><th style="text-align:left">retrieved sentence (premise)</th>'
             + ('<th>NLI</th>' if reveal else '') + '</tr>')
    for m in c["matches"]:
        bg = "background:#fffbe6;" if focus is not None and m.get("rank") == focus else ""
        nli = ""
        if reveal:
            nli = f'<td style="padding:4px;white-space:nowrap">{label_badge(m.get("label"), m.get("label_raw"))}'
            if m.get("label_2"):
                nli += f'<br><span style="font-size:11px;color:#666">2nd model: {esc(m.get("label_2"))}</span>'
            nli += '</td>'
        h.append(f'<tr style="border-top:1px solid #ddd;{bg}"><td style="padding:4px;vertical-align:top">'
                 f'{esc(m.get("rank"))}</td><td style="padding:4px;vertical-align:top;white-space:nowrap">'
                 f'{m.get("sim", float("nan")):.3f}</td><td style="padding:4px">'
                 f'{highlight_pair(c.get("Query_Text"), m.get("sentence"))}'
                 + (f'<br><span style="color:#777;font-size:11px">matched terms: {esc(m.get("terms"))}</span>' if m.get("terms") else '')
                 + f'</td>{nli}</tr>')
    h.append("</table>")
    if reveal:
        if c.get("concat_label") is not None:
            h.append(f'<div style="margin-top:6px">Concatenated top-k NLI: {label_badge(c.get("concat_label"))}</div>')
        for extra in extra_rows:
            h.append(f'<div>{extra}</div>')
        if show_reasoning:
            fm = next((m for m in c["matches"] if m.get("rank") == (focus or 1)), c["matches"][0])
            just = fm.get("justification")
            if just:
                h.append('<details style="margin-top:6px"><summary>NLI reasoning (focus match)</summary>'
                         f'<div style="font-size:12px;color:#444;white-space:pre-wrap;padding:6px;'
                         f'background:#fafafa">{esc(str(just)[:reasoning_chars])}'
                         f'{"…" if len(str(just)) > reasoning_chars else ""}</div></details>')
    else:
        h.append('<div style="margin-top:6px;color:#888;font-size:12px">Model labels hidden '
                 '(blind mode) – tick “reveal model output” after you have formed your own judgement.</div>')
    h.append("</div>")
    return "".join(h)


class AnnotationSession:
    """
    Resumable annotation widget.  State lives in `out_csv` (one row per annotated case_id), so
    you can stop and re-run the cell at any time.

    Parameters
    ----------
    cases      DataFrame with a unique `case_id` (+ whatever `render_fn` needs)
    out_csv    where annotations are saved after every click
    categories list of (key, label, description) for the primary category
    render_fn  fn(case_row(dict), reveal(bool)) -> html string
    flags      list of (key, label) secondary yes/no flags
    human_label_options  e.g. ["Entailment","Neutral","Contradiction","Unsure"] or None to hide
    """

    def __init__(self, cases, out_csv, categories, render_fn, annotator="annotator",
                 flags=(), human_label_options=("Entailment", "Neutral", "Contradiction", "Unsure"),
                 human_label_title="My NLI judgement (rank-1 / focus match)", blind=True, title=""):
        assert cases.case_id.is_unique, "case_id must be unique"
        self.cases = cases.reset_index(drop=True)
        self.out_csv = Path(out_csv)
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.categories = list(categories)
        self.render_fn = render_fn
        self.annotator = annotator
        self.flags = list(flags)
        self.human_label_options = list(human_label_options) if human_label_options else None
        self.human_label_title = human_label_title
        self.blind = blind
        self.title = title
        self.records = {}
        if self.out_csv.exists():
            old = pd.read_csv(self.out_csv, dtype=str).fillna("")
            self.records = {r["case_id"]: r for r in old.to_dict("records")}
        self.idx = self._first_open()
        self._built = False

    # ---- state ----------------------------------------------------------
    def _first_open(self):
        for i, cid in enumerate(self.cases.case_id):
            if cid not in self.records:
                return i
        return max(len(self.cases) - 1, 0)

    def n_done(self):
        return sum(cid in self.records for cid in self.cases.case_id)

    def annotations_df(self):
        if not self.records:
            return pd.DataFrame(columns=["case_id", "annotator", "timestamp", "primary_category",
                                         "human_nli", "flags", "note"])
        return pd.DataFrame(self.records.values())

    def _write(self):
        df = self.annotations_df()
        tmp = self.out_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, self.out_csv)

    def save(self, category, human_nli="", flags_on=(), note="", reveal_used=False):
        cid = self.cases.loc[self.idx, "case_id"]
        self.records[cid] = dict(
            case_id=cid, annotator=self.annotator, timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
            primary_category=category, human_nli=human_nli or "", flags="|".join(flags_on),
            note=note or "", revealed_before_label="yes" if reveal_used else "no")
        self._write()

    # ---- UI -------------------------------------------------------------
    def show(self):
        import ipywidgets as w
        from IPython.display import display
        self._w = w
        keys = {k: (lab, desc) for k, lab, desc in self.categories}
        self.out_html = w.HTML()
        self.dd_cat = w.Dropdown(options=[("— select category —", "")] + [(lab, k) for k, lab, _ in self.categories],
                                 value="", description="Category", layout=w.Layout(width="520px"))
        self.cat_help = w.HTML()
        self.dd_cat.observe(lambda ch: setattr(
            self.cat_help, "value",
            f'<i style="color:#555">{esc(keys[ch["new"]][1])}</i>' if ch["new"] else ""), names="value")
        self.tb_nli = (w.ToggleButtons(options=[("—", "")] + [(o, o) for o in self.human_label_options], value="",
                                       description=self.human_label_title, style={"description_width": "initial"})
                       if self.human_label_options else None)
        self.cb_flags = {k: w.Checkbox(value=False, description=lab, indent=False, layout=w.Layout(width="auto"))
                         for k, lab in self.flags}
        self.cb_reveal = w.Checkbox(value=not self.blind, description="reveal model output", indent=False)
        self.cb_reveal.observe(lambda ch: self._render_html(), names="value")   # only the HTML: keep unsaved input
        self.note = w.Textarea(placeholder="free-text note (why? what is missing?)",
                               layout=w.Layout(width="700px", height="60px"))
        self.msg = w.HTML()
        b_prev, b_skip, b_save = (w.Button(description="◀ back"), w.Button(description="skip ▶"),
                                  w.Button(description="Save & next ▶", button_style="success"))
        b_open = w.Button(description="jump to first open")
        b_prev.on_click(lambda _: self._go(self.idx - 1))
        b_skip.on_click(lambda _: self._go(self.idx + 1))
        b_open.on_click(lambda _: self._go(self._first_open()))
        b_save.on_click(self._on_save)
        self.progress = w.HTML()
        parts = [w.HTML(f"<h3>{esc(self.title)}</h3>") if self.title else w.HTML(""), self.progress, self.out_html,
                 w.HBox([self.dd_cat]), self.cat_help]
        if self.tb_nli:
            parts.append(self.tb_nli)
        if self.cb_flags:
            parts.append(w.HBox(list(self.cb_flags.values()), layout=w.Layout(flex_flow="row wrap")))
        parts += [self.cb_reveal, self.note, w.HBox([b_prev, b_skip, b_open, b_save]), self.msg]
        self._built = True
        self._render()
        display(w.VBox(parts))

    def _render_html(self):
        """Refresh only the case display + progress (does NOT touch the input widgets)."""
        if not self._built or len(self.cases) == 0:
            return
        row = self.cases.iloc[self.idx].to_dict()
        done = row["case_id"] in self.records
        self.out_html.value = self.render_fn(row, bool(self.cb_reveal.value))
        self.progress.value = (f"<b>Case {self.idx + 1}/{len(self.cases)}</b> · annotated {self.n_done()}/{len(self.cases)}"
                               f"{' · <span style=color:#1a7f37>already annotated – saving overwrites</span>' if done else ''}")

    def _render(self):
        """Refresh display AND load the stored annotation (if any) into the input widgets."""
        if not self._built or len(self.cases) == 0:
            return
        self._render_html()
        cid = self.cases.iloc[self.idx]["case_id"]
        rec = self.records.get(cid, {})
        self.dd_cat.value = rec.get("primary_category", "") if rec.get("primary_category", "") in {k for k, *_ in self.categories} else ""
        if self.tb_nli:
            self.tb_nli.value = rec.get("human_nli", "") if rec.get("human_nli", "") in self.human_label_options else ""
        on = set(filter(None, rec.get("flags", "").split("|")))
        for k, cb in self.cb_flags.items():
            cb.value = k in on
        self.note.value = rec.get("note", "")

    def _go(self, i):
        self.idx = int(min(max(i, 0), len(self.cases) - 1))
        self.cb_reveal.value = not self.blind   # re-hide model output for the next case
        self.msg.value = ""
        self._render()

    def _on_save(self, _):
        if not self.dd_cat.value:
            self.msg.value = '<b style="color:#cf222e">Please select a primary category first.</b>'
            return
        revealed_early = bool(self.cb_reveal.value) and self.blind
        self.save(self.dd_cat.value, self.tb_nli.value if self.tb_nli else "",
                  [k for k, cb in self.cb_flags.items() if cb.value], self.note.value, revealed_early)
        if self.idx < len(self.cases) - 1:
            self._go(self.idx + 1)
        else:
            self.msg.value = '<b style="color:#1a7f37">Last case saved – all done 🎉</b>'
            self._render()

    # ---- spreadsheet fallback -------------------------------------------
    def export_sheet(self, path, columns):
        """Write cases to a CSV for annotation in a spreadsheet (columns to show + empty fields)."""
        sheet = self.cases[["case_id"] + [c for c in columns if c in self.cases.columns]].copy()
        old = self.annotations_df().set_index("case_id") if self.records else None
        for col in ("primary_category", "human_nli", "flags", "note"):
            sheet[col] = sheet.case_id.map(old[col]) if old is not None else ""
        sheet.to_csv(path, index=False)
        return Path(path)

    def import_sheet(self, path):
        sheet = pd.read_csv(path, dtype=str).fillna("")
        valid = {k for k, *_ in self.categories}
        n = 0
        for r in sheet.to_dict("records"):
            if r.get("primary_category") in valid and r["case_id"] in set(self.cases.case_id):
                self.records[r["case_id"]] = dict(
                    case_id=r["case_id"], annotator=self.annotator,
                    timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
                    primary_category=r["primary_category"], human_nli=r.get("human_nli", ""),
                    flags=r.get("flags", ""), note=r.get("note", ""), revealed_before_label="n/a")
                n += 1
        self._write()
        return n


# ---------------------------------------------------------------------------
# 6. Figure / table export helpers
# ---------------------------------------------------------------------------

def savefig(fig, name, out_dir="figures", formats=("pdf", "png"), dpi=200):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out / f"{name}.{fmt}", bbox_inches="tight", dpi=dpi)
    return out / f"{name}.pdf"


def _tex_escape(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def to_latex_safe(df, index=True, float_format="%.3f", escape=True, column_format=None):
    """DataFrame.to_latex needs jinja2 in pandas >= 2.0 (an optional dependency).  Use it when
    available, otherwise fall back to a small built-in tabular writer, so exports never fail."""
    try:
        return df.to_latex(index=index, float_format=float_format, escape=escape, column_format=column_format)
    except ImportError:
        pass
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    colfmt = column_format or ("l" + "r" * (len(cols) - 1))
    fmt = (lambda v: _tex_escape(v) if escape else str(v))

    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else (float_format % v)
        return fmt(v)

    lines = [f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule", " & ".join(fmt(c) for c in cols) + " \\\\", "\\midrule"]
    for idx, row in zip(df.index, df.itertuples(index=False)):
        vals = ([fmt(idx if not isinstance(idx, tuple) else " / ".join(map(str, idx)))] if index else []) + [cell(v) for v in row]
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def save_table(df, name, caption="", label=None, out_dir="tables", float_format="%.3f", index=True):
    """Write df as LaTeX (table environment with caption/label) and CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    label = label or f"tab:{name}"
    latex = to_latex_safe(df, index=index, float_format=float_format, escape=True)
    tex = ("\\begin{table}[htbp]\n\\centering\n\\small\n" + latex +
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")
    (out / f"{name}.tex").write_text(tex, encoding="utf-8")
    df.to_csv(out / f"{name}.csv", index=index)
    return out / f"{name}.tex"