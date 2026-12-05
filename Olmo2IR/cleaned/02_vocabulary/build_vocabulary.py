#!/usr/bin/env python
"""Build a query-entity vocabulary JSONL from generated fact files."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "none")

import pandas as pd

from olmo2ir.normalization import (
    normalize_observed_form,
    normalize_text,
    remove_unmatched_parentheses,
    strip_extraction_quotes,
)
from olmo2ir.stopwords import STOPWORDS

TOKEN_RE = re.compile(r"[\w]+(?:[-'][\w]+)?", re.UNICODE)
DEFAULT_INPUT_DIR = PROJECT_ROOT / "02_vocabulary" / "inputData"
DEFAULT_SPACY_MODEL = "en_core_web_trf"
DEFAULT_MULTIPROCESSING_START_METHOD = "spawn"
DEFAULT_TORCH_THREADS = 1
SUFFIX_ENTITY_SET: set[str] | None = None
SUFFIX_TOKEN_INFOS: dict[str, list[dict[str, str | bool]]] | None = None


def log(message: str) -> None:
    """Write timestamped progress to stderr so Slurm logs show where long jobs spend time."""

    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the first-stage builder.

    Purpose: collect input and output locations from the command line.
    Input: process argv via argparse. Output: populated argparse namespace.
    """

    parser = argparse.ArgumentParser(description="Build a query-entity vocabulary JSONL.")
    parser.add_argument(
        "--input",
        action="append",
        dest="inputs",
        help="Fact JSONL path. Can be passed multiple times.",
    )
    parser.add_argument(
        "--input-dir",
        help=(
            "Directory containing fact JSONL files. Defaults to "
            "02_vocabulary/inputData when no --input files are supplied."
        ),
    )
    parser.add_argument(
        "--input-glob",
        default="*.jsonl",
        help="Glob used with --input-dir. Defaults to '*.jsonl'.",
    )
    parser.add_argument(
        "--output-file",
        help="Output JSONL path. Defaults to <output-dir>/query_entities.jsonl when --output-dir is used.",
    )
    parser.add_argument(
        "--output-dir",
        help="Compatibility option for existing Slurm scripts; writes query_entities.jsonl inside it.",
    )
    parser.add_argument(
        "--spacy-model",
        default=DEFAULT_SPACY_MODEL,
        help="spaCy model used for predicate-fragment diagnostics and filtering.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers for suffix lookup and the integrated spaCy filter. Defaults to 1.",
    )
    parser.add_argument(
        "--multiprocessing-start-method",
        choices=("spawn", "forkserver", "fork"),
        default=DEFAULT_MULTIPROCESSING_START_METHOD,
        help=(
            "Multiprocessing start method used before loading spaCy. Defaults to spawn, "
            "which avoids known Linux fork deadlocks with transformer pipelines."
        ),
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=DEFAULT_TORCH_THREADS,
        help="Torch intra-op threads to set before loading transformer models. Defaults to 1.",
    )
    parser.add_argument(
        "--skip-spacy-filter",
        action="store_true",
        help="Build only the deterministic first-stage vocabulary columns.",
    )
    return parser.parse_args()


def fact_inputs(args: argparse.Namespace) -> list[Path]:
    """Resolve fact JSONL inputs from explicit files and/or an input directory.

    Purpose: define the files that contribute query entities to the vocabulary.
    Input: parsed args. Output: sorted, de-duplicated list of fact JSONL paths.
    """

    paths = [Path(path) for path in (args.inputs or [])]
    input_dir_arg = args.input_dir
    if not paths and not input_dir_arg:
        input_dir_arg = str(DEFAULT_INPUT_DIR)
    if input_dir_arg:
        input_dir = Path(input_dir_arg)
        if not input_dir.is_dir():
            raise SystemExit(f"Input directory does not exist: {input_dir}")
        paths.extend(sorted(path for path in input_dir.glob(args.input_glob) if path.is_file()))
    if not paths:
        raise SystemExit("No fact JSONL inputs provided via --input or --input-dir.")

    deduped: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def output_file(args: argparse.Namespace) -> Path:
    """Resolve the vocabulary JSONL output path.

    Purpose: support either explicit file output or legacy output-directory usage.
    Input: parsed CLI args. Output: path to the JSONL file to write.
    """

    if args.output_file:
        return Path(args.output_file)
    if args.output_dir:
        return Path(args.output_dir) / "query_entities.jsonl"
    raise SystemExit("Pass --output-file, or --output-dir for compatibility.")


def configure_parallel_runtime(
    workers: int,
    start_method: str = DEFAULT_MULTIPROCESSING_START_METHOD,
    torch_threads: int = DEFAULT_TORCH_THREADS,
) -> None:
    """Configure multiprocessing and thread pools before transformer libraries load.

    Purpose: avoid Linux fork deadlocks with spaCy transformer pipelines while still allowing
    multiple workers. Input: worker count, multiprocessing start method, and torch thread count.
    Output: process-global runtime settings for the current Python process.
    """

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", str(torch_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(torch_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(torch_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(torch_threads))

    if workers > 1:
        current_start_method = mp.get_start_method(allow_none=True)
        if current_start_method != start_method:
            mp.set_start_method(start_method, force=True)
        log(f"Multiprocessing start method: {mp.get_start_method()}")
    else:
        log("Multiprocessing start method unchanged because workers=1")

    try:
        import torch
    except ImportError:
        log("Torch not importable; skipping torch thread configuration")
        return

    torch.set_num_threads(torch_threads)
    log(f"Torch threads set to {torch_threads}")


def read_query_entities(paths: list[Path]) -> pd.DataFrame:
    """Read query-entity columns from fact JSONL files.

    Purpose: extract only the first-stage `query_entity` field and fail on schema drift.
    Input: fact JSONL paths. Output: dataframe with input_file and query_entity columns.
    """

    frames = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Fact JSONL input does not exist: {path}")
        log(f"Reading fact JSONL: {path}")
        df = pd.read_json(path, lines=True, dtype=False)
        if "query_entity" not in df.columns:
            raise ValueError(f"{path} does not contain a query_entity column.")
        log(f"Read {len(df)} rows from {path}")
        frames.append(
            pd.DataFrame(
                {
                    "input_file": str(path),
                    "query_entity": df["query_entity"],
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["input_file", "query_entity"])
    return pd.concat(frames, ignore_index=True)


def is_stopword_only(value: str) -> bool:
    """Detect terms made only of stopwords.

    Purpose: prevent broad non-entity terms from entering subcorpus filtering.
    Input: normalized term string. Output: True when all tokens are stopwords.
    """

    term_tokens = TOKEN_RE.findall(value)
    return bool(term_tokens) and all(token in STOPWORDS for token in term_tokens)


def strip_leading_stopwords(value: str) -> str:
    """Remove leading stopwords from multi-token terms.

    Purpose: make searches less brittle for entities such as `the arabian peninsula`.
    Input: normalized term string. Output: term with leading stopwords removed when safe.
    """

    term_tokens = TOKEN_RE.findall(value)
    while len(term_tokens) > 1 and term_tokens[0] in STOPWORDS:
        term_tokens = term_tokens[1:]
    return " ".join(term_tokens) if term_tokens else value


def strip_trailing_fragments(value: str) -> str:
    """Remove dangling trailing stopword fragments.

    Purpose: clean extraction artifacts such as `book of daniel in the`.
    Input: normalized term string. Output: cleaned term string.
    """

    term_tokens = TOKEN_RE.findall(value)
    while len(term_tokens) > 1 and term_tokens[-1] in STOPWORDS:
        term_tokens = term_tokens[:-1]
    return " ".join(term_tokens) if term_tokens else value


def load_spacy_model(model_name: str):
    """Load the requested spaCy model for integrated vocabulary filtering."""

    import spacy

    try:
        log(f"Loading spaCy model: {model_name}")
        nlp = spacy.load(model_name, disable=["ner"])
        log(f"Loaded spaCy model: {model_name}")
        return nlp
    except OSError as exc:
        raise SystemExit(
            f"spaCy model '{model_name}' is not installed. Install it before building the vocabulary, "
            f"for example with: python3 -m spacy download {model_name}"
        ) from exc


def content_token_infos(doc) -> list[dict[str, str | bool]]:
    """Return lowercase non-space, non-punctuation token info dictionaries."""

    return [
        {
            "text": token.text.lower(),
            "pos": getattr(token, "pos_", ""),
            "is_space": bool(getattr(token, "is_space", False)),
            "is_punct": bool(getattr(token, "is_punct", False)),
        }
        for token in doc
        if not token.is_space and not token.is_punct
    ]


def docs_for_terms(terms: list[str], nlp, workers: int = 1):
    """Yield spaCy docs for terms, using nlp.pipe when available."""

    if hasattr(nlp, "pipe"):
        return nlp.pipe(terms, n_process=max(1, workers), batch_size=256)
    return (nlp(term) for term in terms)


def truncate_doc_at_predicate_fragment(term: str, doc) -> tuple[str, str | None]:
    """Trim trailing predicate-like fragments from a search term."""

    doc_tokens = [token for token in doc if not token.is_space and not token.is_punct]
    for index, token in enumerate(doc_tokens):
        lower = token.text.lower()
        is_predicate = token.pos_ in {"AUX", "VERB"}
        if index > 0 and is_predicate:
            shortened = " ".join(tok.text.lower() for tok in doc_tokens[:index])
            return strip_trailing_fragments(strip_leading_stopwords(shortened)), lower
    return term, None


def prefix_subsuming_term(term: str, retained_terms: set[str]) -> str | None:
    """Return a retained prefix term that makes a longer term redundant, if any."""

    term_tokens = TOKEN_RE.findall(term)
    for prefix_len in range(1, len(term_tokens)):
        prefix = " ".join(term_tokens[:prefix_len])
        if prefix in retained_terms and not is_stopword_only(prefix):
            return prefix
    return None


def annotate_spacy_filter_columns(vocab: pd.DataFrame, nlp, workers: int = 1) -> pd.DataFrame:
    """Add integrated spaCy filtering diagnostics to a vocabulary dataframe."""

    annotated = vocab.copy()
    terms = annotated["base_search_normalized"].tolist()
    log(f"Running spaCy predicate-fragment filter over {len(terms)} vocabulary rows with {workers} worker(s)")
    predicate_results = pd.Series(
        [
            truncate_doc_at_predicate_fragment(term, doc)
            for term, doc in zip(terms, docs_for_terms(terms, nlp, workers=workers))
        ],
        index=annotated.index,
    )
    log("Finished spaCy predicate-fragment filter")
    annotated["spacy_search_normalized"] = predicate_results.map(
        lambda result: strip_trailing_fragments(strip_leading_stopwords(result[0]))
    )
    annotated["spacy_removed_predicates"] = predicate_results.map(
        lambda result: [] if result[1] is None else [result[1]]
    )
    annotated["spacy_is_empty"] = annotated["spacy_search_normalized"] == ""
    annotated["spacy_is_stopword_only"] = annotated["spacy_search_normalized"].map(is_stopword_only)

    prefix_candidates = set(
        annotated.loc[
            annotated["first_stage_keep"]
            & ~annotated["spacy_is_empty"]
            & ~annotated["spacy_is_stopword_only"],
            "spacy_search_normalized",
        ]
    )
    annotated["spacy_prefix_subsumed_by"] = annotated["spacy_search_normalized"].map(
        lambda term: [] if not term else ([prefix] if (prefix := prefix_subsuming_term(term, prefix_candidates)) else [])
    )
    annotated["search_normalized"] = annotated["spacy_search_normalized"]
    annotated["search_entity"] = annotated["search_normalized"]
    annotated["keep_for_subcorpus"] = (
        annotated["first_stage_keep"]
        & ~annotated["spacy_is_empty"]
        & ~annotated["spacy_is_stopword_only"]
        & annotated["spacy_prefix_subsumed_by"].map(lambda values: len(values) == 0)
    )
    return annotated


def annotate_without_spacy_filter(vocab: pd.DataFrame) -> pd.DataFrame:
    """Add no-op spaCy diagnostic columns when the integrated filter is disabled."""

    annotated = vocab.copy()
    annotated["spacy_search_normalized"] = annotated["base_search_normalized"]
    annotated["spacy_removed_predicates"] = [[] for _ in range(len(annotated))]
    annotated["spacy_is_empty"] = annotated["spacy_search_normalized"] == ""
    annotated["spacy_is_stopword_only"] = annotated["spacy_search_normalized"].map(is_stopword_only)
    annotated["spacy_prefix_subsumed_by"] = [[] for _ in range(len(annotated))]
    annotated["search_normalized"] = annotated["spacy_search_normalized"]
    annotated["search_entity"] = annotated["search_normalized"]
    annotated["keep_for_subcorpus"] = annotated["first_stage_keep"] & ~annotated["spacy_is_empty"]
    return annotated


def merge_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Merge kept rows with the same final normalized search term."""

    rows: list[dict[str, Any]] = []
    list_columns = [
        "source_query_entities",
        "observed_forms",
        "shortened_source_entities",
        "removed_suffix_entities",
        "spacy_removed_predicates",
        "spacy_prefix_subsumed_by",
    ]
    for search_normalized, group in df.groupby("search_normalized", sort=True):
        row = {
            "search_entity": search_normalized,
            "search_normalized": search_normalized,
            "base_search_normalized": sorted(group["base_search_normalized"].unique().tolist()),
            "spacy_search_normalized": search_normalized,
            "frequency": int(group["frequency"].sum()),
            "first_stage_is_stopword_only": bool(group["first_stage_is_stopword_only"].any()),
            "first_stage_keep": bool(group["first_stage_keep"].all()),
            "spacy_is_empty": bool(group["spacy_is_empty"].any()),
            "spacy_is_stopword_only": bool(group["spacy_is_stopword_only"].any()),
            "keep_for_subcorpus": bool(group["keep_for_subcorpus"].all()),
        }
        for column in list_columns:
            values = []
            for item in group.get(column, []):
                if isinstance(item, list):
                    values.extend(item)
                elif pd.notna(item):
                    values.append(item)
            row[column] = sorted(set(values))
        rows.append(row)
    return pd.DataFrame(rows)


def filter_vocabulary(
    df: pd.DataFrame,
    nlp,
    include_filtered_rows: bool = False,
    workers: int = 1,
) -> pd.DataFrame:
    """Apply integrated spaCy filtering to an existing vocabulary dataframe."""

    work = df.copy()
    if "base_search_normalized" not in work.columns:
        work["base_search_normalized"] = work["search_normalized"]
    if "first_stage_is_stopword_only" not in work.columns:
        work["first_stage_is_stopword_only"] = work["base_search_normalized"].map(is_stopword_only)
    if "first_stage_keep" not in work.columns:
        work["first_stage_keep"] = ~work["first_stage_is_stopword_only"]
    annotated = annotate_spacy_filter_columns(work, nlp, workers=workers)
    if include_filtered_rows:
        return annotated.reset_index(drop=True)
    return merge_rows(annotated[annotated["keep_for_subcorpus"]]).reset_index(drop=True)


def shortened_entity(
    long_norm: str,
    short_norms: set[str],
    long_token_infos: list[dict[str, str | bool]] | None = None,
) -> tuple[str, str | None]:
    """Shorten an entity that ends with another entity through a linker.

    Purpose: make specific names less strict while preserving the removed suffix for audit.
    Input: normalized long entity and normalized entity set. Output: search term and removed suffix, if any.
    """

    if long_token_infos is None:
        long_tokens = [
            {"text": token, "pos": "", "is_space": False, "is_punct": False}
            for token in TOKEN_RE.findall(long_norm)
        ]
    else:
        long_tokens = long_token_infos
    for suffix_start in range(1, len(long_tokens)):
        if long_tokens[suffix_start - 1].get("pos") != "ADP":
            continue
        short_norm = " ".join(str(token["text"]) for token in long_tokens[suffix_start:])
        if short_norm == long_norm or short_norm not in short_norms or is_stopword_only(short_norm):
            continue

        shortened = " ".join(str(token["text"]) for token in long_tokens[: suffix_start - 1])
        if shortened:
            return shortened, short_norm

    return long_norm, None


def init_suffix_worker(
    entity_set: set[str],
    token_infos: dict[str, list[dict[str, str | bool]]],
) -> None:
    """Initialize process-local suffix lookup state for parallel workers."""

    global SUFFIX_ENTITY_SET, SUFFIX_TOKEN_INFOS
    SUFFIX_ENTITY_SET = entity_set
    SUFFIX_TOKEN_INFOS = token_infos


def shortened_entity_from_worker(entity: str) -> tuple[str, str | None]:
    """Top-level callable required for ProcessPoolExecutor suffix shortening."""

    if SUFFIX_ENTITY_SET is None or SUFFIX_TOKEN_INFOS is None:
        raise RuntimeError("Suffix worker was not initialized with an entity set.")
    return shortened_entity(entity, SUFFIX_ENTITY_SET, SUFFIX_TOKEN_INFOS[entity])


def shortened_entities(
    entities: list[str],
    normalized_entities: set[str],
    token_infos: dict[str, list[dict[str, str | bool]]] | None = None,
    workers: int = 1,
) -> list[tuple[str, str | None]]:
    """Shorten entities via suffix lookup, optionally split across workers."""

    if token_infos is None:
        token_infos = {
            entity: [
                {"text": token, "pos": "", "is_space": False, "is_punct": False}
                for token in TOKEN_RE.findall(entity)
            ]
            for entity in entities
        }
    if workers <= 1 or len(entities) <= 1:
        return [
            shortened_entity(entity, normalized_entities, token_infos[entity])
            for entity in entities
        ]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_suffix_worker,
        initargs=(normalized_entities, token_infos),
        mp_context=mp.get_context(),
    ) as executor:
        return list(executor.map(shortened_entity_from_worker, entities, chunksize=512))


def build_query_entity_vocabulary(
    paths: list[Path],
    filter_stopwords: bool = True,
    nlp=None,
    apply_spacy_filter: bool = False,
    include_filtered_rows: bool = False,
    spacy_workers: int = 1,
    suffix_workers: int = 1,
) -> pd.DataFrame:
    """Build the first-stage query-entity vocabulary table.

    Purpose: produce inspectable normalized search entities from only `query_entity` fields.
    Input: fact JSONL paths plus optional filtering behavior. Output: vocabulary dataframe.
    """

    log(f"Building query-entity vocabulary from {len(paths)} input file(s)")
    df = read_query_entities(paths)
    log(f"Read {len(df)} total fact rows")
    df = df.dropna(subset=["query_entity"]).copy()
    log(f"Retained {len(df)} rows with non-null query_entity")
    df["observed_form"] = (
        df["query_entity"]
        .map(strip_extraction_quotes)
        .map(remove_unmatched_parentheses)
        .map(normalize_observed_form)
    )
    df = df[df["observed_form"] != ""].copy()
    log(f"Retained {len(df)} rows with non-empty normalized observed forms")
    df["entity_normalized"] = df["observed_form"].map(normalize_text)

    deduped = df.drop_duplicates(subset=["query_entity"]).copy()
    normalized_entities = set(deduped["entity_normalized"])
    unique_entities = deduped["entity_normalized"].drop_duplicates().tolist()
    log(f"Found {len(unique_entities)} unique normalized query entities")
    # Reuse the spaCy pass to spot ADP suffix linkers such as "of".
    if nlp is not None:
        log(f"Running spaCy suffix-linker tokenization with {suffix_workers} worker(s)")
    suffix_token_infos = (
        {
            term: content_token_infos(doc)
            for term, doc in zip(
                unique_entities,
                docs_for_terms(unique_entities, nlp, workers=suffix_workers),
            )
        }
        if nlp is not None
        else None
    )
    if suffix_token_infos is not None:
        log(f"Built spaCy token info for {len(suffix_token_infos)} unique entities")
    rename_pairs = shortened_entities(
        unique_entities,
        normalized_entities,
        token_infos=suffix_token_infos,
        workers=suffix_workers,
    )
    log("Finished suffix-overlap shortening")
    rename_map = {
        original: {"search_normalized": search, "removed_suffix_entity": removed}
        for original, (search, removed) in zip(unique_entities, rename_pairs)
    }

    df["search_normalized"] = df["entity_normalized"].map(
        lambda entity: rename_map[entity]["search_normalized"]
    )
    df["search_normalized"] = df["search_normalized"].map(strip_leading_stopwords).map(strip_trailing_fragments)
    df["removed_suffix_entity"] = df["entity_normalized"].map(
        lambda entity: rename_map[entity]["removed_suffix_entity"]
    )
    df["was_shortened"] = df["removed_suffix_entity"].notna()

    rows = []
    for search_normalized, group in df.groupby("search_normalized", sort=True):
        rows.append(
            {
                "search_entity": search_normalized,
                "search_normalized": search_normalized,
                "frequency": int(len(group)),
                "source_query_entities": sorted(group["entity_normalized"].unique().tolist()),
                "observed_forms": sorted(group["observed_form"].unique().tolist()),
                "shortened_source_entities": sorted(
                    group.loc[group["was_shortened"], "entity_normalized"].unique().tolist()
                ),
                "removed_suffix_entities": sorted(
                    group["removed_suffix_entity"].dropna().unique().tolist()
                ),
            }
        )
    vocab = pd.DataFrame(rows)
    log(f"Built {len(vocab)} grouped vocabulary rows before filtering")
    if vocab.empty:
        return vocab
    vocab["base_search_normalized"] = vocab["search_normalized"]
    vocab["first_stage_is_stopword_only"] = vocab["base_search_normalized"].map(is_stopword_only)
    vocab["first_stage_keep"] = ~vocab["first_stage_is_stopword_only"]

    if apply_spacy_filter:
        if nlp is None:
            nlp = load_spacy_model(DEFAULT_SPACY_MODEL)
        vocab = annotate_spacy_filter_columns(vocab, nlp, workers=spacy_workers)
    else:
        vocab = annotate_without_spacy_filter(vocab)
    log(f"Annotated vocabulary rows; {int(vocab['keep_for_subcorpus'].sum())} marked keep_for_subcorpus")

    if not filter_stopwords:
        return vocab.reset_index(drop=True)
    if include_filtered_rows:
        return vocab.reset_index(drop=True)
    return merge_rows(vocab[vocab["keep_for_subcorpus"]]).reset_index(drop=True)


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    """Write a dataframe as sorted-key JSONL records.

    Purpose: persist the human-inspectable vocabulary artifact.
    Input: dataframe and output path. Output: JSONL file on disk; returns None.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Writing vocabulary JSONL to {path}")
    with path.open("w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    log(f"Finished writing vocabulary JSONL to {path}")


def main() -> None:
    """Run the first-stage vocabulary builder CLI.

    Purpose: connect argument parsing, vocabulary building, and JSONL writing.
    Input: process argv and fact files. Output: vocabulary JSONL and status message.
    """

    args = parse_args()
    paths = fact_inputs(args)
    out_path = output_file(args)
    log(f"Resolved {len(paths)} input file(s)")
    configure_parallel_runtime(
        workers=args.workers,
        start_method=args.multiprocessing_start_method,
        torch_threads=args.torch_threads,
    )
    nlp = None if args.skip_spacy_filter else load_spacy_model(args.spacy_model)
    vocab = build_query_entity_vocabulary(
        paths,
        nlp=nlp,
        apply_spacy_filter=not args.skip_spacy_filter,
        include_filtered_rows=True,
        spacy_workers=args.workers,
        suffix_workers=args.workers,
    )
    write_jsonl(vocab, out_path)
    kept_rows = int(vocab["keep_for_subcorpus"].sum()) if "keep_for_subcorpus" in vocab.columns else len(vocab)
    print(f"Wrote {len(vocab)} query-entity vocabulary audit rows ({kept_rows} kept) to {out_path}")


if __name__ == "__main__":
    main()
