"""Lexical retrieval helpers shared by stage-05 trace scripts."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def duckdb_string(value: str) -> str:
    """Convert one Python string input into a safely quoted DuckDB SQL literal."""

    return "'" + value.replace("'", "''") + "'"


def duckdb_string_list(values: Iterable[str]) -> str:
    """Convert string inputs into a DuckDB SQL list literal."""

    return "[" + ", ".join(duckdb_string(value) for value in values) + "]"


def duckdb_string_tuple(values: Iterable[str]) -> str:
    """Convert string inputs into a DuckDB SQL tuple literal."""

    return "(" + ", ".join(duckdb_string(value) for value in values) + ")"


def resolve_duckdb_path(index: Path) -> Path:
    """Return index.duckdb for an index directory, or the given DuckDB path."""

    index = index.expanduser().resolve()
    return index / "index.duckdb" if index.is_dir() else index


def configure_duckdb(
    con: Any,
    threads: int | None,
    memory_limit: str | None,
    temp_directory: str | Path | None = None,
) -> None:
    """Apply optional resource settings to a DuckDB connection."""

    if threads:
        con.execute(f"PRAGMA threads={int(threads)}")
    if memory_limit:
        con.execute(f"PRAGMA memory_limit={duckdb_string(memory_limit)}")
    if temp_directory:
        con.execute(f"PRAGMA temp_directory={duckdb_string(str(temp_directory))}")


def relation_exists(con: Any, relation: str) -> bool:
    """Return whether a DuckDB relation exists and exposes columns."""

    try:
        return bool(con.execute(f"PRAGMA table_info({relation})").fetchall())
    except Exception:
        return False


def relation_is_base_table(con: Any, relation: str) -> bool:
    """Return whether a local relation is a materialized table."""

    try:
        rows = con.execute(
            """
            SELECT table_type
            FROM information_schema.tables
            WHERE table_name = ?
              AND table_schema IN ('main', 'temp')
            """,
            [relation],
        ).fetchall()
    except Exception:
        return False
    return any(str(row[0]).upper() == "BASE TABLE" for row in rows)


def values_clause(term_counts: dict[str, float] | Counter[str]) -> str:
    """Return a DuckDB VALUES clause body for query term-frequency inputs."""

    rows = [
        f"({duckdb_string(term)}, {float(count):.12g}::DOUBLE)"
        for term, count in sorted(term_counts.items())
    ]
    return ", ".join(rows)


def candidate_count_for_fraction(total_count: int, candidate_selection_cutoff: float) -> int:
    """Return how many sorted candidates to keep for a fractional cutoff."""

    if not 0.0 <= candidate_selection_cutoff <= 1.0:
        raise ValueError("candidate_selection_cutoff must be between 0 and 1")
    if total_count <= 0 or candidate_selection_cutoff <= 0.0:
        return 0
    return min(total_count, math.ceil(total_count * candidate_selection_cutoff))


def edit_distance_limited(left: str, right: str, limit: int) -> int:
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        row_min = current[0]
        for right_index, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 1
            value = min(
                previous[right_index] + 1,
                current[right_index - 1] + 1,
                previous[right_index - 1] + cost,
            )
            current.append(value)
            row_min = min(row_min, value)
        if row_min > limit:
            return limit + 1
        previous = current
    return previous[-1]


def term_similarity_score(
    query_term: str,
    candidate_term: str,
    kgram_jaccard: float,
    score_mode: str,
    max_edit_distance: int,
) -> tuple[float, int | None, float | None]:
    """Score one query-token to lexicon-term match."""

    if score_mode == "jaccard":
        return kgram_jaccard, None, None

    distance = edit_distance_limited(query_term, candidate_term, max_edit_distance)
    edit_similarity = (
        0.0
        if distance > max_edit_distance
        else 1.0 - (distance / max(len(query_term), len(candidate_term), 1))
    )
    if score_mode == "edit":
        return edit_similarity, distance, edit_similarity
    if score_mode == "max":
        return max(kgram_jaccard, edit_similarity), distance, edit_similarity
    if score_mode == "mean":
        return (kgram_jaccard + edit_similarity) / 2.0, distance, edit_similarity
    raise ValueError(f"Unsupported candidate score mode: {score_mode}")


def resolve_exact_query_terms(
    con: Any,
    term_counts: Counter[str] | dict[str, int],
) -> list[dict[str, Any]]:
    """Resolve query tokens to exact lexicon terms."""

    if not term_counts:
        return []
    rows = con.execute(
        f"""
        WITH raw_terms(term, query_tf) AS (
            VALUES {values_clause(term_counts)}
        )
        SELECT
            l.term,
            raw_terms.term AS query_term,
            raw_terms.query_tf,
            l.sentence_frequency,
            l.partition_id
        FROM raw_terms
        JOIN lexicon l USING (term)
        ORDER BY raw_terms.term
        """
    ).fetchall()
    return [
        {
            "resolver": "exact",
            "query_term": str(query_term),
            "matched_term": str(term),
            "query_tf": float(query_tf),
            "score": 1.0,
            "candidate_score": 1.0,
            "sentence_frequency": int(sentence_frequency),
            "partition_id": int(partition_id),
        }
        for term, query_term, query_tf, sentence_frequency, partition_id in rows
    ]


def resolve_exact_query_batch_terms(
    con: Any,
    queries: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Resolve exact lexicon matches for a batch of query sentences."""

    results: dict[str, list[dict[str, Any]]] = {str(query["query_id"]): [] for query in queries}
    query_term_rows: list[str] = []
    for query in queries:
        query_id = str(query["query_id"])
        for term, count in sorted(query.get("term_counts", {}).items()):
            term = str(term)
            if term:
                query_term_rows.append(
                    f"({duckdb_string(query_id)}, {duckdb_string(term)}, {float(count):.12g}::DOUBLE)"
                )
    if not query_term_rows:
        return results

    rows = con.execute(
        f"""
        WITH raw_terms(query_id, term, query_tf) AS (
            VALUES {", ".join(query_term_rows)}
        )
        SELECT
            raw_terms.query_id,
            l.term,
            raw_terms.term AS query_term,
            raw_terms.query_tf,
            l.sentence_frequency,
            l.partition_id
        FROM raw_terms
        JOIN lexicon l USING (term)
        ORDER BY raw_terms.query_id, raw_terms.term
        """
    ).fetchall()
    for query_id, term, query_term, query_tf, sentence_frequency, partition_id in rows:
        results.setdefault(str(query_id), []).append(
            {
                "resolver": "exact",
                "query_term": str(query_term),
                "matched_term": str(term),
                "query_tf": float(query_tf),
                "score": 1.0,
                "candidate_score": 1.0,
                "sentence_frequency": int(sentence_frequency),
                "partition_id": int(partition_id),
            }
        )
    return results


def resolve_kgram_jaccard_query_terms(
    con: Any,
    term_counts: Counter[str] | dict[str, int],
    query_term_kgrams: dict[str, list[str]],
    *,
    kgram_size: int,
    candidate_selection_mode: str = "best",
    candidate_selection_cutoff: float = 1.0,
    min_query_term_length: int = 1,
) -> list[dict[str, Any]]:
    """Resolve all query tokens with Jaccard k-gram overlap in one DuckDB query."""

    query_grams_by_term: dict[str, list[str]] = {}
    for query_term in sorted(term_counts):
        if len(query_term) < min_query_term_length:
            continue
        grams = sorted({str(gram) for gram in query_term_kgrams.get(query_term, []) if gram})
        if grams:
            query_grams_by_term[query_term] = grams
    if not query_grams_by_term:
        return []

    query_term_values = ", ".join(
        "("
        f"{duckdb_string(query_term)}, "
        f"{float(term_counts[query_term]):.12g}::DOUBLE, "
        f"{len(grams)}::UINTEGER"
        ")"
        for query_term, grams in query_grams_by_term.items()
    )
    query_gram_values = ", ".join(
        f"({duckdb_string(query_term)}, {duckdb_string(gram)})"
        for query_term, grams in query_grams_by_term.items()
        for gram in grams
    )
    keep_predicate = (
        "candidate_rank = 1"
        if candidate_selection_mode == "best"
        else f"candidate_rank <= CAST(CEIL(candidate_count * {candidate_selection_cutoff}) AS UBIGINT)"
    )
    rows = con.execute(
        f"""
        WITH query_terms(query_term, query_tf, query_kgram_count) AS (
            VALUES {query_term_values}
        ),
        query_grams(query_term, gram) AS (
            VALUES {query_gram_values}
        ),
        overlap_counts AS (
            SELECT
                qg.query_term,
                ANY_VALUE(qt.query_tf)::DOUBLE AS query_tf,
                ANY_VALUE(qt.query_kgram_count)::UINTEGER AS query_kgram_count,
                tk.term,
                COUNT(DISTINCT qg.gram)::UINTEGER AS overlap,
                ANY_VALUE(tk.term_kgram_count)::UINTEGER AS term_kgram_count,
                ANY_VALUE(l.sentence_frequency)::UBIGINT AS sentence_frequency,
                ANY_VALUE(l.partition_id)::UINTEGER AS partition_id,
                COUNT(DISTINCT qg.gram)::DOUBLE
                    / (
                        ANY_VALUE(qt.query_kgram_count)
                        + ANY_VALUE(tk.term_kgram_count)
                        - COUNT(DISTINCT qg.gram)
                    ) AS kgram_jaccard
            FROM query_grams qg
            JOIN query_terms qt USING (query_term)
            JOIN term_kgrams tk USING (gram)
            JOIN lexicon l USING (term)
            WHERE tk.k = {int(kgram_size)}
            GROUP BY qg.query_term, tk.term
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY query_term
                    ORDER BY kgram_jaccard DESC, sentence_frequency ASC, term
                ) AS candidate_rank,
                COUNT(*) OVER (PARTITION BY query_term) AS candidate_count
            FROM overlap_counts
        )
        SELECT
            query_term,
            term,
            query_tf,
            overlap,
            query_kgram_count,
            term_kgram_count,
            sentence_frequency,
            partition_id,
            kgram_jaccard,
            candidate_rank,
            candidate_count
        FROM ranked
        WHERE {keep_predicate}
        ORDER BY query_term, candidate_rank
        """
    ).fetchall()
    return [
        {
            "resolver": "kgram",
            "query_term": str(query_term),
            "matched_term": str(candidate),
            "query_tf": float(query_tf),
            "score": round(float(kgram_jaccard), 6),
            "candidate_score": round(float(kgram_jaccard), 6),
            "kgram_overlap": int(overlap),
            "query_kgram_count": int(query_kgram_count),
            "term_kgram_count": int(term_kgram_count),
            "kgram_jaccard": round(float(kgram_jaccard), 6),
            "edit_distance": None,
            "edit_similarity": None,
            "sentence_frequency": int(sentence_frequency),
            "partition_id": int(partition_id),
            "candidate_rank": int(rank),
            "candidate_count": int(count),
        }
        for (
            query_term,
            candidate,
            query_tf,
            overlap,
            query_kgram_count,
            term_kgram_count,
            sentence_frequency,
            partition_id,
            kgram_jaccard,
            rank,
            count,
        ) in rows
    ]


def resolve_kgram_jaccard_query_batch_terms(
    con: Any,
    queries: list[dict[str, Any]],
    *,
    candidate_selection_mode: str = "best",
    candidate_selection_cutoff: float = 1.0,
    min_query_term_length: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve Jaccard k-gram matches for a batch of query sentences."""

    results: dict[str, list[dict[str, Any]]] = {str(query["query_id"]): [] for query in queries}
    query_term_rows: list[str] = []
    query_gram_rows: list[str] = []
    for query in queries:
        query_id = str(query["query_id"])
        term_counts = query.get("term_counts", {})
        query_term_kgrams = query.get("query_term_kgrams", {})
        kgram_size = int(query.get("kgram_size", 3))
        for raw_query_term in sorted(term_counts):
            query_term = str(raw_query_term)
            if len(query_term) < min_query_term_length:
                continue
            grams = sorted({str(gram) for gram in query_term_kgrams.get(query_term, []) if gram})
            if not grams:
                continue
            query_term_rows.append(
                "("
                f"{duckdb_string(query_id)}, "
                f"{duckdb_string(query_term)}, "
                f"{float(term_counts[raw_query_term]):.12g}::DOUBLE, "
                f"{len(grams)}::UINTEGER, "
                f"{kgram_size}::UINTEGER"
                ")"
            )
            query_gram_rows.extend(
                "("
                f"{duckdb_string(query_id)}, "
                f"{duckdb_string(query_term)}, "
                f"{duckdb_string(gram)}, "
                f"{kgram_size}::UINTEGER"
                ")"
                for gram in grams
            )
    if not query_term_rows:
        return results

    keep_predicate = (
        "candidate_rank = 1"
        if candidate_selection_mode == "best"
        else f"candidate_rank <= CAST(CEIL(candidate_count * {candidate_selection_cutoff}) AS UBIGINT)"
    )
    rows = con.execute(
        f"""
        WITH query_terms(query_id, query_term, query_tf, query_kgram_count, k) AS (
            VALUES {", ".join(query_term_rows)}
        ),
        query_grams(query_id, query_term, gram, k) AS (
            VALUES {", ".join(query_gram_rows)}
        ),
        overlap_counts AS (
            SELECT
                qg.query_id,
                qg.query_term,
                ANY_VALUE(qt.query_tf)::DOUBLE AS query_tf,
                ANY_VALUE(qt.query_kgram_count)::UINTEGER AS query_kgram_count,
                tk.term,
                COUNT(DISTINCT qg.gram)::UINTEGER AS overlap,
                ANY_VALUE(tk.term_kgram_count)::UINTEGER AS term_kgram_count,
                ANY_VALUE(l.sentence_frequency)::UBIGINT AS sentence_frequency,
                ANY_VALUE(l.partition_id)::UINTEGER AS partition_id,
                COUNT(DISTINCT qg.gram)::DOUBLE
                    / (
                        ANY_VALUE(qt.query_kgram_count)
                        + ANY_VALUE(tk.term_kgram_count)
                        - COUNT(DISTINCT qg.gram)
                    ) AS kgram_jaccard
            FROM query_grams qg
            JOIN query_terms qt USING (query_id, query_term, k)
            JOIN term_kgrams tk ON tk.gram = qg.gram AND tk.k = qg.k
            JOIN lexicon l USING (term)
            GROUP BY qg.query_id, qg.query_term, tk.term
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY query_id, query_term
                    ORDER BY kgram_jaccard DESC, sentence_frequency ASC, term
                ) AS candidate_rank,
                COUNT(*) OVER (PARTITION BY query_id, query_term) AS candidate_count
            FROM overlap_counts
        )
        SELECT
            query_id,
            query_term,
            term,
            query_tf,
            overlap,
            query_kgram_count,
            term_kgram_count,
            sentence_frequency,
            partition_id,
            kgram_jaccard,
            candidate_rank,
            candidate_count
        FROM ranked
        WHERE {keep_predicate}
        ORDER BY query_id, query_term, candidate_rank
        """
    ).fetchall()
    for (
        query_id,
        query_term,
        candidate,
        query_tf,
        overlap,
        query_kgram_count,
        term_kgram_count,
        sentence_frequency,
        partition_id,
        kgram_jaccard,
        rank,
        count,
    ) in rows:
        results.setdefault(str(query_id), []).append(
            {
                "resolver": "kgram",
                "query_term": str(query_term),
                "matched_term": str(candidate),
                "query_tf": float(query_tf),
                "score": round(float(kgram_jaccard), 6),
                "candidate_score": round(float(kgram_jaccard), 6),
                "kgram_overlap": int(overlap),
                "query_kgram_count": int(query_kgram_count),
                "term_kgram_count": int(term_kgram_count),
                "kgram_jaccard": round(float(kgram_jaccard), 6),
                "edit_distance": None,
                "edit_similarity": None,
                "sentence_frequency": int(sentence_frequency),
                "partition_id": int(partition_id),
                "candidate_rank": int(rank),
                "candidate_count": int(count),
            }
        )
    return results


def resolve_kgram_query_terms(
    con: Any,
    term_counts: Counter[str] | dict[str, int],
    query_term_kgrams: dict[str, list[str]],
    *,
    kgram_size: int,
    candidate_selection_mode: str = "best",
    candidate_selection_cutoff: float = 1.0,
    candidate_score_mode: str = "jaccard",
    min_query_term_length: int = 1,
    max_edit_distance: int = 2,
) -> list[dict[str, Any]]:
    """Resolve query tokens to lexicon terms through the static term_kgrams table."""

    if candidate_selection_mode not in {"best", "fraction"}:
        raise ValueError("candidate_selection_mode must be 'best' or 'fraction'")
    if not 0.0 <= candidate_selection_cutoff <= 1.0:
        raise ValueError("candidate_selection_cutoff must be between 0 and 1")
    if candidate_score_mode not in {"jaccard", "edit", "max", "mean"}:
        raise ValueError(f"Unsupported candidate score mode: {candidate_score_mode}")
    if (
        candidate_selection_mode == "fraction"
        and candidate_selection_cutoff <= 0.0
    ) or not term_counts or not relation_exists(con, "term_kgrams"):
        return []
    if kgram_size <= 0:
        raise ValueError("kgram_size must be positive")
    if max_edit_distance < 0:
        raise ValueError("max_edit_distance must be non-negative")

    if candidate_score_mode == "jaccard":
        return resolve_kgram_jaccard_query_terms(
            con,
            term_counts,
            query_term_kgrams,
            kgram_size=kgram_size,
            candidate_selection_mode=candidate_selection_mode,
            candidate_selection_cutoff=candidate_selection_cutoff,
            min_query_term_length=min_query_term_length,
        )

    matches: list[dict[str, Any]] = []
    for query_term in sorted(term_counts):
        if len(query_term) < min_query_term_length:
            continue
        grams = query_term_kgrams.get(query_term, [])
        if not grams:
            continue

        rows = con.execute(
            f"""
            WITH query_grams(gram) AS (
                VALUES {", ".join(f"({duckdb_string(gram)})" for gram in grams)}
            ),
            overlap_counts AS (
                SELECT
                    tk.term,
                    COUNT(DISTINCT tk.gram)::UINTEGER AS overlap,
                    ANY_VALUE(tk.term_kgram_count)::UINTEGER AS term_kgram_count,
                    ANY_VALUE(l.sentence_frequency)::UBIGINT AS sentence_frequency,
                    ANY_VALUE(l.partition_id)::UINTEGER AS partition_id,
                    COUNT(DISTINCT tk.gram)::DOUBLE
                        / ({len(grams)} + ANY_VALUE(tk.term_kgram_count) - COUNT(DISTINCT tk.gram))
                        AS kgram_jaccard
                FROM query_grams qg
                JOIN term_kgrams tk USING (gram)
                JOIN lexicon l USING (term)
                WHERE tk.k = {int(kgram_size)}
                GROUP BY tk.term
            )
            SELECT
                term,
                overlap,
                term_kgram_count,
                sentence_frequency,
                partition_id,
                kgram_jaccard
            FROM overlap_counts
            ORDER BY kgram_jaccard DESC, sentence_frequency ASC, term
            """
        ).fetchall()

        scored_rows: list[dict[str, Any]] = []
        for candidate, overlap, term_kgram_count, sentence_frequency, partition_id, kgram_jaccard in rows:
            candidate = str(candidate)
            score, edit_distance, edit_similarity = term_similarity_score(
                query_term,
                candidate,
                float(kgram_jaccard),
                candidate_score_mode,
                max_edit_distance,
            )
            scored_rows.append(
                {
                    "resolver": "kgram",
                    "query_term": query_term,
                    "matched_term": candidate,
                    "query_tf": float(term_counts[query_term]),
                    "score": round(score, 6),
                    "candidate_score": round(score, 6),
                    "kgram_overlap": int(overlap),
                    "query_kgram_count": len(grams),
                    "term_kgram_count": int(term_kgram_count),
                    "kgram_jaccard": round(float(kgram_jaccard), 6),
                    "edit_distance": edit_distance,
                    "edit_similarity": None if edit_similarity is None else round(edit_similarity, 6),
                    "sentence_frequency": int(sentence_frequency),
                    "partition_id": int(partition_id),
                }
            )

        scored_rows.sort(
            key=lambda row: (
                -float(row["candidate_score"]),
                int(row["sentence_frequency"]),
                str(row["matched_term"]),
            )
        )
        keep_count = (
            1
            if candidate_selection_mode == "best"
            else candidate_count_for_fraction(len(scored_rows), candidate_selection_cutoff)
        )
        for candidate_rank, row in enumerate(scored_rows[:keep_count], start=1):
            row["candidate_rank"] = candidate_rank
            row["candidate_count"] = len(scored_rows)
            matches.append(row)

    return matches


def resolve_query_batch_terms(
    con: Any,
    queries: list[dict[str, Any]],
    *,
    strategy: str,
    candidate_selection_mode: str = "best",
    candidate_selection_cutoff: float = 1.0,
    candidate_score_mode: str = "jaccard",
    min_query_term_length: int = 1,
    max_edit_distance: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve query tokens to indexed vocabulary terms for a batch of queries."""

    if strategy == "exact":
        return resolve_exact_query_batch_terms(con, queries)
    if strategy != "kgram":
        raise ValueError(f"Unsupported query term resolver strategy: {strategy}")
    if candidate_selection_mode not in {"best", "fraction"}:
        raise ValueError("candidate_selection_mode must be 'best' or 'fraction'")
    if not 0.0 <= candidate_selection_cutoff <= 1.0:
        raise ValueError("candidate_selection_cutoff must be between 0 and 1")
    if candidate_score_mode not in {"jaccard", "edit", "max", "mean"}:
        raise ValueError(f"Unsupported candidate score mode: {candidate_score_mode}")
    if candidate_selection_mode == "fraction" and candidate_selection_cutoff <= 0.0:
        return {str(query["query_id"]): [] for query in queries}
    if min_query_term_length <= 0:
        raise ValueError("min_query_term_length must be positive")
    if max_edit_distance < 0:
        raise ValueError("max_edit_distance must be non-negative")
    if not relation_exists(con, "term_kgrams"):
        return {str(query["query_id"]): [] for query in queries}

    if candidate_score_mode == "jaccard":
        return resolve_kgram_jaccard_query_batch_terms(
            con,
            queries,
            candidate_selection_mode=candidate_selection_mode,
            candidate_selection_cutoff=candidate_selection_cutoff,
            min_query_term_length=min_query_term_length,
        )

    results: dict[str, list[dict[str, Any]]] = {}
    for query in queries:
        query_id = str(query["query_id"])
        results[query_id] = resolve_kgram_query_terms(
            con,
            query.get("term_counts", {}),
            query.get("query_term_kgrams", {}),
            kgram_size=int(query.get("kgram_size", 3)),
            candidate_selection_mode=candidate_selection_mode,
            candidate_selection_cutoff=candidate_selection_cutoff,
            candidate_score_mode=candidate_score_mode,
            min_query_term_length=min_query_term_length,
            max_edit_distance=max_edit_distance,
        )
    return results


def resolve_query_terms(
    con: Any,
    term_counts: Counter[str] | dict[str, int],
    *,
    strategy: str,
    query_term_kgrams: dict[str, list[str]] | None = None,
    kgram_size: int = 3,
    candidate_selection_mode: str = "best",
    candidate_selection_cutoff: float = 1.0,
    candidate_score_mode: str = "jaccard",
    min_query_term_length: int = 1,
    max_edit_distance: int = 2,
) -> list[dict[str, Any]]:
    """Resolve query tokens to indexed vocabulary terms."""

    if strategy == "exact":
        return resolve_exact_query_terms(con, term_counts)
    if strategy == "kgram":
        return resolve_kgram_query_terms(
            con,
            term_counts,
            query_term_kgrams or {},
            kgram_size=kgram_size,
            candidate_selection_mode=candidate_selection_mode,
            candidate_selection_cutoff=candidate_selection_cutoff,
            candidate_score_mode=candidate_score_mode,
            min_query_term_length=min_query_term_length,
            max_edit_distance=max_edit_distance,
        )
    raise ValueError(f"Unsupported query term resolver strategy: {strategy}")


def resolved_term_counts(
    matches: list[dict[str, Any]],
    *,
    weight_by_score: bool = True,
) -> dict[str, float]:
    """Collapse resolved term matches into term counts for BM25-style scoring."""

    counts: dict[str, float] = {}
    for match in matches:
        term = str(match["matched_term"])
        score = float(match.get("score", 1.0)) if weight_by_score else 1.0
        weight = float(match.get("query_tf", 1.0)) * score
        counts[term] = counts.get(term, 0.0) + weight
    return counts


def resolved_matches_values_clause(matches: list[dict[str, Any]]) -> str:
    """Return a DuckDB VALUES body for resolved query-token to index-term matches."""

    rows = []
    for match in matches:
        rows.append(
            "("
            f"{duckdb_string(str(match['matched_term']))}, "
            f"{duckdb_string(str(match['query_term']))}, "
            f"{float(match.get('score', 1.0)):.12g}::DOUBLE"
            ")"
        )
    return ", ".join(rows)


def average_indexed_sentence_length(con: Any) -> float:
    row = con.execute("SELECT average_indexed_sentence_length FROM collection_stats LIMIT 1").fetchone()
    value = float(row[0] or 1.0) if row else 1.0
    return value if value > 0.0 else 1.0


def candidate_metadata_sql(con: Any, base_alias: str = "scored") -> tuple[str, str, str, str]:
    has_sentences = relation_exists(con, "sentences")
    has_provenance = relation_exists(con, "document_provenance")
    sentence_select = (
        "s.sentence_text, s.sentence_index, s.char_start, s.char_end"
        if has_sentences
        else "NULL AS sentence_text, NULL AS sentence_index, NULL AS char_start, NULL AS char_end"
    )
    sentence_join = (
        f"LEFT JOIN sentences s ON {base_alias}.sentence_id = s.sentence_id"
        if has_sentences
        else ""
    )
    provenance_select = (
        "dp.subset, dp.shard_id, dp.row_index, dp.source_doc_id, dp.retention_path"
        if has_provenance
        else (
            "NULL AS subset, NULL AS shard_id, NULL AS row_index, "
            "NULL AS source_doc_id, 'unknown' AS retention_path"
        )
    )
    provenance_join = (
        f"LEFT JOIN document_provenance dp ON {base_alias}.doc_id = dp.doc_id"
        if has_provenance
        else ""
    )
    return sentence_select, sentence_join, provenance_select, provenance_join


def index_output_dir(con: Any) -> Path | None:
    """Return the index artifact directory recorded in the DuckDB catalog."""

    if not relation_exists(con, "index_metadata"):
        return None
    try:
        row = con.execute("SELECT output_dir FROM index_metadata LIMIT 1").fetchone()
    except Exception:
        return None
    if not row or not row[0]:
        return None
    return Path(str(row[0])).expanduser()


def posting_partition_ids_for_terms(con: Any, terms: Iterable[str]) -> list[int]:
    """Return term-hash partition ids for resolved index terms."""

    terms = sorted({str(term) for term in terms if str(term)})
    if not terms or not relation_exists(con, "lexicon"):
        return []
    rows = con.execute(
        f"""
        WITH query_terms(term) AS (
            VALUES {", ".join(f"({duckdb_string(term)})" for term in terms)}
        )
        SELECT DISTINCT l.partition_id
        FROM query_terms qt
        JOIN lexicon l USING (term)
        ORDER BY l.partition_id
        """
    ).fetchall()
    return [int(row[0]) for row in rows if row[0] is not None]


def posting_partition_paths_for_terms(con: Any, terms: Iterable[str]) -> list[Path]:
    """Return existing posting partition files for resolved index terms."""

    terms = sorted({str(term) for term in terms if str(term)})
    if not terms:
        return []
    output_dir = index_output_dir(con)
    if output_dir is None:
        return []
    partition_ids = posting_partition_ids_for_terms(con, terms)
    paths = [
        output_dir / "postings" / f"partition_id={partition_id}" / "postings.parquet"
        for partition_id in partition_ids
    ]
    if paths and all(path.exists() for path in paths):
        return paths
    return []


def postings_relation_for_terms(con: Any, terms: Iterable[str]) -> str:
    """Return a postings relation SQL fragment, preferring term-hash partitions."""

    terms = sorted({str(term) for term in terms if str(term)})
    if not terms:
        return "(SELECT term, sentence_id, doc_id, tf FROM postings WHERE FALSE)"
    term_filter = f"term IN {duckdb_string_tuple(terms)}"
    if relation_is_base_table(con, "postings"):
        partition_ids = posting_partition_ids_for_terms(con, terms)
        partition_filter = (
            f"partition_id IN {duckdb_string_tuple(str(partition_id) for partition_id in partition_ids)} AND "
            if partition_ids
            else ""
        )
        return (
            "(SELECT term, sentence_id, doc_id, tf "
            f"FROM postings WHERE {partition_filter}{term_filter})"
        )
    paths = posting_partition_paths_for_terms(con, terms)
    if not paths:
        return f"(SELECT term, sentence_id, doc_id, tf FROM postings WHERE {term_filter})"
    return (
        "(SELECT term, sentence_id, doc_id, tf FROM read_parquet("
        f"{duckdb_string_list(str(path) for path in paths)}, "
        "hive_partitioning = false"
        f") WHERE {term_filter})"
    )


def bm25_score_sql(k1: float, b: float, average_length: float) -> str:
    return f"""
        qtf * ({bm25_unit_score_sql(k1, b, average_length)})
    """


def bm25_unit_score_sql(k1: float, b: float, average_length: float) -> str:
    return f"""
        idf * (
            (tf * ({float(k1)} + 1.0))
            / (
                tf + {float(k1)}
                * (1.0 - {float(b)} + {float(b)} * token_count / {average_length})
            )
        )
    """


def bm25_postings_relation_for_terms(con: Any, terms: Iterable[str]) -> str | None:
    """Return a BM25-ready postings relation when the local cache exposes one."""

    terms = sorted({str(term) for term in terms if str(term)})
    if not terms or not relation_is_base_table(con, "bm25_postings"):
        return None
    partition_ids = posting_partition_ids_for_terms(con, terms)
    partition_filter = (
        f"partition_id IN {duckdb_string_tuple(str(partition_id) for partition_id in partition_ids)} AND "
        if partition_ids
        else ""
    )
    return (
        "(SELECT term, sentence_id, doc_id, bm25_unit "
        f"FROM bm25_postings WHERE {partition_filter}term IN {duckdb_string_tuple(terms)})"
    )


def hit_rows_to_dicts(
    rows: list[tuple[Any, ...]],
    query_id: str,
    query_text: str,
    term_counts: Counter[str] | dict[str, int],
    resolved_counts: dict[str, float],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        matched_terms = [term for term in str(row[4] or "").split(",") if term]
        results.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "query_terms": dict(sorted(term_counts.items())),
                "resolved_query_terms": dict(sorted(resolved_counts.items())),
                "rank": rank,
                "score": float(row[2]),
                "sentence_id": row[0],
                "doc_id": row[1],
                "matched_term_count": int(row[3]),
                "matched_terms": sorted(matched_terms),
                "sentence_text": row[5],
                "sentence_index": row[6],
                "char_start": row[7],
                "char_end": row[8],
                "subset": row[9],
                "shard_id": row[10],
                "row_index": row[11],
                "source_doc_id": row[12],
                "retention_path": row[13],
            }
        )
    return results


def rank_sentence_batch_by_bm25(
    con: Any,
    queries: list[dict[str, Any]],
    top_k: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> dict[str, list[dict[str, Any]]]:
    """Score a batch of precomputed queries with BM25."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    results: dict[str, list[dict[str, Any]]] = {
        str(query["query_id"]): [] for query in queries
    }
    query_term_rows: list[str] = []
    all_resolved_terms: set[str] = set()
    for query in queries:
        query_id = str(query["query_id"])
        resolved_counts = {
            str(term): float(count)
            for term, count in query.get("resolved_counts", {}).items()
            if str(term) and float(count) != 0.0
        }
        all_resolved_terms.update(resolved_counts)
        for term, qtf in sorted(resolved_counts.items()):
            query_term_rows.append(
                f"({duckdb_string(query_id)}, {duckdb_string(term)}, {float(qtf):.12g}::DOUBLE)"
            )
    if not query_term_rows:
        return results

    sentence_select, sentence_join, provenance_select, provenance_join = candidate_metadata_sql(
        con,
        base_alias="limited",
    )
    bm25_postings_relation = bm25_postings_relation_for_terms(con, all_resolved_terms)
    if bm25_postings_relation:
        term_hits_sql = f"""
            SELECT
                qt.query_id,
                p.sentence_id,
                p.doc_id,
                p.term,
                qt.qtf,
                p.bm25_unit::DOUBLE AS bm25_unit
            FROM query_terms qt
            JOIN {bm25_postings_relation} p USING (term)
        """
        score_sql = "qtf * bm25_unit"
    else:
        average_length = average_indexed_sentence_length(con)
        postings_relation = postings_relation_for_terms(con, all_resolved_terms)
        term_hits_sql = f"""
            SELECT
                qt.query_id,
                p.sentence_id,
                p.doc_id,
                p.term,
                p.tf::DOUBLE AS tf,
                qt.qtf,
                l.bm25_idf::DOUBLE AS idf,
                ss.token_count::DOUBLE AS token_count
            FROM query_terms qt
            JOIN {postings_relation} p USING (term)
            JOIN lexicon l USING (term)
            JOIN sentence_stats ss USING (sentence_id)
        """
        score_sql = bm25_score_sql(k1, b, average_length)

    rows = con.execute(
        f"""
        WITH query_terms(query_id, term, qtf) AS (
            VALUES {", ".join(query_term_rows)}
        ),
        term_hits AS (
            {term_hits_sql}
        ),
        scored AS (
            SELECT
                query_id,
                sentence_id,
                any_value(doc_id) AS doc_id,
                SUM({score_sql}) AS score,
                COUNT(DISTINCT term)::UINTEGER AS matched_term_count,
                string_agg(DISTINCT term, ',') AS matched_terms
            FROM term_hits
            GROUP BY query_id, sentence_id
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY query_id
                    ORDER BY score DESC, matched_term_count DESC, sentence_id
                ) AS candidate_rank
            FROM scored
        ),
        limited AS (
            SELECT *
            FROM ranked
            WHERE candidate_rank <= {int(top_k)}
        )
        SELECT
            limited.query_id,
            limited.sentence_id,
            limited.doc_id,
            limited.score,
            limited.matched_term_count,
            limited.matched_terms,
            {sentence_select},
            {provenance_select}
        FROM limited
        {sentence_join}
        {provenance_join}
        ORDER BY limited.query_id, limited.candidate_rank
        """
    ).fetchall()

    query_lookup = {str(query["query_id"]): query for query in queries}
    for row in rows:
        query_id = str(row[0])
        query = query_lookup[query_id]
        matched_terms = [term for term in str(row[5] or "").split(",") if term]
        results[query_id].append(
            {
                "query_id": query_id,
                "query_text": str(query["query_text"]),
                "query_terms": dict(sorted(query["term_counts"].items())),
                "resolved_query_terms": dict(sorted(query["resolved_counts"].items())),
                "rank": len(results[query_id]) + 1,
                "score": float(row[3]),
                "sentence_id": row[1],
                "doc_id": row[2],
                "matched_term_count": int(row[4]),
                "matched_terms": sorted(matched_terms),
                "sentence_text": row[6],
                "sentence_index": row[7],
                "char_start": row[8],
                "char_end": row[9],
                "subset": row[10],
                "shard_id": row[11],
                "row_index": row[12],
                "source_doc_id": row[13],
                "retention_path": row[14],
            }
        )
    return results


def rank_sentences_by_bm25(
    con: Any,
    query_id: str,
    query_text: str,
    term_counts: Counter[str] | dict[str, int],
    resolved_counts: dict[str, float],
    top_k: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Score one precomputed query with BM25 over resolved lexicon terms."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not resolved_counts:
        return []

    sentence_select, sentence_join, provenance_select, provenance_join = candidate_metadata_sql(
        con,
        base_alias="ranked",
    )
    bm25_postings_relation = bm25_postings_relation_for_terms(con, resolved_counts)
    if bm25_postings_relation:
        term_hits_sql = f"""
            SELECT
                p.sentence_id,
                p.doc_id,
                p.term,
                qt.qtf,
                p.bm25_unit::DOUBLE AS bm25_unit
            FROM query_terms qt
            JOIN {bm25_postings_relation} p USING (term)
        """
        score_sql = "qtf * bm25_unit"
    else:
        average_length = average_indexed_sentence_length(con)
        postings_relation = postings_relation_for_terms(con, resolved_counts)
        term_hits_sql = f"""
            SELECT
                p.sentence_id,
                p.doc_id,
                p.term,
                p.tf::DOUBLE AS tf,
                qt.qtf,
                l.bm25_idf::DOUBLE AS idf,
                ss.token_count::DOUBLE AS token_count
            FROM query_terms qt
            JOIN {postings_relation} p USING (term)
            JOIN lexicon l USING (term)
            JOIN sentence_stats ss USING (sentence_id)
        """
        score_sql = bm25_score_sql(k1, b, average_length)

    rows = con.execute(
        f"""
        WITH query_terms(term, qtf) AS (
            VALUES {values_clause(resolved_counts)}
        ),
        term_hits AS (
            {term_hits_sql}
        ),
        scored AS (
            SELECT
                sentence_id,
                any_value(doc_id) AS doc_id,
                SUM({score_sql}) AS score,
                COUNT(DISTINCT term)::UINTEGER AS matched_term_count,
                string_agg(DISTINCT term, ',') AS matched_terms
            FROM term_hits
            GROUP BY sentence_id
        ),
        ranked AS (
            SELECT *
            FROM scored
            ORDER BY score DESC, matched_term_count DESC, sentence_id
            LIMIT {int(top_k)}
        )
        SELECT
            ranked.sentence_id,
            ranked.doc_id,
            ranked.score,
            ranked.matched_term_count,
            ranked.matched_terms,
            {sentence_select},
            {provenance_select}
        FROM ranked
        {sentence_join}
        {provenance_join}
        ORDER BY ranked.score DESC, ranked.matched_term_count DESC, ranked.sentence_id
        """
    ).fetchall()

    return hit_rows_to_dicts(rows, query_id, query_text, term_counts, resolved_counts)


def rank_sentences_by_term_similarity(
    con: Any,
    query_id: str,
    query_text: str,
    term_counts: Counter[str] | dict[str, int],
    resolved_matches: list[dict[str, Any]],
    top_k: int,
    sentence_score_mode: str = "jaccard",
) -> list[dict[str, Any]]:
    """Rank candidate sentences from resolved term matches."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not resolved_matches:
        return []
    if sentence_score_mode not in {"jaccard", "overlap"}:
        raise ValueError(f"Unsupported sentence score mode: {sentence_score_mode}")

    sentence_select, sentence_join, provenance_select, provenance_join = candidate_metadata_sql(
        con,
        base_alias="ranked",
    )
    postings_relation = postings_relation_for_terms(
        con,
        {str(match["matched_term"]) for match in resolved_matches},
    )
    query_unique_terms = max(1, len(term_counts))
    fuzzy_intersection_sql = "SUM(bqts.query_term_score)"
    score_sql = (
        f"""
        {fuzzy_intersection_sql}
            / (
                {query_unique_terms}
                + any_value(ss.unique_terms)::DOUBLE
                - {fuzzy_intersection_sql}
            )
        """
        if sentence_score_mode == "jaccard"
        else fuzzy_intersection_sql
    )

    rows = con.execute(
        f"""
        WITH resolved_terms(term, query_term, term_score) AS (
            VALUES {resolved_matches_values_clause(resolved_matches)}
        ),
        term_sentence_matches AS (
            SELECT
                p.sentence_id,
                p.doc_id,
                rt.query_term,
                rt.term,
                rt.term_score
            FROM resolved_terms rt
            JOIN {postings_relation} p USING (term)
        ),
        best_query_term_scores AS (
            SELECT
                sentence_id,
                any_value(doc_id) AS doc_id,
                query_term,
                MAX(term_score) AS query_term_score
            FROM term_sentence_matches
            GROUP BY sentence_id, query_term
        ),
        scored AS (
            SELECT
                bqts.sentence_id,
                any_value(bqts.doc_id) AS doc_id,
                {fuzzy_intersection_sql} AS fuzzy_intersection,
                COUNT(*)::UINTEGER AS matched_query_term_count,
                any_value(ss.unique_terms)::DOUBLE AS candidate_unique_terms,
                {score_sql} AS score
            FROM best_query_term_scores bqts
            JOIN sentence_stats ss USING (sentence_id)
            GROUP BY bqts.sentence_id
        ),
        matched_terms AS (
            SELECT
                sentence_id,
                string_agg(DISTINCT term, ',') AS matched_terms
            FROM term_sentence_matches
            GROUP BY sentence_id
        ),
        ranked AS (
            SELECT
                scored.sentence_id,
                scored.doc_id,
                scored.score,
                scored.matched_query_term_count,
                scored.fuzzy_intersection,
                scored.candidate_unique_terms,
                matched_terms.matched_terms
            FROM scored
            JOIN matched_terms USING (sentence_id)
            ORDER BY scored.score DESC, scored.matched_query_term_count DESC, scored.sentence_id
            LIMIT {int(top_k)}
        )
        SELECT
            ranked.sentence_id,
            ranked.doc_id,
            ranked.score,
            ranked.matched_query_term_count,
            ranked.matched_terms,
            ranked.fuzzy_intersection,
            ranked.candidate_unique_terms,
            {sentence_select},
            {provenance_select}
        FROM ranked
        {sentence_join}
        {provenance_join}
        ORDER BY ranked.score DESC, ranked.matched_query_term_count DESC, ranked.sentence_id
        """
    ).fetchall()

    results: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        matched_terms = [term for term in str(row[4] or "").split(",") if term]
        results.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "query_terms": dict(sorted(term_counts.items())),
                "rank": rank,
                "score": float(row[2]),
                "sentence_score_mode": sentence_score_mode,
                "sentence_id": row[0],
                "doc_id": row[1],
                "matched_term_count": int(row[3]),
                "matched_terms": sorted(matched_terms),
                "fuzzy_intersection": float(row[5]),
                "candidate_unique_terms": int(row[6]),
                "query_unique_terms": query_unique_terms,
                "sentence_text": row[7],
                "sentence_index": row[8],
                "char_start": row[9],
                "char_end": row[10],
                "subset": row[11],
                "shard_id": row[12],
                "row_index": row[13],
                "source_doc_id": row[14],
                "retention_path": row[15],
            }
        )
    return results
