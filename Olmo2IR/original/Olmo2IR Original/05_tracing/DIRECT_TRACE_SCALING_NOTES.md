# Direct Trace Scaling Notes

These notes capture follow-up ideas for scaling exact direct BM25 tracing beyond
the current cached wiki-scale runs.

## Current Exact Path

The direct trace job currently materializes a node-local raw `postings` table at
startup, one term-hash partition at a time. Per-query scoring filters that local
table by the resolved terms and partition ids, joins the cached `lexicon` and
`sentence_stats`, and computes exact BM25.

There is also an opt-in `bm25_postings` cache mode. That table bakes in the
run-static BM25 values:

- term IDF
- sentence length normalization
- `k1`
- `b`

Per-query scoring then only needs `SUM(qtf * bm25_unit)` over the matched
postings. This is still exact BM25 for the filtered index, but the build is
heavier because every posting has to be enriched with sentence statistics.
Enable it only for controlled benchmarks with enough memory headroom.

## Query Batching

The first batching step is to resolve and score several query sentences in
DuckDB plans. For the default Jaccard k-gram resolver, resolution batches this
shape:

```sql
query_grams(query_id, query_term, gram, k)
JOIN term_kgrams ON term_kgrams.gram = query_grams.gram
GROUP BY query_id, query_term, term
```

Then BM25 scoring batches this shape:

```sql
query_terms(query_id, term, qtf)
JOIN postings USING (term)
GROUP BY query_id, sentence_id
```

This should reduce per-query planning overhead and give DuckDB a larger amount
of work per query execution. The tradeoff is a larger intermediate k-gram
overlap table and a larger intermediate BM25 score table, so the batch size
should stay configurable.

Early wiki-scale runs with `query_batch_size=8` did not improve throughput
meaningfully and one long run ended with a native DuckDB segmentation fault near
walltime. Keep the production default at `1` unless a smaller controlled
benchmark shows a clear win.

## Partition-Block Processing

For indexes too large to materialize all cached postings at once, invert the
processing loop:

```text
for posting partition block:
  materialize postings or bm25_postings for this block
  score all query batches against this block
  update one top-k heap per query
merge/finalize the heaps after every block has been processed
```

This remains exact as long as every posting block is processed once and each
query keeps its global top-k candidates across blocks. It bounds memory by the
chosen partition block size instead of the full postings table.

Important implementation detail: the final candidate metadata joins should
happen after the global top-k merge, not once per block.

## NRA / WAND Direction

A deeper rewrite would use an IR-style early termination strategy such as NRA,
MaxScore, WAND, or block-max WAND. That can avoid scoring every candidate
sentence, especially for broad terms, but it requires additional index data:

- impact-ordered or score-ordered posting lists
- per-term upper bounds
- preferably block-level upper bounds
- a custom top-k loop outside the current SQL aggregate shape

This is a separate retrieval engine rather than a table-ordering tweak. It is
worth considering only if exact DuckDB batching plus partition-block processing
is still too slow at larger corpus scale.
