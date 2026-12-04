# Later Idea: Exact-Match Index over the Reduced Subcorpus

## Summary

Consider adding an optional exact-match index over the reduced, normalized
subcorpus after `03_subcorpus` has selected candidate documents/windows. This
would support exact phrase, n-gram, and span lookup for downstream evidence
verification without attempting to build a storage-expensive exact-match index
over the full OLMo-mix corpus.

The intended scope is explicitly:

```text
full OLMo-mix
    -> topic-prefiltered plus lexical/semantic-rescue subcorpus
       -> lexical/static retrieval index
       -> optional exact-match index over the reduced subcorpus
```

The exact-match index should not be used as the first full-corpus reduction
mechanism.

## Motivation

The main retrieval index should remain high-recall and ranking-oriented. It
needs normalization, entity variants, sentence/window scoring, tuple-derived
query plans, and provenance-aware top-k candidate generation.

An exact-match index would cover a different use case:

- Check whether a generated sentence fragment occurs verbatim.
- Count exact phrase or n-gram occurrences inside the retained subcorpus.
- Retrieve enclosing documents, sentences, or windows for exact spans.
- Verify entity aliases, tuple subject/object phrases, quoted strings, or other
  distinctive context strings.
- Support contamination-style and memorization-style analyses over the
  already-reduced corpus.

This makes it a useful evidence/provenance layer for `05_tracing`, not a
replacement for BM25-style or richer lexical retrieval.

## Candidate Engines

Possible implementations include:

- Original Infini-gram-style suffix-array indexing for arbitrary-length n-gram
  counting and document retrieval.
- Infini-gram mini/FM-index style indexing if the released tooling is practical
  for local/HPC use and the compressed storage trade-off is favorable.
- A simpler exact phrase prototype first, if the reduced subcorpus is small
  enough and the goal is to validate query patterns before choosing an engine.

The engine choice should wait until the reduced subcorpus size and expected
query patterns are measured.

## Query Surface

Useful query types:

- `count(phrase)`: number of exact occurrences.
- `search(phrase, top_k)`: enclosing sentences/windows/documents containing an
  exact phrase.
- `search_any([phrase...])`: retrieve spans matching any alias or variant.
- `search_all([phrase...])`: retrieve documents/windows containing all required
  phrases, useful for subject/object co-occurrence checks.
- Optional CNF-style phrase expressions if supported by the chosen engine.

Query inputs can be derived from:

- query entities and aliases,
- generated sentence substrings,
- tuple subjects and objects,
- normalized context strings,
- manually selected distinctive phrases from error analysis.

Predicates and paraphrases should still be handled primarily by the ranked
retrieval/tracing layers unless there is a strong exact lexical phrase to test.

## Integration Point

The exact-match index should live under `04_index` as an optional backend, with
artifacts separate from the main inverted index. A possible output layout:

```text
04_index/
  build_index.py
  exact_match/
    build_exact_index.py
```

For large runs, the build should be resumable and partitioned by subcorpus
shard or document chunk. The manifest should record:

- source subcorpus manifest/version,
- tokenizer or byte/text normalization assumptions,
- indexed unit granularity,
- index engine and version,
- artifact paths and sizes,
- build command and resource settings.

## Open Questions

- Should the exact index operate over raw UTF-8 text, whitespace-normalized
  text, or tokenizer ids?
- Should matches return document spans, sentence ids, window ids, or all three?
- How should exact phrase matching interact with case folding and punctuation?
- Is an Infini-gram-compatible tokenizer useful, or is corpus-native text search
  more interpretable for fact tracing?
- What reduced-subcorpus size makes suffix-array/FM-index construction worth
  the operational complexity?

## Recommendation

Keep this as a later optional backend. First build and evaluate the reduced
subcorpus plus the main lexical index. Once representative query patterns and
subcorpus size are known, prototype the exact-match interface over the reduced
subcorpus and then choose the concrete engine.
