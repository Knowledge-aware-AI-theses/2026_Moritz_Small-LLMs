# 02 Vocabulary

This subproject builds query artifacts from fact JSONL files.

## Current Scope

The current implementation intentionally reads only the `query_entity` field.
It does not extract terms from `sentence`, `nes`, `triples`, `quadruples`,
predicates, objects, contexts, or any other fact fields.

This is deliberate. The first corpus-reduction pass should answer one narrow
question:

> Which normalized query entities should be searched in the OLMo-mix documents?

Richer terms from sentences and tuples are useful for topic filtering,
embedding codebook construction, indexing, reranking, semantic rescue, and
tracing, but they are separate artifacts from the query-entity vocabulary.

The base assumption is testable rather than absolute: documents relevant to a
generated fact about a query entity should usually mention that query entity or
a close surface variant. Cases such as `Barack Obama` versus `44th President of
the US` are expected failure modes for exact lexical filtering and motivate the
later semantic-rescue pass.

## Outputs

The vocabulary builder writes one JSONL artifact:

- `02_vocabulary/outputs/query_entities.jsonl`

When several JSONL files are supplied, their rows are concatenated and exact
duplicate `query_entity` values are removed before the suffix-containment rule is
computed. Each output row is one deduplicated normalized candidate search
entity. The row preserves enough provenance to inspect which original query
entities produced it.

Overlapping entities should be interpreted as an inspectable normalization
graph rather than as irreversible deletion. Shorter terms that overlap longer
specific entities may be omitted, retained, or downweighted depending on the
cluster and experiment policy. For example, `The Hanging Gardens of Babylon`
and `Babylon` should preserve both observed forms and make any suppression of a
broad form visible in the JSONL artifact.

The containment check is implemented as suffix lookup, not as an all-vs-all
entity comparison. The builder first creates the global normalized entity set,
then each entity generates its own suffix candidates and checks those candidates
against the set. A suffix can shorten a longer entity only when spaCy tags the
token before that suffix as an adposition (`ADP`). This keeps the check
proportional to the number of entity tokens rather than the number of entity
pairs, without maintaining a project-specific linker word list.

After the suffix-containment rule has produced candidate search terms, the
builder applies cheap search-term cleanup for subcorpus filtering:

- Leading spaCy stopwords are removed from multi-token terms, so
  `the arabian peninsula` becomes `arabian peninsula`.
- Dangling trailing spaCy stopwords are removed, so `book of daniel in the`
  becomes `book of daniel`.
- Stopword-only terms such as `the`, `of`, or `of the` are removed.
This is a separate post-vocabulary filter because such terms would match a huge
fraction of the corpus and make the reduced subcorpus unusably large. Multi-word
entities that contain stopwords plus content words, such as `book of daniel`,
are retained for inspection and can be made more aggressive later if needed.
Stopword detection uses spaCy's built-in English stopword list; it does not use
a project-maintained stopword file.

## Integrated spaCy Filter

The builder runs the spaCy vocabulary filter in the same process and stores the
intermediate terms and decisions as columns in `query_entities.jsonl`. This
keeps the original vocabulary inspectable without computing spaCy annotations in
a separate script. The spaCy pass uses `nlp.pipe(...)`; `--workers` controls
both spaCy worker processes and the independent suffix-lookup workers.

It applies:

- Predicate-fragment truncation, such as `achaemenid empire established` to
  `achaemenid empire`, or `book of jonah describes jonah's` to `book of jonah`.
- Prefix subsumption: if `pergamon` exists, longer terms such as `pergamon
  altar`, `pergamon museum`, and `pergamon palace` are removed because searching
  for `pergamon` already retrieves those documents. The same applies after
  predicate truncation: if `achaemenid empire established` becomes `achaemenid
  empire`, it can still be removed if `achaemenid` is already present.
- A `keep_for_subcorpus` flag that downstream corpus filtering uses to ignore
  diagnostic rows that were removed by any vocabulary filter.

The integrated filter requires the transformer model:

```bash
python3 -m spacy download en_core_web_trf
```

Fields:

| field | meaning |
| --- | --- |
| `search_entity` | final normalized entity string to search for when `keep_for_subcorpus` is true |
| `search_normalized` | same final normalized value, kept explicit for downstream matching |
| `base_search_normalized` | deterministic query-entity search term before spaCy filtering |
| `spacy_search_normalized` | search term after predicate-fragment truncation and cleanup |
| `keep_for_subcorpus` | whether subcorpus creation should use this row |
| `first_stage_is_stopword_only` | whether the deterministic stage identified a stopword-only term |
| `spacy_is_stopword_only` | whether the spaCy-filtered term is stopword-only |
| `spacy_prefix_subsumed_by` | retained prefix terms that make this row redundant |
| `spacy_removed_predicates` | predicate-like fragments removed from the candidate term |
| `frequency` | number of input records whose `query_entity` maps to this search entity |
| `source_query_entities` | normalized original query entities that map to this row |
| `observed_forms` | original observed query-entity strings after light quote/whitespace cleanup |
| `shortened_source_entities` | source entities shortened by the containment rule |
| `removed_suffix_entities` | contained query entities removed from longer names |

## Normalization

Normalization is shared with the future subcorpus matching stage through
`olmo2ir.normalization.normalize_text`.

It currently applies:

- Unicode NFKC normalization.
- Leading/trailing whitespace removal.
- Case folding.
- Whitespace collapse.
- Removal of double quotation marks used as extraction artifacts.

The same normalization should be applied to document text before rapidfuzz or
other fuzzy matching is used in `03_subcorpus`.

## Containment Rule

If one query entity ends with another query entity through an adposition that
spaCy identifies, the longer entity is shortened for search.

Example:

| observed query entities | output search entities |
| --- | --- |
| `The Hanging Gardens of Babylon`, `Babylon` | `the hanging gardens`, `babylon` |

This makes the search less strict while still preserving both source entities in
the JSONL for inspection.

The rule is intentionally conservative. It only fires for suffix containment
when the token before the suffix is tagged by spaCy as an adposition. A case
like `the Hanging Gardens` and `Hanging Gardens` is not shortened to `the`.

## Usage

```bash
python 02_vocabulary/build_vocabulary.py \
  --output-dir 02_vocabulary/outputs \
  --spacy-model en_core_web_trf \
  --workers 8
```

By default, this reads fact JSONL files from `02_vocabulary/inputData`.

Equivalent explicit output path:

```bash
python 02_vocabulary/build_vocabulary.py \
  --input-dir 02_vocabulary/inputData \
  --input-glob "*.jsonl" \
  --output-file 02_vocabulary/outputs/query_entities.jsonl \
  --spacy-model en_core_web_trf \
  --workers 8
```

Specific files can also be supplied directly:

```bash
python 02_vocabulary/build_vocabulary.py \
  --input quadruplifiedFactsBabylonSubcrawlLooseFreeChoice.jsonl \
  --input triplifiedFactsBabylonSubcrawlLoose.jsonl \
  --output-file 02_vocabulary/outputs/query_entities.jsonl
```

The inspection notebook
`02_vocabulary/inspect_vocabulary.ipynb` reads this single JSONL file and is
meant for qualitative review of the resulting query-entity vocabulary. It has
one compact display block that shows the original query-entity vocabulary, the
processed vocabulary term, and the optional frequency post-filtered term side
by side for each row.

## Lightweight Frequency Post-Filter

Very common single-word search terms can be scored and marked in a separate
local post-processing step:

```bash
python3 02_vocabulary/filter_common_vocabulary.py \
  --input-file 02_vocabulary/outputs/query_entities_spacy_filtered.jsonl \
  --output-file 02_vocabulary/outputs/query_entities_frequency_filtered.jsonl \
  --zipf-threshold 5.0
```

This script uses the lightweight `wordfreq` package and does not rerun the
vocabulary builder or spaCy. If needed, install it locally with:

```bash
python3 -m pip install wordfreq
```

The post-filter writes every input row back out with additional audit columns,
including `wordfreq_zipf`, `wordfreq_token_zipfs`,
`frequency_filter_removed`, `frequency_filter_reason`,
`post_filter_search_normalized`, and `keep_after_frequency_filter`.

By default, only kept single-token terms whose Zipf frequency is at or above the
threshold are removed from the derived keep set. Multi-token terms are scored
for inspection but retained unless `--filter-multi-token` is passed.
Subcorpus scanning scripts should use this post-filtered JSONL as their
vocabulary input.

## Topic Query Preparation

Topic filtering is separate from the first query-entity vocabulary artifact.
Facts or produced sentences from `02_vocabulary/inputData` should also be
classified with Ai2's WebOrganizer/fastText topic classifier to derive the set
of topics that should be searched for:

```text
https://huggingface.co/allenai/dolma3-fasttext-weborganizer-topic-classifier/tree/main
```

That topic set is then used by `03_subcorpus` as the first CPU prefilter over
`wiki`, and later over `dclm` and other selected subsets.

Do not mix topic labels into `query_entities.jsonl`. The query-entity
vocabulary remains the deterministic lexical filter artifact; topic labels are
a separate pipeline artifact.

Command:

```bash
python 02_vocabulary/create_topic_collection.py \
  --input-dir 02_vocabulary/inputData \
  --output-dir 02_vocabulary/outputs \
  --fasttext-model /path/to/dolma3-fasttext-weborganizer-topic-classifier/model.bin
```

The default is `--top-k 1`, assigning one best topic label per produced
sentence. Increase `--top-k` only for an explicit recall experiment.

For smoke tests without the fastText model, pass `--keyword-topic-map` with a
small JSON object such as `{"ancient": ["ancient", "gardens"]}`.

Outputs:

| path | meaning |
| --- | --- |
| `topic_collection.json` | aggregate topic counts and run configuration |
| `topic_sentences.jsonl` | produced sentence text with per-sentence topic scores |

## Facts-Block Topic Query Preparation

Raw knowledge-crawl files in `02_vocabulary/topicClassificationInputData` use a
different shape: each row has a multiline `facts` field with the crawl's fact
block. To classify that higher-context text without overwriting the
produced-sentence topic artifact, use:

```bash
python 02_vocabulary/create_facts_topic_collection.py \
  --input-dir 02_vocabulary/topicClassificationInputData \
  --output-dir 02_vocabulary/outputs/facts_topic_collection \
  --top-k 3 \
  --fasttext-model /path/to/dolma3-fasttext-weborganizer-topic-classifier/model.bin
```

The Slurm wrapper is:

```bash
sbatch slurm/02_facts_topic_collection.sh
```

Outputs:

| path | meaning |
| --- | --- |
| `facts_topic_collection/topic_collection_k3.json` | aggregate topic counts and run configuration for downstream `03_subcorpus` topic filtering |
| `facts_topic_collection/topic_facts_k3.jsonl` | crawl `facts` blocks with per-block topic scores |

The `k` suffix is derived from `--top-k`, so recomputing with several values in
the same output directory does not overwrite earlier runs.

## Sentence Embedding Cache

Compute reusable embeddings for produced sentences before building the
codebook. This avoids embedding the same `02_vocabulary/inputData` sentences
again when tuning codebook size or k-means settings.

Command:

```bash
python 02_vocabulary/create_sentence_embeddings.py \
  --input-dir 02_vocabulary/inputData \
  --output-dir 02_vocabulary/outputs/sentence_embeddings
```

The default production embedding model is `BAAI/bge-small-en-v1.5`. Pass
`--embedding-model` only when intentionally rebuilding all downstream codebook
and semantic-rescue artifacts with a different model. The script preflights the
SentenceTransformers model with Hugging Face Hub, downloading it into the
configured cache if needed.

Pass repeated or comma-separated `--device` values to use
SentenceTransformer's multi-process encoder across multiple allocated devices,
for example `--device cuda:0,cuda:1`.

Outputs:

| path | meaning |
| --- | --- |
| `sentence_embeddings.npz` | compressed `vectors` array for unique produced sentences |
| `sentences.jsonl` | vector index and sentence text |
| `manifest.json` | model, input files, vector count, and dimensions |

## Codebook Vector Preparation

The codebook builder clusters representative embedding vectors from the
reusable sentence embedding cache.

The codebook vectors represent the contents we want to recover during semantic
rescue. Fewer vectors make document comparisons faster but reduce recall; more
vectors increase recall but cost more comparison time during semantic rescue.
Keep the embedding model, clustering policy, vector count, and threshold
configuration inspectable in the manifest. The codebook artifact itself should
not preserve per-source provenance; it is just a compact set of centroids that
roughly approximates the input content.

Command:

```bash
python 02_vocabulary/create_codebook_vectors.py \
  --sentence-embeddings 02_vocabulary/outputs/sentence_embeddings/sentence_embeddings.npz \
  --output-dir 02_vocabulary/outputs/codebook \
  --codebook-size 512 \
  --target-cluster-cosine 0.8 \
  --cluster-quality-stat p10
```

The builder always uses auto-tuned bisecting MiniBatchKMeans. It starts with
`--initial-codebook-size 1` by default and repeatedly splits the cluster with
the lowest selected cosine statistic until the target is met or the maximum
`--codebook-size` is reached. The default maximum is `512`, the default target
is `--target-cluster-cosine 0.8`, and the default cluster quality statistic is
`p10`. `--kmeans-iterations` is the MiniBatchKMeans iteration limit for each
local two-way split; it is not the number of outer auto-tuning split steps.

Outputs:

| path | meaning |
| --- | --- |
| `codebook_vectors.npz` | compressed `vectors` array of codebook centroids |
| `cluster_quality.jsonl` | per-cluster member counts and cosine-to-centroid cohesion statistics |
| `manifest.json` | model, clustering method, input vector count, codebook vector count, dimensions, cluster cosine summary, and input files |
