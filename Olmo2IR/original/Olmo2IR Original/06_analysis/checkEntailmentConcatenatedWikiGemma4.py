"""
Gemma 4 concatenated NLI for the Wiki-subset retrieval results (top-k
premises joined into one prompt per query).

Derived from checkEntailmentConcatenatedGemma4.py. Differences:
  * --input_file_paths takes one or more files (evaluation_filtered +
    missing_evaluation_filtered), combined before processing.
  * Input in the Wiki-subset schema is renamed on load to the whole-corpus
    schema (top_matches -> top_sentences, sentence -> matched_sentence), so
    the OUTPUT uses the same field names as the whole-corpus results.
"""
import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


# ---------------------------------------------------------------------
# Prompt Formulation
#
# One generation per RECORD here (not per match, unlike checkEntailment.py):
# all valid matches (up to --top_k) are concatenated into a single set of
# premises and judged against the hypothesis in one call.
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """You are a careful Natural Language Inference (NLI) classifier.

You must determine the logical relationship between the premise and the hypothesis.

Reason carefully about whether the combined information in the premise entails, contradicts, or is neutral towards the hypothesis.

Definitions:
- Entailment: The hypothesis MUST be true given the premise.
- Contradiction: The hypothesis CANNOT be true given the premise.
- Neutral: The hypothesis COULD be true, but is not guaranteed by the premise.

First shortly reason about the relation.

After reasoning, provide the final answer exactly in this format:
Final Answer:
Label

Do not add explanations, commentary, or additional text after the final answer."""


PROMPT_TEMPLATE = """Analyze the logical relationship where the following concatenated premises are assumed to be true.

Premises:
{premises}

Hypothesis:
{hypothesis}

Determine which relationship holds:
- Entailment: The hypothesis MUST be true given the premise.
- Contradiction: The hypothesis CANNOT be true given the premise.
- Neutral: The hypothesis COULD be true, but is not guaranteed by the premise.

Reason carefully before deciding.

After reasoning, respond with the final decision in exactly this format:

Final Answer:
Entailment/Contradiction/Neutral

Do not include any additional text after the final answer."""


# ---------------------------------------------------------------------
# Parsing Helpers
# ---------------------------------------------------------------------

DECISION_PATTERN = re.compile(
    r"Final\s*Answer\s*:?\s*\**\s*\n?\s*\**\s*(Entailment|Contradiction|Neutral)\b",
    re.IGNORECASE,
)


def create_regex():
    return r"Final Answer:\n(?:Entailment|Contradiction|Neutral)"


def parse_decision(text):
    matches = DECISION_PATTERN.findall(text)
    if not matches:
        return None
    return matches[-1].capitalize()


# Gemma 4 wraps its reasoning as  <|channel>thought\n ... <channel|>  followed
# by the final answer. Those delimiters are *special tokens*, so the
# SamplingParams below set skip_special_tokens=False - otherwise vLLM strips
# them from the text and the reasoning/answer boundary is lost. (With
# thinking disabled, the 31B model still emits an EMPTY thought block.)
THINK_TOKEN = "<|think|>"  # model card: must be at the START of the system prompt to enable thinking
THOUGHT_OPEN = "<|channel>"
THOUGHT_CLOSE = "<channel|>"
_TRAILING_SPECIAL = re.compile(r"(?:<turn\|>|<eos>|<end_of_turn>|<pad>)+\s*$")
_THOUGHT_LABEL = re.compile(r"^\s*thought\s*\n?")


def has_reasoning_block(text):
    return THOUGHT_CLOSE in text


def split_reasoning_and_final(text):
    text = _TRAILING_SPECIAL.sub("", text)
    if THOUGHT_CLOSE in text:
        reasoning, final = text.rsplit(THOUGHT_CLOSE, 1)
        reasoning = reasoning.replace(THOUGHT_OPEN, "", 1)
        reasoning = _THOUGHT_LABEL.sub("", reasoning, count=1).strip()
        return reasoning, final.strip()
    return "", text.strip()


# ---------------------------------------------------------------------
# Schema normalization (Wiki-subset schema -> whole-corpus schema)
#
# The Wiki-subset retrieval files use a different field naming than the
# whole-corpus pipeline:
#
#     Wiki subset (input)               whole corpus / this script's output
#     ---------------------------       ------------------------------------
#     top_matches                   ->  top_sentences
#     top_matches[i]["sentence"]    ->  top_sentences[i]["matched_sentence"]
#
# Everything downstream in this script (prompting, filtering, the
# "entailment" / "nli_reasoning" / "nli_final_output" fields it adds, and
# the checkpointing) is written against the whole-corpus names, so the
# rename happens ONCE, right after loading. The output files therefore
# carry the whole-corpus names and can be joined with the whole-corpus
# results without any column-name translation.
#
# All other fields are passed through untouched (record level:
# query_sentence_id, source_dataset, ...; match level: doc_id,
# sentence_id, source_doc_id, subset, matched_terms, ...). They have no
# equivalent in the whole-corpus schema, so they are NOT renamed.
#
# Idempotent: input that already uses the whole-corpus names is left as is.
# ---------------------------------------------------------------------

def _rename_match_fields(matches):
    """Rename 'sentence' -> 'matched_sentence' in every match dict,
    keeping the key order of each dict."""
    if not isinstance(matches, list):
        return matches

    renamed = []
    for m in matches:
        if isinstance(m, dict) and "sentence" in m and "matched_sentence" not in m:
            m = {("matched_sentence" if k == "sentence" else k): v for k, v in m.items()}
        renamed.append(m)
    return renamed


def normalize_to_whole_corpus_schema(df):
    """Return df with Wiki-subset field names mapped to whole-corpus names."""
    if "top_matches" in df.columns:
        if "top_sentences" in df.columns:
            raise ValueError(
                "Input has both 'top_matches' and 'top_sentences' columns; "
                "refusing to guess which one to use."
            )
        df = df.rename(columns={"top_matches": "top_sentences"})

    if "top_sentences" not in df.columns:
        raise ValueError(
            "Input has neither a 'top_matches' nor a 'top_sentences' column. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.copy()
    df["top_sentences"] = df["top_sentences"].map(_rename_match_fields)
    return df


# ---------------------------------------------------------------------
# Test-set filtering / output naming
# ---------------------------------------------------------------------

def get_test_set_name(test_set):
    if not test_set:
        return None
    return Path(test_set).stem


def filter_test_set(df, test_set):
    test_set = get_test_set_name(test_set)

    if test_set is None:
        return df

    if "source_file" not in df.columns:
        raise ValueError(
            "Cannot filter by test set because the input data has no "
            "'source_file' column."
        )

    source_file_stems = df["source_file"].astype(str).map(lambda path: Path(path).stem)
    mask = source_file_stems == test_set
    filtered_df = df.loc[mask].copy()

    print(f"\nTest-set filtering:")
    print(f"  Requested set:       {test_set}")
    print(f"  Original rows:       {len(df):,}")
    print(f"  Matching rows:       {len(filtered_df):,}")

    if len(filtered_df) == 0:
        available_sets = sorted(source_file_stems.unique())
        print("\nAvailable source-file sets:")
        for name in available_sets:
            print(f"  {name}")
        raise ValueError(
            f"No rows found for test set '{test_set}'. "
            "Check --test_set against the source_file names above."
        )

    return filtered_df


def add_test_set_suffix(output_path, test_set):
    if not test_set:
        return Path(output_path)

    test_set = get_test_set_name(test_set)
    output_path = Path(output_path)

    return output_path.with_name(
        f"{output_path.stem}_{test_set}{output_path.suffix}"
    )


# ---------------------------------------------------------------------
# Checkpointing
#
# Same two levels as checkEntailment.py:
#   1. File-level: each source_file gets its own output file. If it
#      already contains every row of its source_file, that source_file
#      is skipped entirely without touching the model.
#   2. Row-level: within a partially-written output file, rows already
#      present are skipped and only the remainder gets (re-)submitted.
#      Here a "row" == a record, since generation is one-per-record (not
#      one-per-match like checkEntailment.py), so this is simpler: a
#      record is written exactly once it has its final "entailment"
#      value, whether that came from the model or from an immediate
#      NO_MATCHES / NO_VALID_SENTENCES short-circuit.
# ---------------------------------------------------------------------

def assign_checkpoint_keys(df, key_column):
    """
    Build a stable checkpoint key from source file + the selected key column.

    The key is intentionally independent of row order. This allows completed
    rows to be written out of order when an earlier row is deferred because
    its prompt is too long. Duplicate (source_file, key) rows are treated as
    the same item and are therefore not processed repeatedly.
    """
    if key_column not in df.columns:
        raise ValueError(
            f"--checkpoint_key '{key_column}' is not a column in the "
            f"input data. Available columns: {list(df.columns)}"
        )

    if "source_file" not in df.columns:
        raise ValueError(
            "Cannot build stable checkpoint keys because the input data "
            "has no 'source_file' column."
        )

    source_values = df["source_file"].fillna("").astype(str)
    key_values = df[key_column].fillna("").astype(str)
    return list(zip(source_values, key_values))


def load_completed_checkpoint_keys(output_path, key_column):
    """
    Read an existing output file and return stable (source_file, key) pairs
    that are already complete. Output order is irrelevant.

    This deliberately does not use occurrence indices: duplicate rows are
    considered redundant, and source_file + key_column uniquely identifies
    the item we want to resume.
    """
    completed = set()

    if not output_path.exists():
        return completed

    skipped_lines = 0

    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped_lines += 1
                continue

            source_file = str(row.get("source_file", ""))
            key_val = str(row.get(key_column, ""))
            completed.add((source_file, key_val))

    if skipped_lines:
        print(
            f"  WARNING: {skipped_lines} unparsable line(s) found in "
            f"existing {output_path.name} and were ignored (likely a "
            f"truncated write from an interrupted run). The corresponding "
            f"row(s) will be re-processed."
        )

    return completed


def list_source_file_stems(df):
    """Sorted unique source_file stems, or None if there's no such column."""
    if "source_file" not in df.columns:
        return None
    return sorted(df["source_file"].astype(str).map(lambda p: Path(p).stem).unique())


def get_source_file_group(df, stem):
    """Rows of df belonging to a given source_file stem (order-preserving)."""
    stems = df["source_file"].astype(str).map(lambda p: Path(p).stem)
    return df.loc[stems == stem].copy()


# ---------------------------------------------------------------------
# Per-source-file processing
# ---------------------------------------------------------------------

def process_source_file(
    label, group_df, output_path, args, tokenizer, llm, sampling_params, key_column
):
    """
    Process one source_file's rows into its own output file, resuming
    from whatever that output file already contains.
    """
    print("\n" + "-" * 100)
    print(f"Source file: {label}  ({len(group_df):,} rows)")
    print(f"Output:      {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Treat duplicate (source_file, checkpoint_key) rows as redundant.
    # This also makes checkpointing independent of output order.
    before_dedup = len(group_df)
    checkpoint_keys = assign_checkpoint_keys(group_df, key_column)
    duplicate_mask = pd.Series(checkpoint_keys).duplicated(keep="first")
    group_df = group_df.loc[~duplicate_mask.to_numpy()].copy()
    duplicates_dropped = before_dedup - len(group_df)

    if duplicates_dropped:
        print(
            f"Dropped {duplicates_dropped:,} duplicate row(s) based on "
            f"source_file + {key_column}."
        )

    checkpoint_keys = assign_checkpoint_keys(group_df, key_column)
    completed_keys = load_completed_checkpoint_keys(output_path, key_column)

    remaining_mask = [k not in completed_keys for k in checkpoint_keys]
    remaining_df = group_df.loc[remaining_mask].copy()

    already_done = len(group_df) - len(remaining_df)
    print(f"Already checkpointed: {already_done:,}/{len(group_df):,} rows")

    if remaining_df.empty:
        print(f"Skipping '{label}': already fully processed.")
        return False

    print(f"Remaining to process: {len(remaining_df):,} rows")

    records = []
    pending = []  # 1 if this record still needs a generation, else 0
    tasks = []  # (record_index, formatted_prompt)
    deferred_too_long = 0
    deferred_record_indices = set()
    filtered_trash = 0

    # Same reasoning as checkEntailment.py: vLLM validates every prompt in a
    # generate() call up front, so one oversized prompt would crash the
    # WHOLE batch. Here it's simpler since it's one prompt per record: an
    # oversized record is just left pending=1 with no task added, so it's
    # never flushed by this run and gets picked up automatically by a later
    # run with a larger --max_model_len, via the existing checkpointing.
    #
    # --max_premise_chars is a DIFFERENT, permanent decision applied to
    # individual matched_sentence values BEFORE they're concatenated: it
    # excludes obviously corrupted data (e.g. an entire vocabulary word
    # list dumped into the field) from the premises entirely, as if that
    # candidate sentence never existed. If a record's remaining sentences
    # (after filtering) are still non-empty, it proceeds normally with just
    # the valid ones; if none remain, it falls through to the existing
    # NO_VALID_SENTENCES path below - it is NOT deferred, and will never
    # be picked up by a later run.
    for _, row in remaining_df.iterrows():
        record = row.to_dict()
        query_text = str(record.get("query_text", ""))
        matches = record.get("top_sentences", [])

        record_index = len(records)
        records.append(record)

        if not isinstance(matches, list) or not matches:
            record["entailment"] = "NO_MATCHES"
            record["nli_reasoning"] = ""
            record["nli_final_output"] = ""
            pending.append(0)
            continue

        valid_sentences = []
        for m in matches:
            if not isinstance(m, dict) or not m.get("matched_sentence"):
                continue
            sent = m["matched_sentence"].strip()
            if args.max_premise_chars is not None and len(sent) > args.max_premise_chars:
                filtered_trash += 1
                continue
            valid_sentences.append(sent)

        if args.top_k is not None:
            valid_sentences = valid_sentences[:args.top_k]

        if not valid_sentences:
            record["entailment"] = "NO_VALID_SENTENCES"
            record["nli_reasoning"] = ""
            record["nli_final_output"] = ""
            pending.append(0)
            continue

        premises_text = "\n".join(f"[{i + 1}] {sent}" for i, sent in enumerate(valid_sentences))

        prompt = PROMPT_TEMPLATE.format(premises=premises_text, hypothesis=query_text)
        messages = [
            {"role": "system", "content": (THINK_TOKEN if args.manual_think else "") + SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )

        prompt_token_count = len(tokenizer.encode(formatted_prompt))
        if prompt_token_count >= args.max_model_len:
            # Leave pending=1: this record is simply never flushed by this
            # run. Nothing is written, nothing is marked done.
            pending.append(1)
            deferred_too_long += 1
            deferred_record_indices.add(record_index)
            continue

        pending.append(1)
        tasks.append((record_index, formatted_prompt))

    if filtered_trash:
        print(
            f"  NOTE: {filtered_trash:,} candidate sentence(s) had a "
            f"matched_sentence longer than --max_premise_chars "
            f"({args.max_premise_chars}) and were permanently excluded "
            f"from concatenation - treated as corrupted data. Records "
            f"proceed with their remaining valid sentences, if any."
        )

    if deferred_too_long:
        print(
            f"  NOTE: {deferred_too_long:,} record(s) had a prompt >= "
            f"--max_model_len ({args.max_model_len}) and were deferred, "
            f"not processed. They will not appear in this run's output. "
            f"Re-run with a larger --max_model_len against the same "
            f"--output_file_path to pick them up - checkpointing will "
            f"skip everything already done and only process these."
        )

    print(
        f"Prepared {len(tasks):,} record-level prompts "
        f"out of {len(records):,} remaining records."
    )

    # Records can now be written independently of their input order.
    # This is essential for deferred oversized prompts: one deferred record
    # must not block all later records whose generation completed.
    written_record_indices = set()

    def flush_ready(fout):
        for record_index, record in enumerate(records):
            if record_index in written_record_indices:
                continue
            if pending[record_index] != 0:
                continue

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            written_record_indices.add(record_index)

        fout.flush()

    write_mode = "a" if output_path.exists() else "w"

    with output_path.open(write_mode, encoding="utf-8") as fout:
        # Records resolved without generation (NO_MATCHES / NO_VALID_SENTENCES)
        # can be written immediately.
        flush_ready(fout)

        num_batches = (len(tasks) + args.batch_size - 1) // args.batch_size if tasks else 0

        for batch_num, i in enumerate(range(0, len(tasks), args.batch_size), start=1):
            batch = tasks[i:i + args.batch_size]
            prompts_to_generate = [t[1] for t in batch]
            outputs = llm.generate(prompts_to_generate, [sampling_params] * len(batch))
            if batch_num == 1:
                print("  SAMPLE RAW OUTPUT:", repr(outputs[0].outputs[0].text[:600]), flush=True)

            batch_had_think = 0
            batch_unparsed = 0

            for (record_index, _prompt), output in zip(batch, outputs):
                generated_text = output.outputs[0].text

                if has_reasoning_block(generated_text):
                    batch_had_think += 1

                reasoning, final_output = split_reasoning_and_final(generated_text)
                decision = parse_decision(final_output)
                if not decision:
                    batch_unparsed += 1

                records[record_index]["entailment"] = decision if decision else "UNPARSED"
                records[record_index]["nli_reasoning"] = reasoning
                records[record_index]["nli_final_output"] = final_output

                pending[record_index] = 0

            flush_ready(fout)

            print(
                f"[{label}] Processed batch "
                f"{batch_num}/{num_batches} "
                f"({len(batch)} records)"
            )

            print(f"  thought blocks: {batch_had_think}/{len(batch)} | UNPARSED: {batch_unparsed}/{len(batch)}", flush=True)

            if args.enable_thinking and batch and batch_had_think == 0:
                print(
                    f"  WARNING: 0/{len(batch)} outputs in "
                    f"batch {batch_num} contained a <channel|> thought block. "
                    f"enable_thinking=True is set, so this is a strong "
                    f"signal reasoning isn't actually happening - verify "
                    f"the chat template / skip_special_tokens=False / --use_structured_output (must be OFF) "
                    f"before continuing.",
                    flush=True,
                )

        flush_ready(fout)

        unwritten_indices = [
            i for i in range(len(records))
            if i not in written_record_indices
        ]
        unwritten = len(unwritten_indices)

        # The only records allowed to remain unwritten are records deferred
        # for an oversized prompt. Because completed records are written out
        # of order, later records are no longer incorrectly counted as
        # blocked by an earlier deferred record.
        unexpected_unwritten = [
            i for i in unwritten_indices
            if i not in deferred_record_indices
        ]

        if unexpected_unwritten:
            raise RuntimeError(
                f"[{label}] {len(unexpected_unwritten):,} record(s) remained "
                f"unwritten without being marked as deferred for an oversized "
                f"prompt: {unexpected_unwritten[:10]}. This indicates a bug "
                f"in the task/record bookkeeping above, not bad model output."
            )
        elif unwritten:
            print(
                f"  {unwritten:,} record(s) intentionally left unwritten "
                f"this run due to an oversized prompt (see NOTE above)."
            )

    print(f"Done with '{label}'.")
    return True


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument(
        "--input_file_paths", nargs="+", required=True,
        help=(
            "One or more JSONL input files (Wiki-subset schema: 'top_matches' "
            "with 'sentence' entries; the whole-corpus schema is also accepted). "
            "All files are read and combined into a single DataFrame before "
            "processing, then renamed to the whole-corpus schema "
            "('top_sentences' / 'matched_sentence'). The 'source_file' field "
            "in each row keeps the datasets separate for checkpointing and "
            "output."
        ),
    )
    parser.add_argument("--output_file_path", required=True)
    parser.add_argument(
        "--top_k", type=int, default=None,
        help="Limit concatenated matches to the top-k matches. Default: use all valid matches.",
    )
    parser.add_argument("--test_set", default=None,
        help=(
            "Process only rows belonging to this source-file set. "
            "The value is matched against the stem of the 'source_file' "
            "column. The same name is appended to the output filename "
            "as '_<test_set>'."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=2048, help=(
            "Number of individual records submitted per llm.generate() "
            "call. IMPORTANT: llm.generate() is synchronous - it blocks "
            "until every prompt in the call finishes, so this does NOT "
            "control GPU concurrency (max_num_seqs does). Its only job "
            "here is to bound how many requests are queued between "
            "incremental disk flushes / progress log lines. Keep it "
            ">> max_num_seqs so the scheduler always has plenty "
            "in-flight and chunk boundaries never cause idle GPU time."
        ),
    )
    parser.add_argument(
        "--max_num_seqs", type=int, default=64,
        help=(
            "Max number of sequences vLLM will run concurrently - a "
            "ceiling, not necessarily the binding constraint. vLLM can "
            "never run more concurrent sequences than its KV cache can "
            "physically hold for the given --max_model_len, regardless "
            "of this value - check the "
            "'Maximum concurrency for N tokens per request: Yx' line "
            "vLLM prints at startup to see the real ceiling before "
            "raising this further. Safe to set generously high; excess "
            "headroom here is not wasted, just unused."
        ),
    )
    parser.add_argument(
        "--quantization", default=None,
        help=(
            "e.g. 'fp8' on H100. Roughly halves weight memory for "
            "Gemma 4 31B, freeing room for a larger KV cache / more "
            "concurrent sequences."
        ),
    )
    parser.add_argument(
        "--kv_cache_dtype", default="auto",
        help=(
            "e.g. 'fp8' on H100. Halves per-token KV cache memory, "
            "roughly doubling max concurrency for a fixed "
            "--max_model_len. This is usually a bigger lever than "
            "--max_num_seqs."
        ),
    )
    parser.add_argument(
        "--use_structured_output", action="store_true", default=False,
        help=(
            "Constrain generation with the 'Final Answer:' regex via vLLM structured "
            "outputs. DO NOT USE with Gemma 4 thinking on vLLM 0.29.0: the Gemma4 "
            "reasoning parser decides 'is thinking enabled?' from chat_template_kwargs, "
            "which offline LLM.generate() never supplies, so the regex is enforced from "
            "token 0 and the model is blocked from emitting <|channel> (no reasoning). "
            "Default (off): free generation, answer parsed from the text afterwards."
        ),
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Gemma 4 model card recommends temperature=1.0, top_p=0.95, top_k=64 for all use cases.",
    )
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--sampling_top_k", type=int, default=64,
        help="Sampling top-k (Gemma 4 card: 64). NOT the same as --top_k, which limits premises.")
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument(
        "--max_new_tokens", type=int, default=8192,
        help=(
            "NOTE: this script concatenates up to --top_k premises into "
            "one prompt and asks for ONE reasoning trace covering all of "
            "them, unlike checkEntailment.py's one-trace-per-match "
            "design - token-length behavior measured for that script "
            "does NOT directly transfer here. Measure this script's own "
            "output (see analyzeNliLengthsConcatenated.py) before "
            "lowering this default."
        ),
    )
    parser.add_argument(
        "--enable_thinking", action="store_true", default=True,
        help="Enable Gemma 4 thinking mode (default). Use --no_thinking to disable.",
    )
    parser.add_argument(
        "--no_thinking", dest="enable_thinking", action="store_false",
        help="Disable thinking mode: skips the reasoning trace and goes straight to 'Final Answer:'.",
    )
    parser.add_argument(
        "--checkpoint_key", default="query_text",
        help=(
            "Column used to identify a row for resume/checkpointing "
            "purposes. Duplicate (source_file, key) rows are treated as "
            "the same item and dropped, independent of row order."
        ),
    )
    parser.add_argument(
        "--max_premise_chars", type=int, default=None,
        help=(
            "Permanently exclude (never generate on, never picked up by "
            "any later run) any individual candidate sentence whose "
            "matched_sentence exceeds this many characters, before it's "
            "concatenated into the premises. For obviously corrupted data "
            "(e.g. a vocabulary word list dumped into the field), not for "
            "genuinely long sentences - those should rely on a larger "
            "--max_model_len instead, since an oversized whole PROMPT "
            "gets deferred and picked up by a later run automatically. "
            "A record proceeds with whatever valid sentences remain after "
            "filtering; if none remain, it resolves as NO_VALID_SENTENCES. "
            "Default: disabled."
        ),
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument(
        "--max_model_len", type=int, default=32768,
        help=(
            "Concatenating premises makes prompts longer than "
            "checkEntailment.py's single-pair prompts, so this defaults "
            "higher (32768 vs 16384/lower there). Measure this script's "
            "own output before lowering it - see "
            "analyzeNliLengthsConcatenated.py."
        ),
    )

    args = parser.parse_args()

    input_paths = [Path(p) for p in args.input_file_paths]

    print("=" * 100)
    print("Gemma 4 Concatenated NLI (Wiki subset)")
    print("=" * 100)
    print(f"Model:                  {args.model}")
    print("Input files:")
    for path in input_paths:
        print(f"  {path}")
    print(f"Output base path:       {args.output_file_path}")
    print(f"Test set:               {get_test_set_name(args.test_set) or 'ALL source files'}")
    print(f"Top-K Limit:            {args.top_k if args.top_k else 'All available matches'}")
    print(f"Checkpoint key column:  {args.checkpoint_key}")
    print(f"Max premise chars:      {args.max_premise_chars or 'disabled (no filtering)'}")
    print(f"Batch size (records):   {args.batch_size}")
    print(f"Max concurrent seqs:    {args.max_num_seqs}")
    print(f"Quantization:           {args.quantization or 'none (bf16)'}")
    print(f"KV cache dtype:         {args.kv_cache_dtype}")
    print(f"Tensor parallel size:   {args.tensor_parallel_size}")
    print(f"Max new tokens:         {args.max_new_tokens}")
    print(f"Structured output regex: {args.use_structured_output}")
    print(f"Sampling:               T={args.temperature} top_p={args.top_p} top_k={args.sampling_top_k}")
    print(f"Thinking mode:          {args.enable_thinking}")
    print(f"Max model length:       {args.max_model_len}")
    print("=" * 100)

    print("\nLoading input files...")

    input_dfs = []
    for input_path in input_paths:
        print(f"  Reading: {input_path}")
        input_df = pd.read_json(input_path, lines=True)
        print(f"    {len(input_df):,} rows")
        input_dfs.append(input_df)

    if not input_dfs:
        raise ValueError("No input files were supplied.")

    df = pd.concat(input_dfs, ignore_index=True)
    print(f"Combined input: {len(df):,} rows.")

    df = normalize_to_whole_corpus_schema(df)
    print("Schema normalized: 'top_matches'/'sentence' -> 'top_sentences'/'matched_sentence'.")

    # -----------------------------------------------------------------
    # Work plan: one entry per source_file, in its own output file.
    # -----------------------------------------------------------------

    all_stems = list_source_file_stems(df)

    if args.test_set:
        plan = [(get_test_set_name(args.test_set), filter_test_set(df, args.test_set))]
    elif all_stems is not None:
        plan = [(stem, get_source_file_group(df, stem)) for stem in all_stems]
    else:
        plan = [(None, df)]

    print(f"\n{len(plan)} source file(s) in the work plan.")

    # -----------------------------------------------------------------
    # Pre-scan checkpoints without loading the model.
    # -----------------------------------------------------------------

    resolved_plan = []
    for stem, group_df in plan:
        output_path = (
            Path(args.output_file_path) if stem is None
            else add_test_set_suffix(args.output_file_path, stem)
        )
        checkpoint_keys = assign_checkpoint_keys(group_df, args.checkpoint_key)
        completed_keys = load_completed_checkpoint_keys(output_path, args.checkpoint_key)
        remaining = sum(1 for k in checkpoint_keys if k not in completed_keys)
        resolved_plan.append((stem or "ALL", group_df, output_path, remaining))

    print("\nCheckpoint pre-scan:")
    for label, group_df, output_path, remaining in resolved_plan:
        status = "up to date, will skip" if remaining == 0 else f"{remaining:,} row(s) to do"
        print(f"  {label:<40} {len(group_df):>7,} rows -> {status}")

    todo = [entry for entry in resolved_plan if entry[3] > 0]

    if not todo:
        print("\nAll source files already fully processed. Nothing to do.")
        print("=" * 100)
        return

    print(
        f"\n{len(todo)}/{len(resolved_plan)} source file(s) need work - "
        f"loading tokenizer and model."
    )

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    _probe = tokenizer.apply_chat_template(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}],
        tokenize=False, add_generation_prompt=True,
        enable_thinking=args.enable_thinking,
    )
    print(f"\nChat-template probe (enable_thinking={args.enable_thinking}):\n{_probe!r}\n", flush=True)
    args.manual_think = False
    if args.enable_thinking and THINK_TOKEN not in _probe:
        # Chat template did not insert <|think|> itself -> prepend it manually
        # to the system prompt, exactly as the Gemma 4 model card describes.
        args.manual_think = True
        print("  NOTE: chat template did not add <|think|>; prepending it to the system prompt manually.", flush=True)

    print("\nLoading vLLM model...")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        # The reasoning parser must be attached to the STRUCTURED-OUTPUTS config:
        # it tells vLLM to leave the model unconstrained while it is thinking
        # and apply the "Final Answer:" regex only after <channel|>. If it is
        # missing, the regex is enforced from token 0 and thinking is skipped.
        **({"structured_outputs_config": {"reasoning_parser": "gemma4"}} if args.use_structured_output else {}),
        # Text-only workload: skip vision/audio encoder profiling & memory.
        limit_mm_per_prompt={"image": 0, "audio": 0},
        max_num_seqs=args.max_num_seqs,
        # All prompts share the identical SYSTEM_PROMPT, so caching that
        # shared prefix's KV cache avoids recomputing it on every request.
        enable_prefix_caching=True,
        quantization=args.quantization,
        kv_cache_dtype=args.kv_cache_dtype,
    )

    regex = create_regex()
    structured_outputs_params = StructuredOutputsParams(regex=regex)

    # Gemma 4 model card: temperature=1.0, top_p=0.95, top_k=64.
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        structured_outputs=structured_outputs_params if args.use_structured_output else None,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.sampling_top_k,
        # Required: keeps <|channel>/<channel|> in the text so
        # split_reasoning_and_final() can find the reasoning/answer boundary.
        skip_special_tokens=False,
    )

    print("\nStarting NLI batch inference...")

    processed_count = 0

    for label, group_df, output_path, remaining in todo:
        process_source_file(
            label, group_df, output_path, args, tokenizer, llm,
            sampling_params, args.checkpoint_key,
        )
        processed_count += 1

    skipped_count = len(resolved_plan) - len(todo)

    print("\n" + "=" * 100)
    print("DONE")
    print(f"Source files processed this run: {processed_count}")
    print(f"Source files skipped (already complete): {skipped_count}")
    print("=" * 100)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # See checkEntailment.py for why this is needed: an uncaught
        # exception can leave vLLM's worker subprocesses hung mid-batch,
        # keeping the SLURM job "RUNNING" at 0% GPU usage instead of
        # failing fast. Force-kill the whole process group immediately.
        import os
        import signal
        import sys
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os.killpg(os.getpgid(0), signal.SIGKILL)
        except Exception:
            pass
        os._exit(1)