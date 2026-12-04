"""
Evaluate cloze probes using Pseudo-Log-Likelihood (PLL) scoring
(Salazar et al., 2020, https://aclanthology.org/2020.acl-main.240.pdf).

Each candidate entity span (which may be one or several sub-word tokens)
is expanded into one "mask instance" per token: that single position is
masked (--mask-mode single, default) while sibling target tokens stay
visible -- the original PLL recipe from Salazar et al., 2020 -- or every
target token is masked together on each pass (--mask-mode span), which
trades a more realistic context for avoiding sub-word leakage between a
target's own tokens (see Kauf & Ivanova, 2023). We then read off the
model's predictive distribution at the masked position.

From those per-token distributions we compute:
  - PLL score per entity span   = sum of log P(true_token | context) over its tokens
  - avg log-prob per token      = PLL score / num_target_tokens
  - Per-entity (macro) top-k recall/precision, for entities with >1 token
"""

import os
import argparse
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate cloze probes with PLL-style per-token masking.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--probes-parquet", type=str,
                         default="./entity_extraction_output/cloze_probes.parquet",
                         help="Input parquet of cloze probes.")
    parser.add_argument("--output-token-parquet", type=str,
                         default="./entity_extraction_output/cloze_evaluation_pll_tokens.parquet",
                         help="Where to write per-token (sub-word) results.")
    parser.add_argument("--output-entity-parquet", type=str,
                         default="./entity_extraction_output/cloze_evaluation_pll_entities.parquet",
                         help="Where to write per-entity (aggregated) results.")
    parser.add_argument("--model-name", type=str,
                         default="BabyLM-community/babylm-baseline-100m-gpt-bert-mixed",
                         help="HF model id or local path (AutoModelForMaskedLM).")
    parser.add_argument("--batch-size", type=int, default=1024,
                         help="Mask instances per forward pass. 120M-param model on an "
                              "H100 comfortably supports large batches; lower this if you "
                              "see CUDA OOM (e.g. with a much longer max sequence length).")
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 5, 10],
                         help="Top-k cutoffs to report recall/precision for, e.g. --top-k 1 5 10")
    parser.add_argument("--mask-mode", type=str, choices=["single", "span"], default="single",
                         help="How to mask a multi-token target when scoring one of its "
                              "tokens. 'single' (default, original PLL recipe from Salazar "
                              "et al.): mask only the token being scored, e.g. for a 3-token "
                              "target -> [M1 Target Target] / [Target M2 Target] / "
                              "[Target Target M3]. 'span': mask every target token together "
                              "on every pass -> [M1 M1 M1] / [M2 M2 M2] / [M3 M3 M3]; avoids "
                              "the model inferring one target token from an unmasked sibling, "
                              "at the cost of a harder, less realistic context.")
    parser.add_argument("--store-top-k", action="store_true", default=False,
                         help="Store the actual top-k predicted token IDs + log-probs per "
                              "instance (list<int32>/list<float32> columns). IDs only, by "
                              "design -- decode with tokenizer.convert_ids_to_tokens(...) on "
                              "demand rather than storing strings, which compress far worse.")
    parser.add_argument("--top-k-to-store", type=int, default=None,
                         help="How many top predictions to store per instance when "
                              "--store-top-k is set. Defaults to max(--top-k).")
    parser.add_argument("--max-seq-length", type=int, default=512,
                         help="Hard cap on tokenized sequence length. Required because this "
                              "model's tokenizer has no model_max_length set, so plain "
                              "truncation=True is a silent no-op -- an unusually long input "
                              "sentence sails through untruncated and can OOM the GPU on its "
                              "own, independent of --batch-size, because this model's relative "
                              "position attention allocates a (seq_len, seq_len, heads, "
                              "head_dim) tensor with no batch dimension.")
    parser.add_argument("--device", type=str, default=None,
                         help="Force a device (e.g. 'cuda', 'cpu'). Defaults to cuda if available.")
    parser.add_argument(
        "--output-embeddings",
        type=str,
        default="./entity_extraction_output/cloze_masked_embeddings.npy",
        help="Where to save the masked-position hidden-state embeddings."
    )
    args = parser.parse_args()
    if args.top_k_to_store is None:
        args.top_k_to_store = max(args.top_k)
    return args


def build_mask_instances(df_probes, tokenizer, mask_mode, max_seq_length):
    """Expand each probe into one mask instance per target sub-token."""
    instances = []
    skipped = 0
    truncated_targets = 0

    for row in df_probes.itertuples(index=False):
        sentence = row.prefix_text + row.target_text + row.suffix_text
        start_char = len(row.prefix_text)
        end_char = start_char + len(row.target_text)

        enc = tokenizer(sentence, return_offsets_mapping=True, truncation=True,
                         max_length=max_seq_length)
        offsets = enc["offset_mapping"]
        input_ids = enc["input_ids"]

        # sub-word tokens that overlap the target span (offset (0,0) = special token)
        target_positions = [
            i for i, (s, e) in enumerate(offsets)
            if e > start_char and s < end_char and not (s == 0 and e == 0)
        ]
        if not target_positions:
            # either offsets didn't align, or truncation cut the target span away entirely
            skipped += 1
            if len(input_ids) >= max_seq_length:
                truncated_targets += 1
            continue

        for pos in target_positions:
            true_id = input_ids[pos]
            masked_ids = list(input_ids)
            if mask_mode == "span":
                for p in target_positions:
                    masked_ids[p] = tokenizer.mask_token_id
            else:  # "single": only this position is masked, siblings stay visible
                masked_ids[pos] = tokenizer.mask_token_id

            instances.append({
                "probe_id": row.probe_id,
                "doc_id": row.doc_id,
                "sent_id": row.sent_id,
                "category": row.category,
                "data_source": row.data_source,
                "target_text": row.target_text,
                "target_label": row.target_label,
                "num_target_tokens": len(target_positions),
                "position": pos,
                "true_token_id": true_id,
                "input_ids": masked_ids,
            })

    if skipped:
        print(f"[!] Skipped {skipped} probes whose target span didn't align to any token "
              f"({truncated_targets} of those hit the {max_seq_length}-token truncation limit).")
    return instances


def collate(batch, tokenizer):
    max_len = max(len(x["input_ids"]) for x in batch)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, inst in enumerate(batch):
        L = len(inst["input_ids"])
        input_ids[i, :L] = torch.tensor(inst["input_ids"])
        attention_mask[i, :L] = 1
    return input_ids, attention_mask


@torch.inference_mode()
def evaluate_cloze_probes(args):
    top_k_vals = sorted(args.top_k)

    df_probes = pd.read_parquet(args.probes_parquet)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[+] Loading Model & Tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(args.model_name, trust_remote_code=True).to(device)
    model.eval()

    print("[+] Expanding probes into per-token PLL mask instances...")
    instances = build_mask_instances(df_probes, tokenizer, args.mask_mode, args.max_seq_length)
    print(f"[✓] {len(df_probes):,} probes -> {len(instances):,} mask instances "
          f"(mask_mode={args.mask_mode}, batch_size={args.batch_size})")

    token_records = []

    os.makedirs(os.path.dirname(args.output_embeddings) or ".", exist_ok=True)

    embeddings = np.memmap(
        args.output_embeddings,
        dtype=np.float16,
        mode="w+",
        shape=(len(instances), model.config.hidden_size),
    )

    for i in tqdm(range(0, len(instances), args.batch_size), desc="[+] Scoring (PLL)"):
        batch = instances[i:i + args.batch_size]
        input_ids, attention_mask = collate(batch, tokenizer)
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

        with torch.amp.autocast(device.type):
        # Backbone: contextual hidden states
            backbone_outputs = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            last_hidden_state = backbone_outputs.last_hidden_state

            # MLM head: vocabulary logits
            logits = model.lm_head(last_hidden_state)

        batch_embeddings = last_hidden_state[
            torch.arange(len(batch), device=device),
            torch.tensor([inst["position"] for inst in batch], device=device),
        ]

        embeddings[i:i + len(batch)] = (batch_embeddings.float().cpu().numpy().astype(np.float16))

        if i % (args.batch_size * 100) == 0:
            embeddings.flush()

        for b_idx, inst in enumerate(batch):
            pos = inst["position"]
            true_id = inst["true_token_id"]
            token_logits = logits[b_idx, pos].float()

            log_probs = torch.log_softmax(token_logits, dim=-1)
            true_logprob = log_probs[true_id].item()

            # Rank calculation (1-based index)
            true_logit = token_logits[true_id]
            rank = (token_logits > true_logit).sum().item() + 1

            # Compute top-k hits dynamically from rank
            hits = {f"top_{k}": int(rank <= k) for k in top_k_vals}

            rec = {
                "probe_id": inst["probe_id"],
                "doc_id": inst["doc_id"],
                "sent_id": inst["sent_id"],
                "category": inst["category"],
                "data_source": inst["data_source"],
                "target_text": inst["target_text"],
                "target_label": inst["target_label"],
                "num_target_tokens": inst["num_target_tokens"],
                "true_logprob": true_logprob,
                "true_token_rank": rank,
                "reciprocal_rank": 1.0 / rank,
            }
            rec.update(hits)

            if args.store_top_k:
                top_k_indices = torch.topk(token_logits, k=max(top_k_vals)).indices.cpu().numpy()
                stored_idx = top_k_indices[:args.top_k_to_store]
                rec["top_k_token_ids"] = stored_idx.astype("int32").tolist()
                rec["top_k_log_probs"] = log_probs[stored_idx].cpu().numpy().astype("float32").tolist()

            token_records.append(rec)
    embeddings.flush()
    del embeddings

    df_tokens = pd.DataFrame(token_records)

    # Groupby aggregations including MRR and Mean Rank
    agg = {
        "true_logprob": ["sum", "count"],
        "true_token_rank": ["mean", "median"],
        "reciprocal_rank": "mean",
    }
    agg.update({f"top_{k}": "sum" for k in top_k_vals})

    df_entities = df_tokens.groupby(
        ["probe_id", "doc_id", "sent_id", "target_text", "target_label",
         "category", "data_source", "num_target_tokens"],
        as_index=False,
    ).agg(agg)

    df_entities.columns = [
        "_".join(c).strip("_") if isinstance(c, tuple) else c for c in df_entities.columns
    ]
    df_entities = df_entities.rename(columns={
        "true_logprob_sum": "pll_score",
        "true_logprob_count": "n_tokens_scored",
        "reciprocal_rank_mean": "mrr",
        "true_token_rank_mean": "mean_rank",
        "true_token_rank_median": "median_rank",
    })
    df_entities["avg_logprob_per_token"] = df_entities["pll_score"] / df_entities["n_tokens_scored"]

    print(f"\n[+] Mean PLL per entity span: {df_entities['pll_score'].mean():.3f}")
    print(f"[+] Mean log-prob per token:   {df_entities['avg_logprob_per_token'].mean():.3f}")

    os.makedirs(os.path.dirname(args.output_token_parquet) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_entity_parquet) or ".", exist_ok=True)
    df_tokens.to_parquet(args.output_token_parquet, index=False)
    df_entities.to_parquet(args.output_entity_parquet, index=False)
    print(f"\n[✓] Saved token-level results to {args.output_token_parquet}")
    print(f"[✓] Saved entity-level results to {args.output_entity_parquet}")


if __name__ == "__main__":
    evaluate_cloze_probes(parse_args())