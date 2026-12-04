import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoConfig

MODEL_NAME = "BabyLM-community/babylm-baseline-100m-gpt-bert-mixed"

config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
print(config.hidden_size, config.vocab_size)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
model.eval()

print(type(model))
print([name for name, _ in model.named_children()])

# --- run one forward pass and inspect what comes back -----------------
mask = tokenizer.mask_token or "[MASK]"
text = f"The capital of France is {mask}."
print(f"\nInput: {text!r}")

encoded = tokenizer(text, return_tensors="pt")

with torch.inference_mode():
    outputs = model(**encoded)

print("\n=== Raw output structure ===")
print("type(outputs):", type(outputs))

if isinstance(outputs, (tuple, list)):
    print(f"len(outputs): {len(outputs)}")
    for i, item in enumerate(outputs):
        if torch.is_tensor(item):
            print(f"  outputs[{i}]: Tensor, shape={tuple(item.shape)}, dtype={item.dtype}")
        else:
            print(f"  outputs[{i}]: {type(item)} -> {repr(item)[:200]}")
else:
    print("Attributes:", [a for a in dir(outputs) if not a.startswith("_")])
    if hasattr(outputs, "logits"):
        print("outputs.logits.shape:", tuple(outputs.logits.shape))
    if hasattr(outputs, "keys"):
        print("dict-like keys:", list(outputs.keys()))

# whichever tensor above looks like (batch, seq_len, vocab_size) is `logits`
seq_len = encoded["input_ids"].shape[1]
print(f"\nExpect logits shape ~ (1, {seq_len}, {config.vocab_size}) -- match against tensor(s) above.")