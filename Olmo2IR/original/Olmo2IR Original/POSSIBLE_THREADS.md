# Possible Threads

This file records plausible debugging leads for odd failures that are not fully
root-caused yet, but are concrete enough to save future investigation time.

## spaCy transformer multiprocessing can hang on HPC

Observed on Romeo during `slurm/02_vocabulary.sh` with `en_core_web_trf` and
multiple spaCy workers.

Symptoms:

- Slurm job ran until the 4 hour walltime limit.
- CPU utilization graphs were essentially at 0.
- Memory was not obviously exhausted.
- Logs showed normal module loading, but no Python progress output before the
  job was killed.
- Re-running the same vocabulary job with one worker completed successfully in
  about 14 minutes.

Likely cause:

- `en_core_web_trf` uses transformer/tokenizer/PyTorch internals.
- spaCy multiprocessing via `nlp.pipe(..., n_process=N)` can interact badly with
  transformer pipelines in forked or worker-style environments.
- This may lead to a blocked parent/worker state rather than ordinary slow CPU
  computation.

Related external lead:

- https://github.com/explosion/spaCy/discussions/9028

Preferred mitigation:

- Use the `spawn` multiprocessing start method before loading spaCy or torch.
- Limit torch and native math-library thread pools before loading transformer
  models, e.g. `torch.set_num_threads(1)` and `OMP_NUM_THREADS=1`.
- Set `TOKENIZERS_PARALLELISM=false` before transformer tokenizers initialize.
- The Slurm vocabulary script configures these defaults explicitly and can still
  run several workers with `OLMO2IR_VOCAB_WORKERS`.
- If this stage needs to be faster, prefer testing a lighter POS-capable model
  such as `en_core_web_sm` or `en_core_web_lg`, because this stage only needs
  POS tags such as `ADP`, `AUX`, and `VERB`.
- If multi-worker transformer spaCy still hangs, fall back to
  `OLMO2IR_VOCAB_WORKERS=1`.

Useful diagnostics if it happens again:

- Check the timestamped progress lines in `logs/olmo2ir-vocab-<jobid>.err`.
- If the last line is a spaCy pass start message, suspect transformer
  multiprocessing before looking for corpus or vocabulary logic bugs.
- Confirm the log says `Multiprocessing start method: spawn` before spaCy model
  loading.
- Confirm the log says `Torch threads set to 1`.
