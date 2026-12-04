#!/usr/bin/env bash
# Scan every olmo2ir-sem-index-stageA-recovery-embed-*.out/.err pair in a
# log directory and report which source partitions hit a corruption error
# (bad JSON manifest / bad npz "magic number"), across every version of
# 04aa_embed_rest.py that has run so far.
#
# Handles two logging styles that have existed in this pipeline:
#   - "caught" style: the read failure was caught and logged as a clean
#     one-liner in .out, job kept going. Exact - no guessing involved.
#   - "uncaught" style (older script versions): the exception killed the
#     whole array task via an uncaught traceback in .err. The traceback
#     itself never names the file, so this reports the LAST partition
#     logged as "embedding ..." in the paired .out before the crash -
#     that is the partition whose read/embed was in flight when things
#     died, but with multiple reads in flight at once (max_inflight),
#     it is a best guess, not a certainty. Marked as such below.
#
# Usage:
#   ./find_broken_partitions.sh [log_dir] [tokenized_dir]
#
#   log_dir        default: ./logs
#   tokenized_dir  optional. If given (04aa_tokenize_rest.py's
#                  --output-dir), the "caught" style's raw chunks.npz path
#                  is also translated into the relative-parquet-path form
#                  that 04aa_repair_broken_partitions.py's --only expects.
#
# IMPORTANT CAVEAT: this can only report partitions that were actually
# attempted (and crashed) in some run captured under log_dir. A partition
# that a run never got to at all (e.g. reassigned away before the
# assign_partitions stability fix, or simply not yet reached) produces no
# log evidence either way and will NOT show up here even if it is broken.
# For a guaranteed-complete answer, run 04aa_repair_tokenized.py --dry-run
# --deep against the actual output tree instead of scanning logs.

set -euo pipefail

LOG_DIR="${1:-logs}"
TOKENS_DIR="${2:-}"

shopt -s nullglob
out_files=("$LOG_DIR"/olmo2ir-sem-index-stageA-recovery-embed-*.out)
err_files=("$LOG_DIR"/olmo2ir-sem-index-stageA-recovery-embed-*.err)

if [ ${#out_files[@]} -eq 0 ] && [ ${#err_files[@]} -eq 0 ]; then
    echo "No matching logs found under: $LOG_DIR" >&2
    exit 1
fi

echo "# --- Exact hits: caught + logged read failures (from .out) ---"
exact_paths=$(grep -h -oP '(?<=skipping unreadable partition: ).*?(?=\s\()' "${out_files[@]}" 2>/dev/null | sort -u || true)

if [ -z "$exact_paths" ]; then
    echo "(none found)"
else
    echo "$exact_paths"
fi

echo
echo "# --- Best-guess hits: uncaught traceback crash (from .err) ---"
echo "#     (last '[embed] embedding ...' line logged in the paired .out"
echo "#      before the crash - the in-flight partition most likely to be"
echo "#      the one that failed, not a certainty; see caveat above)"

guess_keys=""
for errfile in "${err_files[@]}"; do
    if grep -qE 'JSONDecodeError|BadZipFile|Bad magic number' "$errfile"; then
        outfile="${errfile%.err}.out"
        candidate=$(grep -oP '(?<=\[embed\] embedding )\S+(?=: chunks=)' "$outfile" 2>/dev/null | tail -1 || true)
        errsig=$(grep -oE 'JSONDecodeError|BadZipFile|Bad magic number' "$errfile" | tail -1)
        echo "$(basename "$errfile"): candidate=${candidate:-<none found>} (error: $errsig)"
        [ -n "$candidate" ] && guess_keys="$guess_keys $candidate"
    fi
done
[ -z "$guess_keys" ] && echo "(none found)"

# Build a single de-duplicated, --only-ready comma-separated list.
echo
echo "# --- Combined, --only-ready list (relative parquet paths) ---"

all_keys=()
for k in $guess_keys; do
    all_keys+=("$k")
done

if [ -n "$exact_paths" ] && [ -n "$TOKENS_DIR" ]; then
    while IFS= read -r p; do
        rel="${p#"$TOKENS_DIR"/}"
        part_stem="${rel%/chunks.npz}"
        part_key="${part_stem//__//}.parquet"
        all_keys+=("$part_key")
    done <<< "$exact_paths"
elif [ -n "$exact_paths" ]; then
    echo "# (pass tokenized_dir as arg 2 to also convert the exact-hit paths above" >&2
    echo "#  into --only-ready relative parquet paths; showing best-guess-derived only)" >&2
fi

if [ ${#all_keys[@]} -gt 0 ]; then
    printf '%s\n' "${all_keys[@]}" | sort -u | paste -sd, -
else
    echo "(nothing to combine)"
fi