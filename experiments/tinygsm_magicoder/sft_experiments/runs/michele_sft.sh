#!/bin/bash
# =============================================================================
# Michele's post-training study: does more code-style SFT data improve the code family
# (python_math, mbpp_easy), and what does it cost on math?
#
# No pretraining here: every run fine-tunes the SAME pretrained base checkpoint ($BASE_TAG)
# and is then evaluated on the full validation suite.
#
#   M0  control               baseline SFT mixture (gsm8k x4, mbpp x8, 21K TinyGSM, 46K SmolTalk)
#   M2  TinyGSM x10           210K TinyGSM problems instead of 21K
#   M3  + Magicoder           control + Magicoder OSS-Instruct (~38K Python problems)
#   M4  TinyGSM x10 + Magic.  both changes together (do they add up?)
#   M1  TinyGSM x2.5          52.5K TinyGSM problems (middle point of the TinyGSM curve)
# Runs are ordered by importance: if time runs out, M1 is the one to drop.
#
# Usage, from the repository root, on the machine and environment used for the pretraining:
#   BASE_TAG=<your base model tag> bash runs/michele_sft.sh
# Options (environment variables):
#   BASE_TAG   tag of the pretrained checkpoint, a folder in $NANOCHAT_BASE_DIR/base_checkpoints/ (default d12_baseline)
#   NPROC      number of GPUs (default 1). With LOAD_OPT=1 it must equal the GPUs used for pretraining.
#   DBS        --device-batch-size (default 32); use 16 or 8 if you run out of GPU memory (same results)
#   LOAD_OPT   1 = warm-start the optimizer from the pretraining checkpoint, as the baseline does (default 1);
#              set 0 if the optimizer state is missing or NPROC differs from pretraining
#   RUNS       which runs to do (default "M0 M2 M3 M4 M1")
# Outputs: results/msft_<run>.json (scores + budget), results/msft_<run>_outputs.jsonl (every answer),
#          logs/msft_<run>.log (full training and evaluation log). Please send back results/ and logs/.
# =============================================================================
set -e -o pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
BASE_TAG="${BASE_TAG:-d12_baseline}"
NPROC="${NPROC:-1}"
DBS="${DBS:-32}"
LOAD_OPT="${LOAD_OPT:-1}"
RUNS="${RUNS:-M0 M2 M3 M4 M1}"
SFT_EXTRA="${SFT_EXTRA:-}"     # extra chat_sft flags (only for quick tests)
EVAL_EXTRA="${EVAL_EXTRA:-}"   # extra evaluate flags (only for quick tests)

[ -d ".venv" ] && source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ ! -d "$NANOCHAT_BASE_DIR/base_checkpoints/$BASE_TAG" ]; then
    echo "Base checkpoint '$BASE_TAG' not found in $NANOCHAT_BASE_DIR/base_checkpoints/. Available tags:"
    ls "$NANOCHAT_BASE_DIR/base_checkpoints/" 2>/dev/null || echo "  (none: check NANOCHAT_BASE_DIR)"
    exit 1
fi
mkdir -p results logs

# -----------------------------------------------------------------------------
# Data (CPU only, no budget). The baseline SFT sources are skipped if already built unchanged.
python -m scripts.prepare_data --config configs/data/baseline.json --only gsm8k,mbpp,tinygsm,smoltalk
python -m scripts.prepare_data --config configs/data/michele_sft.json

# -----------------------------------------------------------------------------
mixture_of() {
    case "$1" in
        M0) echo "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" ;;
        M1) echo "gsm8k:4,mbpp:8,tinygsm_big:0.25,smoltalk:1" ;;
        M2) echo "gsm8k:4,mbpp:8,tinygsm_big:1,smoltalk:1" ;;
        M3) echo "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder:1" ;;
        M4) echo "gsm8k:4,mbpp:8,tinygsm_big:1,smoltalk:1,magicoder:1" ;;
        *) echo "unknown run $1" >&2; exit 1 ;;
    esac
}

for run in $RUNS; do
    tag="msft_$(echo "$run" | tr 'A-Z' 'a-z')"
    mix="$(mixture_of "$run")"
    echo "=== $run ($tag): SFT mixture $mix, from base:$BASE_TAG"
    {
        $LAUNCH scripts.chat_sft $SEP \
            --model-tag="$BASE_TAG" --output-tag="$tag" \
            --mixture="$mix" \
            --device-batch-size="$DBS" --load-optimizer="$LOAD_OPT" \
            --val-every=-1 $SFT_EXTRA
        $LAUNCH scripts.evaluate $SEP --model "sft:$tag" \
            --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl" $EVAL_EXTRA
    } 2>&1 | tee "logs/$tag.log"
done

echo "Done. Please send back the folders results/ and logs/ (only the msft_* files)."
