#!/bin/bash
#SBATCH --job-name=modicf-allrecipes-repro
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --array=0-9

# M0 = original MoDiCF (multiply in training, constant gamma at inference), one run per
# seed on the SAME per-seed pretrained completer as the M2 runs -> paired by seed.
# Default flags (debias_mode=multiply, irs_avail=none) reproduce the main-branch flow.
# Resubmitting resumes each seed from its own checkpoint dir.

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs
GAMMA="${1:-20}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
LOG="logs/repro-allrecipes-g${GAMMA}-seed${SEED}-${SLURM_JOB_ID}.out"
exec > "$LOG" 2>&1
module purge 2>/dev/null || true
source ~/.bashrc
conda activate thesis

echo "Job $SLURM_JOB_ID on $(hostname); M0 gamma=$GAMMA; seed=$SEED; started $(date)"
nvidia-smi || true

PRETRAIN="./checkpoint/allrecipes/pretrain-seed${SEED}"
RUN_DIR="./checkpoint/allrecipes/reproduce-g${GAMMA}-seed${SEED}"

if [ -f "${PRETRAIN}/last_model.pth" ]; then
    echo "=== Stage 1 skipped: reusing $PRETRAIN"
else
    echo "=== Stage 1: pretraining completer"
    python main_pretrain.py \
        --dataset allrecipes --seed ${SEED} || exit 1

    SAVE_PATH=$(grep -m1 'Save path: ' "$LOG" | sed 's/.*Save path: //')
    if [ -n "$SAVE_PATH" ] && [ -d "$SAVE_PATH" ]; then
        ln -sfn "$(basename "$SAVE_PATH")" "$PRETRAIN"
        echo "Pretrained completer available at: $PRETRAIN -> $SAVE_PATH"
    else
        echo "ERROR: could not resolve save path from stage 1" >&2
        exit 1
    fi
fi

if [ ! -f "${PRETRAIN}/last_model.pth" ]; then
    echo "ERROR: ${PRETRAIN}/last_model.pth still missing after stage 1" >&2
    exit 1
fi

mkdir -p "$RUN_DIR"
cp -n "${PRETRAIN}/last_model.pth" "${RUN_DIR}/"

echo "=== Stage 2: joint MoDiCF training (M0)"
python main.py \
    --alpha_1 0.6 --delta 0.4 --eta 0.3 --gnn_embed_size 128 --H 8 --lambda_1 0.15 \
    --dataset allrecipes --load_dir "${RUN_DIR}/" --load_model last_model.pth --seed ${SEED} \
    --gamma ${GAMMA} --alpha_2 0.5 --anchor_rate 0.75 \
    --ckpt_dir "${RUN_DIR}/"

echo "Finished $(date)"
