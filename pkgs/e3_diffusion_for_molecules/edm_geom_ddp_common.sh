#!/usr/bin/env bash
# Sourced by both GEOM launchers; one definition of DDP batch and prefetch semantics.
NUM_GPUS="${NUM_GPUS:-4}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-${BATCH_SIZE:-64}}"
NUM_WORKERS="${NUM_WORKERS:-${DEFAULT_NUM_WORKERS:-4}}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
MASTER_PORT="${MASTER_PORT:-${DEFAULT_MASTER_PORT:-29500}}"
if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ && "${GLOBAL_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo 'NUM_GPUS and GLOBAL_BATCH_SIZE must be positive integers.' >&2
  exit 2
fi
if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
  echo 'GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS.' >&2
  exit 2
fi
read -r -a VISIBLE_GPU_ARGS <<< "${GPU_IDS//,/ }"
if (( ${#VISIBLE_GPU_ARGS[@]} < NUM_GPUS )); then
  echo 'GPU_IDS contains fewer devices than NUM_GPUS.' >&2
  exit 2
fi
PER_RANK_BATCH_SIZE=$((GLOBAL_BATCH_SIZE / NUM_GPUS))
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
DDP_LAUNCH=("${PYTHON_BIN:-python}" -m torch.distributed.run --nnodes=1
  --nproc_per_node="${NUM_GPUS}" --master_addr=127.0.0.1 --master_port="${MASTER_PORT}")
DDP_TRAIN_ARGS=(--ddp True --dp False --batch_size "${PER_RANK_BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}" --prefetch_factor "${PREFETCH_FACTOR}"
  --persistent_workers "${PERSISTENT_WORKERS:-True}" --pin_memory "${PIN_MEMORY:-True}")
echo "DDP: ${NUM_GPUS} ranks; batch ${PER_RANK_BATCH_SIZE}/rank (${GLOBAL_BATCH_SIZE} total); workers ${NUM_WORKERS}/rank; prefetch ${PREFETCH_FACTOR}/worker"
