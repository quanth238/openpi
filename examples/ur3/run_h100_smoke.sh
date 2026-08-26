#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This script must run inside an srun or sbatch compute allocation." >&2
  exit 2
fi
if [[ "$(hostname)" == login-* ]]; then
  echo "Refusing to run on a login node." >&2
  exit 2
fi
if [[ "${SLURM_NTASKS:-1}" != "1" ]]; then
  echo "This smoke test requires exactly one Slurm task; launch srun with --ntasks=1." >&2
  exit 2
fi

REPO_DIR="${OPENPI_REPO_DIR:-/mnt/data/quanth/projects/openpi-ur3}"
SOURCE_DATA="${UR3_V3_DATASET:-/mnt/data/quanth/datasets/lerobot_v3/ur3_vanilla_demo}"
LEROBOT_HOME="${HF_LEROBOT_HOME:-/mnt/data/quanth/datasets/lerobot_v21}"
OUTPUT_DATA="$LEROBOT_HOME/quanth238/ur3_vanilla_demo_v21"
CONVERSION_MARKER="$OUTPUT_DATA/.openpi_conversion.json"
RUN_ROOT="${OPENPI_UR3_RUN_ROOT:-/mnt/data/quanth/experiments/openpi/ur3_smoke}"
CONFIG_NAME="${OPENPI_UR3_CONFIG:-pi05_ur3_lora_smoke}"
RUN_NAME="${OPENPI_UR3_RUN_NAME:-${CONFIG_NAME}_$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_DIR="/mnt/data/quanth/slurm_logs/openpi_ur3"

export HF_LEROBOT_HOME="$LEROBOT_HOME"
export HF_HOME="/mnt/data/quanth/cache/huggingface"
export OPENPI_DATA_HOME="/mnt/data/quanth/cache/openpi"
export UV_CACHE_DIR="/mnt/data/quanth/cache/uv"
export XDG_CACHE_HOME="/mnt/data/quanth/cache"
export JAX_COMPILATION_CACHE_DIR="/mnt/data/quanth/cache/jax"
export WANDB_ENTITY="${WANDB_ENTITY:-quanth238-vinuniversity}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

mkdir -p "$LEROBOT_HOME/quanth238" "$RUN_ROOT" "$LOG_DIR" \
  "$HF_HOME" "$OPENPI_DATA_HOME" "$UV_CACHE_DIR" "$JAX_COMPILATION_CACHE_DIR"
exec > >(tee -a "$LOG_DIR/${RUN_NAME}.log") 2>&1

echo "job_id=$SLURM_JOB_ID host=$(hostname) repo=$REPO_DIR run=$RUN_NAME"
test -d "$REPO_DIR/.git"
test -f "$SOURCE_DATA/meta/info.json"

UV_TOOL_ENV="/mnt/data/quanth/cache/tools/uv"
if ! command -v uv >/dev/null; then
  if [[ ! -x "$UV_TOOL_ENV/bin/uv" ]]; then
    python3 -m venv "$UV_TOOL_ENV"
    "$UV_TOOL_ENV/bin/python" -m pip install "uv==0.8.15"
  fi
  export PATH="$UV_TOOL_ENV/bin:$PATH"
fi
uv --version

uv sync --project "$REPO_DIR" --frozen

if [[ ! -f "$CONVERSION_MARKER" ]]; then
  if [[ -e "$OUTPUT_DATA" ]]; then
    echo "Conversion output exists without a success marker: $OUTPUT_DATA" >&2
    echo "Preserve or remove that partial output before retrying." >&2
    exit 3
  fi
  uv run --project "$REPO_DIR" python "$REPO_DIR/examples/ur3/convert_ur3_lerobot_v3_to_v21.py" \
    --source-root "$SOURCE_DATA" \
    --output-root "$OUTPUT_DATA"
else
  echo "Using existing converted dataset: $OUTPUT_DATA"
fi

cd "$RUN_ROOT"
uv run --project "$REPO_DIR" python "$REPO_DIR/examples/ur3/validate_ur3_pipeline.py" \
  --config-name "$CONFIG_NAME"
uv run --project "$REPO_DIR" python "$REPO_DIR/scripts/compute_norm_stats.py" \
  --config-name "$CONFIG_NAME"
TRAIN_ARGS=("$CONFIG_NAME" --exp-name="$RUN_NAME")
if [[ -n "${OPENPI_UR3_FSDP_DEVICES:-}" ]]; then
  TRAIN_ARGS+=(--fsdp-devices="$OPENPI_UR3_FSDP_DEVICES")
fi
uv run --project "$REPO_DIR" python "$REPO_DIR/scripts/train.py" "${TRAIN_ARGS[@]}"

echo "UR3_PI05_TRAIN_SUCCESS config=$CONFIG_NAME run=$RUN_NAME checkpoint=$RUN_ROOT/checkpoints/$CONFIG_NAME/$RUN_NAME"
