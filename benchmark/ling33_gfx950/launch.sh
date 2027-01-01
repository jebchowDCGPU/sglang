#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODELS=${MODELS:?Set MODELS to the directory containing both checkpoints}
MODELS=$(cd "$MODELS" && pwd)
CACHE=${CACHE:-$HOME/.cache/ling33-gfx950}
IMAGE=${IMAGE:-lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261214}
PORT=${PORT:-30001}
GPUS=${GPUS:-0,1,2,3}
TP_SIZE=${TP_SIZE:-4}
EP_SIZE=${EP_SIZE:-2}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-1048576}
MAX_RUNNING=${MAX_RUNNING:-4}
MEM_FRACTION=${MEM_FRACTION:-0.85}
SERVED_NAME=${SERVED_NAME:-Ling-3.3-flash}
TEXT_ONLY=${TEXT_ONLY:-0}
DSPARK=${DSPARK:-1}
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-5}
DSPARK_DRAFT_TOKENS=${DSPARK_DRAFT_TOKENS:-6}
RADIX_CACHE=${RADIX_CACHE:-1}
CUDA_GRAPH_DECODE=${CUDA_GRAPH_DECODE:-full}
RESTART=${RESTART:-no}
NAME=${NAME:-ling33-dspark-fp8-opt-$(date -u +%Y%m%dT%H%M%SZ)}

[[ -f "$MODELS/Ling-3.3-flash/config.json" ]]
[[ -f "$MODELS/Ling-3.3-flash/model.safetensors.index.json" ]]
[[ -f "$ROOT/python/sglang/srt/layers/attention/ling/csa_hip.py" ]]
if timeout 2 bash -c "</dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then
    echo "Port $PORT is already in use" >&2
    exit 1
fi
mkdir -p "$CACHE/aiter-configs"
args=(
    --model-path /models/Ling-3.3-flash
    --served-model-name "$SERVED_NAME"
    --trust-remote-code
    --tp-size "$TP_SIZE"
    --ep-size "$EP_SIZE"
    --moe-a2a-backend none
    --moe-runner-backend aiter
    --fp8-gemm-backend aiter
    --attention-backend dsa
    --dsa-prefill-backend triton
    --dsa-decode-backend triton
    --linear-attn-backend triton
    --dtype bfloat16
    --kv-cache-dtype bf16
    --page-size 64
    --context-length "$CONTEXT_LENGTH"
    --chunked-prefill-size 8192
    --max-running-requests "$MAX_RUNNING"
    --mem-fraction-static "$MEM_FRACTION"
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":16}'
    --cuda-graph-backend-decode "$CUDA_GRAPH_DECODE"
    --cuda-graph-backend-prefill disabled
    --cuda-graph-max-bs-decode "$MAX_RUNNING"
    --enable-aiter-allreduce-fusion
    --reasoning-parser auto
    --tool-call-parser auto
    --enable-metrics
    --watchdog-timeout 3600
    --host 127.0.0.1
    --port "$PORT"
)
if [[ "$TEXT_ONLY" == 1 ]]; then
    args+=(--disable-multimodal)
fi
if [[ "$RADIX_CACHE" == 0 ]]; then
    args+=(--disable-radix-cache)
else
    args+=(--mamba-radix-cache-strategy extra_buffer)
fi
if [[ "$DSPARK" == 1 ]]; then
    [[ -f "$MODELS/Ling-3.3-flash-dspark/draft_model.safetensors.index.json" ]]
    args+=(
        --speculative-algorithm DSPARK
        --speculative-draft-model-path /models/Ling-3.3-flash-dspark
        --speculative-draft-attention-backend triton
        --speculative-dspark-block-size "$DSPARK_BLOCK_SIZE"
        --speculative-num-draft-tokens "$DSPARK_DRAFT_TOKENS"
        --speculative-draft-model-quantization unquant
        --speculative-draft-kv-cache-dtype bf16
    )
fi
docker run -d --name "$NAME" \
    --network host --ipc=host --shm-size 32g --restart "$RESTART" \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add render \
    --ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1 \
    --log-driver json-file --log-opt max-size=1g --log-opt max-file=3 \
    -e CUDA_VISIBLE_DEVICES="$GPUS" \
    -e PYTHONPATH=/opt/ling/python \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e SGLANG_USE_AITER=1 \
    -e SGLANG_RAGGED_VERIFY_MODE=static \
    -e SGLANG_SET_CPU_AFFINITY=1 \
    -e HIP_FORCE_DEV_KERNARG=1 \
    -e TORCH_BLAS_PREFER_HIPBLASLT=1 \
    -e AITER_ONLINE_TUNE=0 \
    -e AITER_LOG_LEVEL=WARNING \
    -e PYTORCH_ROCM_ARCH=gfx950 \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=4 \
    -e OPENBLAS_NUM_THREADS=1 \
    -v "$MODELS:/models:ro" \
    -v "$ROOT/benchmark/ling33_gfx950:/opt/ling/bench:ro" \
    -v "$ROOT/python:/opt/ling/python:ro" \
    -v "$CACHE:/root/.cache" \
    -v "$CACHE/aiter-configs:/tmp/aiter_configs" \
    "$IMAGE" \
    python -m sglang.launch_server "${args[@]}"
echo "Container $NAME on http://127.0.0.1:$PORT"
