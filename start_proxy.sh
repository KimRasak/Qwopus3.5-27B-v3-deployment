#!/bin/bash
# Anthropic API Proxy for Qwopus3.5-27B-v3
# Translates Claude Code Anthropic protocol to OpenAI protocol

CONDA_ENV=${CONDA_ENV:-/path/to/conda/env}  # Set your conda environment path
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

VLLM_URL=${VLLM_URL:-http://localhost:8767}
PROXY_PORT=${PROXY_PORT:-8801}
MODEL_NAME=${MODEL_NAME:-Qwopus3.5-27B-v3}

source activate "${CONDA_ENV}" 2>/dev/null || conda activate "${CONDA_ENV}"

echo "=== Anthropic API Proxy ==="
echo "Proxy:  0.0.0.0:${PROXY_PORT}"
echo "vLLM:   ${VLLM_URL}"
echo "Model:  ${MODEL_NAME}"
echo "==========================="

python "${SCRIPT_DIR}/anthropic_proxy.py" \
  --vllm-url "${VLLM_URL}" \
  --port "${PROXY_PORT}" \
  --model-name "${MODEL_NAME}"
