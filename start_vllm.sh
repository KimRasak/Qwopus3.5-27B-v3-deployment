#!/bin/bash
# Qwopus3.5-27B-v3 vLLM Server
# Provides OpenAI-compatible API, works with anthropic_proxy.py for Claude Code access

# Configuration - Set these before running
CONDA_ENV=${CONDA_ENV:-/path/to/conda/env}        # e.g., /home/user/miniconda3/envs/vllm
MODEL=${MODEL:-/path/to/Qwopus3.5-27B-v3}         # Model weights path
NVIDIA_LIBS=${CONDA_ENV}/lib/python3.11/site-packages

export PATH=${CONDA_ENV}/bin:$PATH
export CUDA_HOME=${CONDA_ENV}

export LIBRARY_PATH=\
${CONDA_ENV}/targets/x86_64-linux/lib:\
${NVIDIA_LIBS}/nvidia/cublas/lib:\
${NVIDIA_LIBS}/nvidia/cuda_runtime/lib:\
/usr/local/cuda/lib64

export LD_LIBRARY_PATH=\
${NVIDIA_LIBS}/nvidia/cublas/lib:\
${NVIDIA_LIBS}/nvidia/cuda_runtime/lib:\
${NVIDIA_LIBS}/nvidia/nccl/lib:\
${NVIDIA_LIBS}/nvidia/cudnn/lib:\
${NVIDIA_LIBS}/nvidia/cufft/lib:\
${NVIDIA_LIBS}/nvidia/curand/lib:\
${NVIDIA_LIBS}/nvidia/cusolver/lib:\
${NVIDIA_LIBS}/nvidia/cusparse/lib:\
${CONDA_ENV}/lib:\
/usr/local/cuda/lib64

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2}

PORT=${PORT:-8767}
TP=${TP:-2}
MAX_LEN=${MAX_LEN:-200000}

echo "=== Qwopus3.5-27B-v3 vLLM Server ==="
echo "Port: ${PORT}  TP: ${TP}  MaxLen: ${MAX_LEN}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "======================================"

${CONDA_ENV}/bin/vllm serve ${MODEL} \
  --host 0.0.0.0 \
  --port ${PORT} \
  --tensor-parallel-size ${TP} \
  --max-model-len ${MAX_LEN} \
  --gpu-memory-utilization 0.90 \
  --served-model-name Qwopus3.5-27B-v3 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3
