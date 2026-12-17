#!/usr/bin/env bash
set -euo pipefail

GBW_ROOT="${GBW_ROOT:-/data/gbw}"
MODEL_PATH="${DS1214_MODEL_PATH:-${GBW_ROOT}/models/DeepSeek-V4.1-Flash-1214/hf}"
VENV_PATH="${DS1214_VENV_PATH:-${GBW_ROOT}/envs/ds1214-sglang-a9f821e-baseline-20261217}"

# Keep runtime, compiler, tokenizer and model-serving caches under /data/gbw.
export XDG_CACHE_HOME="${GBW_ROOT}/cache/deepseek-v4.1-flash-1214"
export HF_HOME="${GBW_ROOT}/cache/huggingface"
export TORCH_HOME="${GBW_ROOT}/cache/deepseek-v4.1-flash-1214/torch"
export TRITON_CACHE_DIR="${GBW_ROOT}/cache/deepseek-v4.1-flash-1214/triton"
export CUDA_CACHE_PATH="${GBW_ROOT}/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="${GBW_ROOT}/cache/deepseek-v4.1-flash-1214/inductor"
export FLASHINFER_WORKSPACE_DIR="${GBW_ROOT}/cache/deepseek-v4.1-flash-1214/flashinfer"
export TMPDIR="${GBW_ROOT}/tmp/deepseek-v4.1-flash-1214"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export PATH="${VENV_PATH}/bin:${CUDA_HOME}/bin:${PATH}"

# The server's system Python is intentionally left untouched. Triton needs
# CPython development headers during JIT compilation, so an Ubuntu .deb is
# extracted under /data/gbw and exposed through compiler include paths.
PYTHON_DEV_INCLUDE_ROOT="${PYTHON_DEV_INCLUDE_ROOT:-${GBW_ROOT}/echo_ds1214_adapt/vendor/python312-dev/3.12.3-1ubuntu0.18/rootfs/usr/include}"
if [[ ! -f "${PYTHON_DEV_INCLUDE_ROOT}/python3.12/Python.h" || \
      ! -f "${PYTHON_DEV_INCLUDE_ROOT}/x86_64-linux-gnu/python3.12/pyconfig.h" ]]; then
  echo "Python 3.12 development headers not found under ${PYTHON_DEV_INCLUDE_ROOT}" >&2
  exit 1
fi
export CPATH="${PYTHON_DEV_INCLUDE_ROOT}:${PYTHON_DEV_INCLUDE_ROOT}/python3.12:${PYTHON_DEV_INCLUDE_ROOT}/x86_64-linux-gnu/python3.12${CPATH:+:${CPATH}}"

mkdir -p \
  "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${TRITON_CACHE_DIR}" \
  "${CUDA_CACHE_PATH}" "${TORCHINDUCTOR_CACHE_DIR}" \
  "${FLASHINFER_WORKSPACE_DIR}" "${TMPDIR}"

exec "${VENV_PATH}/bin/python" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name DeepSeek-V4.1-Flash-1214 \
  --host 127.0.0.1 \
  --port 30000 \
  --tp-size 8 \
  --ep-size 8 \
  --context-length 8192 \
  --max-total-tokens 8192 \
  --max-running-requests 1 \
  --mem-fraction-static 0.90 \
  --disable-radix-cache \
  --trust-remote-code
