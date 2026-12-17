#!/usr/bin/env bash
set -euo pipefail

GBW_ROOT="${GBW_ROOT:-/data/gbw}"
COMPAT_DIR="${GBW_ROOT}/echo_ds1214_adapt/compat/sm120_torch_indexer"

# Keep this opt-in compatibility path separate from the normal baseline.
export SGLANG_DS1214_SM120_TORCH_INDEXER=1
export PYTHONPATH="${COMPAT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

exec bash "${GBW_ROOT}/echo_ds1214_adapt/scripts/start_ds1214_baseline.sh"
