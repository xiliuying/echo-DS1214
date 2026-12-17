#!/usr/bin/env bash
# One bounded run. Stop early by creating $out/STOP in the same run directory.
set -euo pipefail
umask 027
cd /data/gbw
base=/data/gbw/echo_ds1214_adapt
cd "$base"
export HOME=/data/gbw/cache/deepseek-v4.1-flash-1214/home
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export SGLANG_DS1214_SM120_TORCH_INDEXER=1
export PYTHONPATH="$base/compat/sm120_torch_indexer"
out=$base/results/baseline/ruler/niah_multikey_2/ctx40960-tp8-sm120-torch/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$(dirname "$out")" "$HOME"
mkdir "$out"
echo "$out"
exec >> "$out/control.log" 2>&1
date -u
echo "$$" > "$out/controller.pid"
sha256sum -c - <<'CHECK'
684375591cbe386e30931e0f515af708888266f4821553293fdf9383906dcae4  scripts/start_ds1214_baseline.sh
83e598b26e9f2ed61c2facc1e9faccca4cc5273af7c7e401eb819691f4d0bb6a  compat/sm120_torch_indexer/sitecustomize.py
CHECK
sed -e 's/--context-length 8192/--context-length 40960/' \
    -e 's/--max-total-tokens 8192/--max-total-tokens 40960 --chunked-prefill-size 4096 --decode-log-interval 1/' \
    scripts/start_ds1214_baseline.sh > "$out/launch.sh"
for attempt in 1 2; do
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits > "$out/before-$attempt.csv"
  awk -F, '$2 > 32 || $3 != 0 {exit 1} END {if (NR != 8) exit 1}' "$out/before-$attempt.csv"
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
  [[ -z "$(ss -Hltn '( sport = :30000 )')" ]]
  if ((attempt == 1)); then sleep 3; fi
done
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > "$out/gpu.csv" &
sampler=$!
bash "$out/launch.sh" > "$out/server.log" 2>&1 &
server=$!
cleanup() {
  date -u
  kill -TERM "$server" 2>/dev/null || true
  wait "$server" || true
  kill -TERM "$sampler" 2>/dev/null || true
  wait "$sampler" || true
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader > "$out/after.csv"
  ss -Hltn '( sport = :30000 )'
  date -u
  touch "$out/STOPPED"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
echo "$server" > "$out/server.pid"
until [[ -e "$out/STOP" ]] || ! kill -0 "$server" 2>/dev/null || ((SECONDS >= 1200)); do
  sleep 2
done
