#!/usr/bin/env bash
# One-command run on a Linux server with an NVIDIA card (driver 580 or later). The engine takes 80% of the memory of the card, so nothing else should be using it; use a card with 32 GB or more. On a large card: GPU_MEMORY=0.25 bash gpu_test/run_server.sh.
# Usage: bash gpu_test/run_server.sh        Result: vllm_cache_results_server2.zip in the current folder
# Public text only. No password or key. Everything is written below the folder that holds this script.
set -uo pipefail
cd "$(dirname "$0")/.."; W=$PWD; O=$W/results_server2; mkdir -p "$O"
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; V=${VLLM_VERSION:-0.36.0}; PY=$W/env_server/bin/python; export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONHASHSEED=0
command -v nvidia-smi > /dev/null || { echo "No NVIDIA card found."; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader | tee "$O/gpu.txt"
sha256sum gpu_test/engine_test.py src/stack.py src/corpus.py data/*.csv > "$O/files.sha256"
if [ ! -x "$PY" ]; then
  command -v uv > /dev/null || { python3 -m venv "$W/env_uv" && "$W/env_uv/bin/pip" install -q uv && export PATH="$W/env_uv/bin:$PATH"; }
  uv venv -q --python 3.12 "$W/env_server" && uv pip install -q --python "$PY" "vllm==$V" pandas scikit-learn || { echo "Installation failed."; exit 1; }
fi
uv pip freeze --python "$PY" > "$O/packages.txt" 2>/dev/null
"$PY" -c "from huggingface_hub import model_info; print('$MODEL', model_info('$MODEL').sha)" | tee "$O/model.txt"
run() { echo "== $1: $(date +%H:%M)"; (cd gpu_test && "$PY" engine_test.py --model "$MODEL" "${@:2}" 2>&1) | sed -u "s#$W#<work>#g" | tee "$O/$1.log" | grep --line-buffered -E '^\{|^finished|Error' | cut -c1-160; }
run smoke --blocks 1499 --trials 1 --modes serial,reset --out "$O/smoke"
if grep '^finished' "$O/smoke.log" | grep -q '"errors": \[\]' && ! grep -qE 'content_error|"derived_keys": 0' "$O/smoke.log"; then
  run run_1499 --blocks 1499 --trials 30 --minutes 120 --out "$O"
  run run_2999 --blocks 2999 --trials 30 --minutes 180 --out "$O"
  run run_async --blocks 1499 --trials 30 --minutes 120 --run-async 1 --out "$O/async"
else echo "The short trial failed. Send the zip anyway: it holds the error log."; fi
"$PY" -c "import shutil; print('Send this file:', shutil.make_archive('$W/vllm_cache_results_server2', 'zip', '$O'))"
