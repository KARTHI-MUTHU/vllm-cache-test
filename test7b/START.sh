#!/usr/bin/env bash
# One command on the server: bash START.sh     Checks the files, uses what is already installed, runs in the background, shows progress.
# It ends with one file to send back: RESULTS_7B.zip. Public text only.
cd "$(dirname "$0")" || exit 1; W=$PWD
say() { echo; echo ">>> $*"; }
sha256sum -c --quiet FILES.sha256 || { say "STOP: a file is damaged. Unpack the zip again."; exit 1; }
if [ "${1:-}" != "work" ]; then
  if pgrep -f "engine_test.py" > /dev/null; then say "Stopping your older test first."; pkill -u "$(id -u)" -f "gpu_test/run_server.sh"; pkill -u "$(id -u)" -f "engine_test.py"; sleep 15; fi
  command -v nvidia-smi > /dev/null || { say "STOP: no NVIDIA card found."; exit 1; }
  G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1); export CUDA_VISIBLE_DEVICES=${G%%,*}; F=$(echo "${G##*,}" | tr -d ' ')
  say "Using card $CUDA_VISIBLE_DEVICES, which has $F MiB free."
  T=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' ')
  [ "$F" -ge 26000 ] || { say "STOP: the test needs 26000 MiB free. Try again when another program has finished."; exit 1; }
  export GPU_MEMORY; GPU_MEMORY=$(awk -v t="$T" 'BEGIN{printf "%.2f", 24500/t}')
  nohup bash START.sh work > progress.log 2>&1 < /dev/null &
  say "FILES OK. The test runs in the background. This window may be closed."; echo "To see progress:  tail -f $W/progress.log"; exit 0
fi
export PYTHONHASHSEED=0 VLLM_LOGGING_LEVEL=ERROR; O=$W/results; mkdir -p "$O"; MODEL=Qwen/Qwen2.5-7B-Instruct
PY=; for d in "$W/env_server" "$W/../env_server" "$W/../vllm-server-test/env_server" "$HOME/vllm-cache-test/vllm-server-test/env_server"; do
  [ -x "$d/bin/python" ] && [ "$("$d/bin/python" -c 'from importlib.metadata import version as v; print(v("vllm"))' 2>/dev/null)" = 0.36.0 ] && { PY=$d/bin/python; break; }; done
if [ -z "$PY" ]; then
  say "Installing vLLM 0.36.0 (10 to 20 minutes)."; PY=$W/env_server/bin/python
  command -v uv > /dev/null || { python3 -m venv "$W/env_uv" && "$W/env_uv/bin/pip" install -q uv && export PATH="$W/env_uv/bin:$PATH"; }
  uv venv -q --python 3.12 "$W/env_server" && uv pip install -q --python "$PY" vllm==0.36.0 pandas scikit-learn || { say "STOP: installation failed."; exit 1; }
fi
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv,noheader > "$O/gpu.txt"; cp FILES.sha256 "$O/"; echo "card $CUDA_VISIBLE_DEVICES share $GPU_MEMORY" >> "$O/gpu.txt"
"$PY" -c "from importlib.metadata import distributions as d; print('\n'.join(sorted({f'{x.name}=={x.version}' for x in d()})))" > "$O/packages.txt"
"$PY" -c "from huggingface_hub import model_info; print('$MODEL', model_info('$MODEL').sha)" > "$O/model.txt" 2>&1
run() { say "$1 started $(date +%H:%M)"; (cd gpu_test && "$PY" engine_test.py --model "$MODEL" "${@:2}" 2>&1) | sed -u "s#$HOME#<home>#g" | tee "$O/$1.log" | awk '/^\{/{n++; print "    test " n " done"; fflush()}'; grep -E '^finished|Error' "$O/$1.log" | cut -c1-300 | tail -3; }
pack() { "$PY" -c "import shutil; shutil.make_archive('$W/RESULTS_7B', 'zip', '$O')"; }
run short_trial --blocks 1499 --trials 1 --modes serial,reset --out "$O/smoke"
if grep '^finished' "$O/short_trial.log" | grep -q '"errors": \[\]' && ! grep -qE 'content_error|"derived_keys": 0' "$O/short_trial.log"; then say "SHORT TRIAL PASSED. Long runs start now."
else pack; say "STOP: the short trial failed. Send RESULTS_7B.zip; it holds the reason."; exit 1; fi
run run_1499 --blocks 1499 --trials 20 --minutes 90 --out "$O"; pack
run run_2999 --blocks 2999 --trials 10 --minutes 90 --out "$O"; pack
run run_async --blocks 1499 --trials 10 --minutes 60 --run-async 1 --out "$O/async"; pack
say "ALL FINISHED $(date +%H:%M). Send this file: $W/RESULTS_7B.zip"
