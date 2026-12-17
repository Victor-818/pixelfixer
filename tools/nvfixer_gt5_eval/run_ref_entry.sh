#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
cd -- "$REPO_ROOT"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1

PYTHON_BIN=""
for cand in python3 python /usr/bin/python3 /usr/bin/python /opt/conda/bin/python; do
  if command -v "$cand" >/dev/null 2>&1; then
    resolved="$(command -v "$cand")"
    if "$resolved" -c "import torch, cosmos_predict2, transformer_engine" >/dev/null 2>&1; then
      PYTHON_BIN="$resolved"
      break
    fi
  fi
done
[ -n "$PYTHON_BIN" ] || { echo "No Python with cosmos_predict2 found" >&2; exit 1; }

"$PYTHON_BIN" -u -B - <<"PY"
import importlib, subprocess, sys
missing = []
for mod, pkg in (("cv2", "opencv-python-headless"), ("yaml", "PyYAML"), ("imageio_ffmpeg", "imageio-ffmpeg")):
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pkg)
if missing:
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--break-system-packages",
        "-i", "https://nexus-wl.xiaopeng.link/repository/ai_infra_pypi_group/simple",
        "--timeout", "120", *missing,
    ], check=True)
PY

GT5_RENDER_SRC="/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/gt5_render_baseline_20261211T063734Z/render"
GT5_GT_SRC="/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/unified_v2_legacy_s4500_n50_reuse_20261211T030159Z/gt5-inference/gt"
PF_VIDS="/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/gt5_compare_videos_20261216"
OUT_DIR="${OUT_DIR:-/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/nvfixer_700k_p04ref_eval}"

mkdir -p /tmp/pixelfixer_gt5_cache
if [ ! -f /tmp/pixelfixer_gt5_cache/.ready ]; then
  cp -a "$GT5_RENDER_SRC" /tmp/pixelfixer_gt5_cache/render
  cp -a "$GT5_GT_SRC" /tmp/pixelfixer_gt5_cache/gt
  touch /tmp/pixelfixer_gt5_cache/.ready
fi

"$PYTHON_BIN" -u "$SCRIPT_DIR/eval_nvfixer_ref_gt5.py" \
  --render-root /tmp/pixelfixer_gt5_cache/render \
  --gt-root /tmp/pixelfixer_gt5_cache/gt \
  --train-ts-json "$SCRIPT_DIR/gt5_p04_train_timestamps.json" \
  --pf-videos-dir "$PF_VIDS" \
  --gt5-path "$REPO_ROOT/assets/gt5_test.txt" \
  --output-dir "$OUT_DIR" \
  --batch-size 8
