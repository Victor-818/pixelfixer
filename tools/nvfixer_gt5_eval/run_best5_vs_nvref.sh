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
for mod, pkg in (
    ("cv2", "opencv-python-headless"),
    ("yaml", "PyYAML"),
    ("imageio_ffmpeg", "imageio-ffmpeg"),
    ("safetensors", "safetensors"),
    ("timm", "timm"),
    ("einops", "einops"),
):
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
PF_CFG="$REPO_ROOT/configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml"
PF_CKPT="/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/pixfixer-s-stage1-20261215T171757Z/phase1b_832x480/best_gt5_ema.safetensors"
OUT_DIR="${OUT_DIR:-/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/best5_pixelfixer_vs_nvfixer700k_ref}"

"$PYTHON_BIN" -u "$SCRIPT_DIR/render_best5_vs_nvref.py" \
  --render-root "$GT5_RENDER_SRC" \
  --gt-root "$GT5_GT_SRC" \
  --train-ts-json "$SCRIPT_DIR/gt5_p04_train_timestamps.json" \
  --pf-config "$PF_CFG" \
  --pf-ckpt "$PF_CKPT" \
  --output-dir "$OUT_DIR" \
  --batch-size 8
