#!/usr/bin/env python3
"""Prepare an immutable PixFixer dedicated 1x8 PPU UCP release (offline, never submits).

Creates a NEW immutable release directory:
    <release_root>/<tag>/
        source/                  # 0444 files (node_entry.sh 0555), manifest-verified
            train.py, inference.py, requirements.txt,
            pixrestore/**/*.py, pixelfixer/**/*.py, configs/**/*.yaml, assets/**
            node_entry.sh
            source-manifest.json
            release-sha256.json
        payload.json             # template-derived UCP create body (NO signed URL)
        preview.json
        release-manifest.json

Refuses to overwrite an existing release directory or output root.
Does not require network access; reads the read-only DriveFixer template payload.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
import tempfile
from urllib.parse import parse_qs, unquote, urlparse, urlunparse

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_RELEASE_ROOT = PROJECT / ".ucp-train" / "releases"
DEFAULT_OUTPUT_PARENT = "/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs"
DEFAULT_TEMPLATE_PAYLOAD = (
    "/workspace/liz78@xiaopeng.com/project/drivefixer/.ucp-train/releases/"
    "liz78-dfix8-stitch-e0-v2-20261216T164716Z/payload.json"
)
DEFAULT_OSS_CONFIG = "/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig"
NEXUS_PYPI = "https://nexus-wl.xiaopeng.link/repository/ai_infra_pypi_group/simple"

AUTHORIZED_CSV_HOST = "cloudsim-ci-sh.oss-cn-wulanchabu-internal.aliyuncs.com"
AUTHORIZED_CSV_BUCKET = "cloudsim-ci-sh"
AUTHORIZED_CSV_KEY = (
    "sim_engine/ucp_input_v1/2026-11-26/liz78/89a3678f-315c-49ee-876b-9fc0fc7641f1.csv"
)
RESIGN_TTL_SECONDS = 7 * 86400

CFG_STAGE1A = "configs/drive/pixfixer_s_dl3dv_stage1a_416x240_1x8ppu.yaml"
CFG_STAGE1B = "configs/drive/pixfixer_s_dl3dv_stage1b_832x480_1x8ppu.yaml"
EVAL_MODULE = "pixelfixer.eval_difix_official"
STAGE1A_EMA_PRIMARY = "phase1a_416x240/checkpoints/checkpoint-00005000/ema_model.safetensors"
STAGE1A_EMA_FALLBACK = "phase1a_416x240/milestones/ema_step_00005000.safetensors"

# Files/dirs named explicitly by the agreed node_entry runtime contract.
REQUIRED_RUNTIME_FILES = (
    "train.py",
    "inference.py",
    "requirements.txt",
    "pixelfixer/dl3dv_cache.py",
    CFG_STAGE1A,
    CFG_STAGE1B,
    "pixelfixer/eval_difix_official.py",
    "assets/dl3dv_oss_inventory.json",
    "assets/dl3dv_trainval_test_split_1000scenes.json",
    "assets/dl3dv_benchmark_difix_test_scenes.txt",
    "assets/dl3dv_difix_frame_remap.json",
)

SOURCE_PATTERNS = (
    "train.py",
    "inference.py",
    "requirements.txt",
    "scripts/ucp_ray_driver.py",
    "pixrestore/**/*.py",
    "pixelfixer/**/*.py",
    "configs/**/*.yaml",
    "assets/**/*",
)
EXCLUDED_PARTS = {"__pycache__", ".git", ".ucp-train", "outputs", ".pytest_cache", ".mypy_cache"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_source_files(root: Path) -> list[str]:
    found: set[str] = set()
    for pattern in SOURCE_PATTERNS:
        for path in root.glob(pattern):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(root)
            if EXCLUDED_PARTS.intersection(rel.parts):
                continue
            if rel.parts[0] == "outputs" or rel.parts[0] == "data":
                continue
            found.add(rel.as_posix())
    return sorted(found)


def _render_node_entry(spec: dict) -> str:
    n_gpus = int(spec["gpus_per_node"])
    tag_q = shlex.quote(spec["tag"])
    out_q = shlex.quote(spec["output_root"])
    cfg_a_q = shlex.quote(spec["config_stage1a"])
    cfg_b_q = shlex.quote(spec["config_stage1b"])
    cache_q = shlex.quote(spec["dl3dv_cache_root"])
    oss_q = shlex.quote(spec["oss_config"])
    primary_q = shlex.quote(STAGE1A_EMA_PRIMARY)
    fallback_q = shlex.quote(STAGE1A_EMA_FALLBACK)
    return f"""#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd -P)"
cd -- "$SCRIPT_DIR"

TAG={tag_q}
OUT_ROOT={out_q}
STAGE_PID=""
STAGE_LOG=""
export OSS_CONFIG_SOURCE="${{OSS_CONFIG_SOURCE:-{spec['oss_config']}}}"

cleanup() {{
  local rc=$?
  if [ -n "${{STAGE_PID:-}}" ] && kill -0 "$STAGE_PID" 2>/dev/null; then
    echo "[node_entry] stopping background DL3DV staging pid=$STAGE_PID (exit rc=$rc)"
    kill "$STAGE_PID" 2>/dev/null || true
    wait "$STAGE_PID" 2>/dev/null || true
  fi
  rm -rf /dev/shm/pixelfixer-shm-* /dev/shm/pixelfixer-dl3dv-* \\
         /dev/shm/pixelfixer_* /tmp/pixelfixer-shm-* /tmp/pixelfixer-dl3dv-* \\
         2>/dev/null || true
  echo "[node_entry] cleanup done rc=$rc"
}}
trap cleanup EXIT

export PYTHONPATH="$SCRIPT_DIR:${{PYTHONPATH:-}}"
export XFORMERS_DISABLED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

if [ -f /usr/local/PPU_SDK/envsetup.sh ]; then
  echo "[node_entry] Sourcing /usr/local/PPU_SDK/envsetup.sh cuda"
  set +u
  # shellcheck disable=SC1091
  source /usr/local/PPU_SDK/envsetup.sh cuda
  set -u
fi
export PPU_HOME=/usr/local/PPU_SDK
export TORCH_HOME="${{TORCH_HOME:-/workspace/group_share/adc-sim/users/liz78/h3fixer_eval/metric_weight_cache/torch}}"

PY=/opt/ac2/bin/python3
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python || true)"
fi
if [ -z "${{PY:-}}" ] || [ ! -x "$PY" ]; then
  echo "[node_entry] ERROR: no usable python interpreter" >&2
  exit 1
fi

echo "[node_entry] TAG=$TAG Host=$(hostname) Python=$PY OUT_ROOT=$OUT_ROOT"
df -h /tmp /dev/shm || true
echo "[node_entry] OSS_CONFIG_SOURCE=$OSS_CONFIG_SOURCE"
if [ ! -f "$OSS_CONFIG_SOURCE" ]; then
  echo "[node_entry] ERROR: missing OSS config file: $OSS_CONFIG_SOURCE" >&2
  exit 1
fi

echo "[node_entry] Verifying immutable source-manifest.json ..."
"$PY" -u -B - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path("source-manifest.json").read_text(encoding="utf-8"))
assert isinstance(manifest, dict) and manifest, "empty source-manifest.json"
for rel, expected in manifest.items():
    p = Path(rel)
    assert not p.is_absolute() and ".." not in p.parts, f"unsafe manifest path: {{rel}}"
    assert p.is_file(), f"missing release file: {{rel}}"
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    assert actual == expected, f"release byte mismatch: {{rel}}"
print(f"[node_entry] Verified immutable release ({{len(manifest)}} files OK)", flush=True)
PY

echo "[node_entry] Dependency preflight ..."
"$PY" -u -B - <<'PY'
import importlib, os, subprocess, sys

module_to_pkg = {{
    "torch": None,
    "torchvision": None,
    "oss2": "oss2==2.19.1",
    "h5py": "h5py",
    "av": "av==15.1.0",
    "accelerate": "accelerate==1.7.0",
    "diffusers": "diffusers==0.37.1",
    "safetensors": "safetensors>=0.4",
    "timm": "timm>=0.9,<1.1",
    "einops": "einops>=0.7",
    "cv2": "opencv-python-headless",
    "tensorboard": "tensorboard>=2.14",
    "yaml": "PyYAML>=6",
    "tqdm": "tqdm>=4.65",
    "PIL": "pillow>=9.5",
    "torchmetrics": "torchmetrics==1.9.0",
    "torch_fidelity": "torch-fidelity==0.4.0",
    "lightning_utilities": "lightning-utilities==0.15.3",
    "imageio_ffmpeg": "imageio-ffmpeg==0.8.1",
}}
FORBIDDEN = {{"torch", "torchvision", "torchaudio"}}


def missing_modules():
    out = []
    for mod in module_to_pkg:
        try:
            importlib.import_module(mod)
        except Exception:
            out.append(mod)
    return out


missing = missing_modules()
install_pkgs = []
oss2_missing = False
for mod in missing:
    pkg = module_to_pkg[mod]
    if pkg is None:
        print(f"[node_entry] ERROR: base module missing and must not be pip-installed: {{mod}}", file=sys.stderr, flush=True)
        sys.exit(2)
    if pkg.lower().split("==")[0].split(">=")[0].split("<=")[0].strip() in FORBIDDEN:
        print(f"[node_entry] ERROR: refusing to install forbidden base package: {{pkg}}", file=sys.stderr, flush=True)
        sys.exit(2)
    if mod == "oss2":
        oss2_missing = True
        continue
    install_pkgs.append(pkg)

if install_pkgs:
    print(f"[node_entry] Missing modules={{missing}}; installing={{install_pkgs}} into /tmp/pixelfixer_pydeps", flush=True)
    base_cmd = [
        sys.executable, "-m", "pip", "install",
        "--target", "/tmp/pixelfixer_pydeps",
        "--no-cache-dir", "--upgrade", "--no-deps",
        "-i", {NEXUS_PYPI!r}, "--timeout", "120",
    ]
    cmd = base_cmd + ["--break-system-packages"] + install_pkgs
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        subprocess.run(base_cmd + install_pkgs, check=True, env={{**os.environ, "PIP_CONSTRAINT": ""}})
if oss2_missing:
    print("[node_entry] Installing oss2==2.19.1 WITH dependency closure (crcmod/pycryptodome/aliyun sdk) into /tmp/pixelfixer_pydeps", flush=True)
    oss2_cmd = [
        sys.executable, "-m", "pip", "install",
        "--target", "/tmp/pixelfixer_pydeps",
        "--no-cache-dir", "--upgrade", "-i", {NEXUS_PYPI!r}, "--timeout", "120",
        "oss2==2.19.1",
    ]
    proc = subprocess.run(oss2_cmd + ["--break-system-packages"])
    if proc.returncode != 0:
        subprocess.run(oss2_cmd, check=True, env={{**os.environ, "PIP_CONSTRAINT": ""}})
if install_pkgs or oss2_missing:
    sys.path.insert(0, "/tmp/pixelfixer_pydeps")
    importlib.invalidate_caches()
    still = missing_modules()
    if still:
        for mod in still:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                print(f"[node_entry] ERROR import {{mod}}: {{type(exc).__name__}}: {{exc}}", file=sys.stderr, flush=True)
        print(f"[node_entry] ERROR: modules still missing after pip install: {{still}}", file=sys.stderr, flush=True)
        sys.exit(3)
print("[node_entry] Dependency preflight OK", flush=True)
PY

if [ -d /tmp/pixelfixer_pydeps ]; then
  export PYTHONPATH="/tmp/pixelfixer_pydeps:$PYTHONPATH"
fi

echo "[node_entry] Re-checking imports and CUDA/PPU availability ..."
"$PY" -u -B - <<'PY'
import importlib, torch, torchvision
print(f"[node_entry] torch={{torch.__version__}} torchvision={{torchvision.__version__}} cuda={{torch.version.cuda}}", flush=True)
modules = [
    "torch", "torchvision", "oss2", "h5py", "av", "accelerate", "diffusers",
    "safetensors", "timm", "einops", "cv2", "tensorboard", "yaml", "tqdm",
    "PIL", "torchmetrics", "torch_fidelity", "imageio_ffmpeg",
]
missing = []
for mod in modules:
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{{mod}}:{{type(exc).__name__}}")
assert not missing, f"Required modules missing after preflight: {{missing}}"
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
count = torch.cuda.device_count()
print(f"[node_entry] CUDA/PPU devices={{count}} (available)", flush=True)
assert count >= 1, "No CUDA/PPU device visible"
PY

if [ -e "$OUT_ROOT" ]; then
  echo "[node_entry] ERROR: output root already exists; refusing non-isolated run: $OUT_ROOT" >&2
  exit 4
fi
mkdir -p "$OUT_ROOT/logs"
LOG_DIR="$OUT_ROOT/logs"
STAGE_LOG="$LOG_DIR/dl3dv_staging.log"
echo "[node_entry] Created isolated output root: $OUT_ROOT (logs=$LOG_DIR)"

cache_ready_file() {{
  local f
  for f in {cache_q}/dl3dv_train-*/.dl3dv_cache_ready.json; do
    if [ -f "$f" ]; then
      printf '%s\\n' "$f"
      return 0
    fi
  done
  return 1
}}

ready_scene_count() {{
  local f n count=0
  for f in {cache_q}/dl3dv_train-*/ready_scenes.jsonl; do
    if [ -f "$f" ]; then
      n="$(wc -l < "$f" 2>/dev/null | tr -d ' ' || echo 0)"
      count=$((count + ${{n:-0}}))
    fi
  done
  printf '%s\\n' "$count"
}}

staging_liveness_check() {{
  local phase="$1"
  local rf count
  if rf="$(cache_ready_file)"; then
    echo "[node_entry] [$phase] DL3DV full cache READY: $rf (ready_scenes=$(ready_scene_count)/827)"
    return 0
  fi
  if kill -0 "$STAGE_PID" 2>/dev/null; then
    count="$(ready_scene_count)"
    echo "[node_entry] [$phase] DL3DV staging RUNNING pid=$STAGE_PID ready_scenes=$count/827 log=$STAGE_LOG"
    return 0
  fi
  echo "[node_entry] ERROR: [$phase] DL3DV staging process exited before full cache ready (missing .dl3dv_cache_ready.json); tail $STAGE_LOG:" >&2
  tail -n 80 "$STAGE_LOG" >&2 || true
  return 1
}}

echo "[node_entry] === Starting progressive DL3DV H5 staging in background (log: $STAGE_LOG) ==="
"$PY" -u -B -m pixelfixer.dl3dv_cache --cache-root {cache_q} --workers 64 \\
  --oss-config "$OSS_CONFIG_SOURCE" --progressive > "$STAGE_LOG" 2>&1 &
STAGE_PID=$!
echo "[node_entry] Background DL3DV staging started pid=$STAGE_PID"

echo "[node_entry] Waiting for minimum ready scenes (32) before launching compute ..."
WAIT_RC=0
if command -v timeout >/dev/null 2>&1; then
  timeout 900 "$PY" -u -B -m pixelfixer.dl3dv_cache --cache-root {cache_q} \\
    --wait-ready 32 --oss-config "$OSS_CONFIG_SOURCE" || WAIT_RC=$?
else
  "$PY" -u -B -m pixelfixer.dl3dv_cache --cache-root {cache_q} \\
    --wait-ready 32 --oss-config "$OSS_CONFIG_SOURCE" || WAIT_RC=$?
fi
if [ "$WAIT_RC" -ne 0 ]; then
  echo "[node_entry] ERROR: DL3DV --wait-ready 32 failed rc=$WAIT_RC; inspecting staging pid=$STAGE_PID" >&2
  if kill -0 "$STAGE_PID" 2>/dev/null; then
    echo "[node_entry] staging process still running; ready_scenes=$(ready_scene_count)/827" >&2
  else
    echo "[node_entry] staging process is NOT running" >&2
  fi
  tail -n 80 "$STAGE_LOG" >&2 || true
  exit 6
fi
if ! staging_liveness_check "pre-stageA"; then
  exit 6
fi

STAGE_A_DIR="$OUT_ROOT/phase1a_416x240"
STAGE_B_DIR="$OUT_ROOT/phase1b_832x480"
EVAL_DIR="$OUT_ROOT/difix_eval/official_final"

echo "[node_entry] === Stage A: PixFixer 416x240 on DL3DV 827 scenes ({n_gpus} PPU) ==="
"$PY" -m accelerate.commands.launch --multi_gpu --num_processes {n_gpus} \\
  train.py --config {cfg_a_q} --output-dir "$STAGE_A_DIR"

STAGE_A_EMA="$STAGE_A_DIR/{STAGE1A_EMA_PRIMARY.removeprefix('phase1a_416x240/')}"
if [ ! -f "$STAGE_A_EMA" ]; then
  STAGE_A_EMA="$STAGE_A_DIR/{STAGE1A_EMA_FALLBACK.removeprefix('phase1a_416x240/')}"
fi
if [ ! -f "$STAGE_A_EMA" ]; then
  echo "[node_entry] ERROR: missing stage A EMA checkpoint under $STAGE_A_DIR" >&2
  exit 5
fi
echo "[node_entry] Stage A EMA checkpoint: $STAGE_A_EMA"

echo "[node_entry] Post-Stage-A DL3DV staging check ..."
if ! staging_liveness_check "post-stageA"; then
  exit 7
fi
if ! POST_STAGE_A_READY="$(cache_ready_file)"; then
  echo "[node_entry] Waiting for full DL3DV cache before Stage B (ready_scenes=$(ready_scene_count)/827) ..."
  WAIT_DEADLINE=$(( $(date +%s) + 1800 ))
  while [ "$(date +%s)" -lt "$WAIT_DEADLINE" ]; do
    if POST_STAGE_A_READY="$(cache_ready_file)"; then
      break
    fi
    if ! kill -0 "$STAGE_PID" 2>/dev/null; then
      if ! staging_liveness_check "post-stageA"; then
        exit 7
      fi
    fi
    sleep 5
  done
  if ! POST_STAGE_A_READY="$(cache_ready_file)"; then
    echo "[node_entry] ERROR: timed out waiting for full DL3DV cache before Stage B (ready_scenes=$(ready_scene_count)/827); tail $STAGE_LOG:" >&2
    tail -n 80 "$STAGE_LOG" >&2 || true
    exit 7
  fi
fi
echo "[node_entry] Full DL3DV cache READY before Stage B: $POST_STAGE_A_READY (ready_scenes=$(ready_scene_count)/827)"

echo "[node_entry] === Stage B: PixFixer 832x480 PI-RoPE ({n_gpus} PPU) ==="
"$PY" -m accelerate.commands.launch --multi_gpu --num_processes {n_gpus} \\
  train.py --config {cfg_b_q} --output-dir "$STAGE_B_DIR" --pretrained "$STAGE_A_EMA"

echo "[node_entry] === Final official DiFix evaluation ==="
"$PY" -u -B -m pixelfixer.eval_difix_official \\
  --phase1b-dir "$STAGE_B_DIR" --out-dir "$EVAL_DIR"

echo "[node_entry] Finalizing background DL3DV staging ..."
STAGE_RC=0
if [ -n "${{STAGE_PID:-}}" ]; then
  if kill -0 "$STAGE_PID" 2>/dev/null; then
    echo "[node_entry] Waiting for still-running DL3DV staging pid=$STAGE_PID ..."
    wait "$STAGE_PID" || STAGE_RC=$?
    echo "[node_entry] DL3DV staging finished rc=$STAGE_RC"
  else
    wait "$STAGE_PID" || STAGE_RC=$?
    echo "[node_entry] DL3DV staging already finished rc=$STAGE_RC"
  fi
fi
FINAL_READY_COUNT="$(ready_scene_count)"
if FINAL_READY_FILE="$(cache_ready_file)"; then
  echo "[node_entry] DL3DV staging summary: FULL READY file=$FINAL_READY_FILE ready_scenes=$FINAL_READY_COUNT/827 staging_rc=$STAGE_RC log=$STAGE_LOG"
  if [ "$STAGE_RC" -ne 0 ]; then
    echo "[node_entry] WARNING: DL3DV staging process exited rc=$STAGE_RC despite full ready marker" >&2
  fi
  STAGE_PID=""
else
  echo "[node_entry] ERROR: DL3DV staging summary: full cache NOT ready ready_scenes=$FINAL_READY_COUNT/827 staging_rc=$STAGE_RC log=$STAGE_LOG" >&2
  tail -n 80 "$STAGE_LOG" >&2 || true
  exit 8
fi

echo "[node_entry] === Writing completion receipt ==="
"$PY" -u -B - "$OUT_ROOT" "$STAGE_A_EMA" "$TAG" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out_root, stage_a_ema, tag = sys.argv[1:4]
out = Path(out_root)
ema = Path(stage_a_ema)
receipt = {{
    "status": "completed",
    "tag": tag,
    "output_root": str(out),
    "stage_a_dir": str(out / "phase1a_416x240"),
    "stage_a_ema": str(ema),
    "stage_a_ema_sha256": hashlib.sha256(ema.read_bytes()).hexdigest() if ema.is_file() else None,
    "stage_b_dir": str(out / "phase1b_832x480"),
    "official_eval_dir": str(out / "difix_eval" / "official_final"),
    "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}}
tmp = out / ".completion.json.tmp"
tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\\n", encoding="utf-8")
tmp.replace(out / "completion.json")
print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)
PY

echo "[node_entry] === PixFixer UCP job completed cleanly ==="
"""


def _validate_template_payload(payload: dict) -> dict:
    required_top = (
        "project_name",
        "cluster",
        "queue",
        "priority",
        "job_resource_request",
        "env_json",
        "application_config",
        "application_type",
        "data_source_config",
        "docker_image",
    )
    missing = [key for key in required_top if key not in payload]
    if missing:
        raise ValueError(f"Template payload missing fields: {missing}")
    if payload["project_name"] != "3dgsv2test":
        raise ValueError(f"Unexpected template project_name: {payload['project_name']!r}")
    if payload["cluster"] != "fuyao_ppu_infer":
        raise ValueError(f"Unexpected template cluster: {payload['cluster']!r}")
    if payload["queue"] != "adc-infer-ucp":
        raise ValueError(f"Unexpected template queue: {payload['queue']!r}")
    if payload["priority"] != "normal":
        raise ValueError(f"Unexpected template priority: {payload['priority']!r}")
    if payload.get("application_type") != "batch_inference":
        raise ValueError(f"Unexpected application_type: {payload.get('application_type')!r}")
    res = payload["job_resource_request"]
    expect_res = {
        "cpu": 1,
        "cpu_storage": 100,
        "cpu_type": "2c16G",
        "gpu": 1,
        "gpu_type": "8g80c880G",
        "gpu_storage": 1000,
        "head_type": "10c80G",
    }
    for key, value in expect_res.items():
        if res.get(key) != value:
            raise ValueError(f"Template job_resource_request.{key}={res.get(key)!r}, expected {value!r}")
    em = res.get("extra_metadata") or {}
    if em.get("gpuNum") != 8 or em.get("cpuCores") != 2 or em.get("cpuMemRatio") != 8:
        raise ValueError(f"Unexpected template extra_metadata: {em!r}")
    env = payload["env_json"]
    if isinstance(env, str):
        env = json.loads(env)
    if env.get("AUTOSCALER_CUSTOM_ENTRYPOINT") != "true":
        raise ValueError("Template env_json must enable AUTOSCALER_CUSTOM_ENTRYPOINT")
    cfg = payload["data_source_config"]
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    if cfg.get("data_source_type") != "id":
        raise ValueError(f"Unexpected data_source_type: {cfg.get('data_source_type')!r}")
    if cfg.get("id_type") != "SENSOR_CLIP_RECORD_TYPE":
        raise ValueError(f"Unexpected id_type: {cfg.get('id_type')!r}")
    procs = payload["application_config"].get("processors_config", [])
    gpu_procs = [p for p in procs if p.get("type") == "gpu"]
    if not gpu_procs or any(int(p.get("num_gpus", 0)) != 8 for p in gpu_procs):
        raise ValueError("Template application_config gpu processor must use num_gpus=8")
    return payload


def _canonical_asset_source(payload: dict, oss_config: str) -> tuple[str, dict]:
    cfg = payload["data_source_config"]
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    raw = str(cfg.get("ids_input", ""))
    parsed = urlparse(raw)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Template ids_input must be an https URL")
    if parsed.hostname != AUTHORIZED_CSV_HOST:
        raise ValueError(f"Unexpected template ids_input host: {parsed.hostname}")
    key = unquote(parsed.path.lstrip("/"))
    if key != AUTHORIZED_CSV_KEY:
        raise ValueError(f"Unexpected template ids_input key: {key}")
    if AUTHORIZED_CSV_BUCKET != parsed.hostname.split(".")[0]:
        raise ValueError("Authorized bucket/host mismatch")
    canonical = f"https://{AUTHORIZED_CSV_HOST}/{AUTHORIZED_CSV_KEY}"
    # Never carry a previously signed query string into the immutable payload.
    if parse_qs(parsed.query).get("Signature"):
        print("[ucp_prepare] Stripped signed query from template ids_input (canonical locator stored)", flush=True)
    asset_source = {
        "template_payload": str(DEFAULT_TEMPLATE_PAYLOAD),
        "canonical_url": canonical,
        "resign_bucket": AUTHORIZED_CSV_BUCKET,
        "resign_key": AUTHORIZED_CSV_KEY,
        "resign_ttl_seconds": RESIGN_TTL_SECONDS,
        "oss_config_path": oss_config,
        "submit_adapter": "scripts/ucp_submit.py",
    }
    return canonical, asset_source


def _build_job_command(source_dir: Path, pins: dict) -> str:
    code = (
        "import hashlib,os,pathlib,sys;"
        f"p=pathlib.Path({str(source_dir)!r});"
        f"d={pins!r};"
        "assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in d.items());"
        "os.execv(sys.executable,[sys.executable,'-u',str(p/'scripts/ucp_ray_driver.py'),str(p)])"
    )
    command = "python3 -u -c " + shlex.quote(code)
    if not (0 < len(command.encode("utf-8")) < 1000):
        raise ValueError(f"job_command length {len(command.encode('utf-8'))} exceeds <1000 byte limit")
    return command


def _write_readonly(path: Path, text: str, mode: int = 0o444) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


def stage_release(spec: dict) -> dict:
    tag = spec["tag"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError(f"Invalid tag (must match [A-Za-z0-9_-]+): {tag!r}")
    release_root = Path(spec["release_root"]).expanduser().resolve()
    release_dir = release_root / tag
    if release_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing immutable release: {release_dir}")
    output_root = Path(spec["output_root"]).expanduser()
    if not output_root.is_absolute() or ".." in output_root.parts:
        raise ValueError(f"output_root must be absolute without '..': {output_root}")
    if output_root.exists():
        raise FileExistsError(f"Refusing non-new output root: {output_root}")
    if output_root.name != tag:
        raise ValueError(f"output_root basename must equal tag {tag!r}: {output_root}")

    if spec.get("require_interfaces", True):
        missing = [rel for rel in REQUIRED_RUNTIME_FILES if not (PROJECT / rel).is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing agreed runtime interface files in project: " + ", ".join(missing)
            )
    else:
        missing = [rel for rel in REQUIRED_RUNTIME_FILES if not (PROJECT / rel).is_file()]
        if missing:
            print(f"[ucp_prepare] WARNING missing runtime interfaces: {missing}", flush=True)

    files = collect_source_files(PROJECT)
    if not files:
        raise ValueError(f"No source files collected from {PROJECT}")

    release_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{tag}-", dir=release_root))
    try:
        source_tmp = tmp / "source"
        source_tmp.mkdir(parents=True)
        manifest: dict[str, str] = {}
        for rel in files:
            src = PROJECT / rel
            dst = source_tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            digest = sha256_file(dst)
            if digest != sha256_file(src):
                raise ValueError(f"Source changed while staging: {rel}")
            manifest[rel] = digest

        node_entry_text = _render_node_entry(spec)
        node_entry_path = source_tmp / "node_entry.sh"
        node_entry_path.write_text(node_entry_text, encoding="utf-8")
        node_entry_path.chmod(0o555)
        node_entry_sha = sha256_bytes(node_entry_text.encode("utf-8"))

        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        manifest_sha = sha256_bytes(manifest_bytes)
        (source_tmp / "source-manifest.json").write_bytes(manifest_bytes)

        release_pins = {
            "schema": "pixelfixer-ucp-source-v1",
            "tag": tag,
            "output_root": str(output_root),
            "source_manifest_sha256": manifest_sha,
            "node_entry_sha256": node_entry_sha,
            "file_count": len(files),
        }
        release_pins_bytes = (json.dumps(release_pins, indent=2, sort_keys=True) + "\n").encode("utf-8")
        (source_tmp / "release-sha256.json").write_bytes(release_pins_bytes)
        release_pins_sha = sha256_bytes(release_pins_bytes)

        driver_rel = "scripts/ucp_ray_driver.py"
        if driver_rel not in manifest:
            raise FileNotFoundError(f"Missing UCP Ray driver in release source: {driver_rel}")
        driver_sha = manifest[driver_rel]
        entrypoint_checks = {
            "source/source-manifest.json": manifest_sha,
            "source/release-sha256.json": release_pins_sha,
            "source/node_entry.sh": node_entry_sha,
            "source/scripts/ucp_ray_driver.py": driver_sha,
        }
        job_command = _build_job_command(release_dir / "source", {
            "source-manifest.json": manifest_sha,
            "release-sha256.json": release_pins_sha,
            "node_entry.sh": node_entry_sha,
            "scripts/ucp_ray_driver.py": driver_sha,
        })
        # Ensure command length is within platform limit
        if len(job_command.encode("utf-8")) >= 1000:
            raise ValueError("job_command exceeds 1000 bytes")

        template = json.loads(Path(spec["template_payload"]).read_text(encoding="utf-8"))
        _validate_template_payload(template)
        canonical_url, asset_source = _canonical_asset_source(template, spec["oss_config"])

        body = json.loads(json.dumps(template))  # deep copy
        body["custom_name"] = tag
        body["description"] = (
            f"1x8 PPU PixFixer-S DL3DV Stage1A 416x240 -> Stage1B 832x480 (PI-RoPE) "
            f"+ official DiFix eval ({tag})"
        )
        body["job_command"] = job_command
        dsc = body["data_source_config"]
        if isinstance(dsc, str):
            dsc = json.loads(dsc)
        dsc["ids_input"] = canonical_url  # unsigned canonical locator only
        body["data_source_config"] = dsc

        payload_text = json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        _write_readonly(tmp / "payload.json", payload_text, 0o444)
        payload_sha = sha256_file(tmp / "payload.json")

        preview = {
            "name": tag,
            "tag": tag,
            "release": str(release_dir),
            "source_dir": str(release_dir / "source"),
            "output": str(output_root),
            "total_ppus": 8,
            "topology": "1 GPU Worker x 8 PPU + Head 10c80G + CPU Worker 2c16G",
            "resource": body["job_resource_request"],
            "payload_sha256": payload_sha,
            "source_manifest_sha256": manifest_sha,
            "release_sha256_sha256": release_pins_sha,
            "node_entry_sha256": node_entry_sha,
            "entrypoint_checks": entrypoint_checks,
            "asset_source": asset_source,
            "stages": {
                "config_stage1a": spec["config_stage1a"],
                "config_stage1b": spec["config_stage1b"],
                "stage1a_ema_primary": STAGE1A_EMA_PRIMARY,
                "stage1a_ema_fallback": STAGE1A_EMA_FALLBACK,
                "eval_module": EVAL_MODULE,
                "dl3dv_cache_root": spec["dl3dv_cache_root"],
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "submitted": False,
        }
        preview_text = json.dumps(preview, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        _write_readonly(tmp / "preview.json", preview_text, 0o444)

        # Release manifest pins every file except itself.
        manifest_files: dict[str, str] = {}
        for path in sorted(tmp.rglob("*")):
            if path.is_file() and path.name != "release-manifest.json":
                manifest_files[path.relative_to(tmp).as_posix()] = sha256_file(path)
        _write_readonly(
            tmp / "release-manifest.json",
            json.dumps(manifest_files, indent=2, sort_keys=True) + "\n",
            0o444,
        )

        # Make every source file read-only (node_entry.sh executable read-only).
        for path in tmp.rglob("*"):
            if path.is_file():
                if path.name == "node_entry.sh":
                    path.chmod(0o555)
                else:
                    path.chmod(0o444)

        if release_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing immutable release: {release_dir}")
        tmp.rename(release_dir)
    except Exception:
        for path in tmp.rglob("*"):
            try:
                if path.is_file():
                    path.chmod(0o600)
            except OSError:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    return {
        "prepared": True,
        "submitted": False,
        "tag": tag,
        "release": str(release_dir),
        "source_dir": str(release_dir / "source"),
        "output": str(output_root),
        "release_manifest": str(release_dir / "release-manifest.json"),
        "payload_sha256": preview["payload_sha256"],
        "source_manifest_sha256": manifest_sha,
        "node_entry_sha256": node_entry_sha,
        "job_command_bytes": len(job_command.encode("utf-8")),
        "file_count": len(files),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare immutable PixFixer UCP release (offline)")
    parser.add_argument("--tag", required=True, help="Release/job tag (alnum/_-)")
    parser.add_argument("--output-root", default=None,
                        help=f"Persistent output root (default: {DEFAULT_OUTPUT_PARENT}/<tag>)")
    parser.add_argument("--release-root", default=str(DEFAULT_RELEASE_ROOT),
                        help="Parent directory for immutable releases (default: .ucp-train/releases)")
    parser.add_argument("--template-payload", default=DEFAULT_TEMPLATE_PAYLOAD,
                        help="Read-only template payload.json from DriveFixer release")
    parser.add_argument("--oss-config", default=DEFAULT_OSS_CONFIG,
                        help="Read-only OSS config used later at submit time for CSV re-signing")
    parser.add_argument("--dl3dv-cache-root", default="/tmp/pixelfixer_dl3dv_cache")
    parser.add_argument("--allow-missing-interfaces", action="store_true",
                        help="Warn instead of failing when agreed runtime interface files are absent")
    args = parser.parse_args()

    tag = args.tag
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        print(f"[ucp_prepare] ERROR: invalid tag {tag!r}; must match [A-Za-z0-9_-]+", file=sys.stderr)
        return 2
    output_root = args.output_root or f"{DEFAULT_OUTPUT_PARENT}/{tag}"
    spec = {
        "tag": tag,
        "output_root": output_root,
        "release_root": args.release_root,
        "template_payload": args.template_payload,
        "oss_config": args.oss_config,
        "dl3dv_cache_root": args.dl3dv_cache_root,
        "config_stage1a": CFG_STAGE1A,
        "config_stage1b": CFG_STAGE1B,
        "gpus_per_node": 8,
        "require_interfaces": not args.allow_missing_interfaces,
    }
    try:
        receipt = stage_release(spec)
    except Exception as exc:  # noqa: BLE001
        print(f"[ucp_prepare] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
