#!/usr/bin/env python3
"""Prepare and optionally submit an immutable PixelFixer Fuyao 1x8 A100 Stage 1 job.

Supports single-config runs or chained Phase 1A (416x240) -> Phase 1B (832x480) inside
one 1x8 A100 allocation, with:
  - Immutable source release + source-manifest.json SHA256 verification
  - A100 container dependency preflight (idempotent Nexus PyPI install of missing pure-Python deps)
  - One-time node-local staging of the frozen 4,235-frame GT5 lossless PNGs to /tmp/pixelfixer_gt5_cache
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / ".fuyao-train" / "releases"
FUYAO_CLI = "/opt/ac2/bin/fuyao"
DEFAULT_IMAGE = "infra-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/data-infra/fuyao:liz78-261124-0404"
DEFAULT_OSS_CONFIG = "/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig"
DEFAULT_GT5_RENDER_SRC = (
    "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
    "gt5_render_baseline_20261211T063734Z/render"
)
DEFAULT_GT5_GT_SRC = (
    "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
    "unified_v2_legacy_s4500_n50_reuse_20261211T030159Z/gt5-inference/gt"
)
NEXUS_PYPI = "https://nexus-wl.xiaopeng.link/repository/ai_infra_pypi_group/simple"

STAGE_PATTERNS = (
    "train.py",
    "inference.py",
    "requirements.txt",
    "pixrestore/**/*.py",
    "pixelfixer/**/*.py",
    "configs/**/*.yaml",
    "assets/sparserecon-index.json",
    "assets/gt25_test.txt",
    "assets/gt5_test.txt",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_release_files(root: Path) -> list[str]:
    found: set[str] = set()
    for pattern in STAGE_PATTERNS:
        for path in root.glob(pattern):
            if path.is_file() and "__pycache__" not in path.parts:
                found.add(path.relative_to(root).as_posix())
    return sorted(found)


def _render_node_entry(spec: dict) -> str:
    n_gpus = int(spec["gpus_per_node"])
    out_root = spec["output_root"]
    cfg_1a = spec.get("config_stage1a")
    cfg_1b = spec.get("config_stage1b")
    only_1b = bool(spec.get("only_stage1b", False))
    out_1a = f"{out_root}/phase1a_416x240"
    out_1b = f"{out_root}/phase1b_832x480"
    stage1a_steps = int(spec["stage1a_steps"])
    stage1a_ckpt = (
        spec.get("pretrained")
        or f"{out_1a}/checkpoints/checkpoint-{stage1a_steps:08d}/ema_model.safetensors"
    )

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"',
        'cd -- "$SCRIPT_DIR"',
        'export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"',
        "export PYTHONUNBUFFERED=1",
        "export PYTHONDONTWRITEBYTECODE=1",
        "export OMP_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export XFORMERS_DISABLED=1",
        "export TOKENIZERS_PARALLELISM=false",
        "",
        'PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python}"',
        'if [ ! -x "$PYTHON_BIN" ]; then PYTHON_BIN="$(command -v python3 || command -v python)"; fi',
        'echo "[node_entry] Host=$(hostname) Python=$PYTHON_BIN BIFROST_JOB_NAME=${BIFROST_JOB_NAME:-<unset>}"',
        "nvidia-smi -L || true",
        "df -h /dev/shm /tmp || true",
        "",
        "# 1. Verify frozen source manifest SHA256 before running",
        '"$PYTHON_BIN" -u -B - <<"PY"',
        "import hashlib, json, os, pathlib",
        'manifest = json.loads(pathlib.Path("source-manifest.json").read_text())',
        'for rel, expected in manifest.items():',
        '    actual = hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest()',
        '    assert actual == expected, f"Release byte mismatch: {rel}"',
        'print(f"[node_entry] Verified immutable release ({len(manifest)} files OK)", flush=True)',
        "PY",
        "",
        "# 2. Idempotent install of missing pure-Python deps (never replaces base torch/cuda)",
        '"$PYTHON_BIN" -u -B - <<"PY"',
        "import importlib, subprocess, sys",
        "required = [",
        '    ("oss2", "oss2==2.19.1"),',
        '    ("timm", "timm>=0.9,<1.1"),',
        '    ("einops", "einops>=0.7"),',
        '    ("accelerate", "accelerate>=0.31"),',
        '    ("diffusers", "diffusers>=0.30.3"),',
        '    ("safetensors", "safetensors>=0.4"),',
        '    ("yaml", "PyYAML>=6"),',
        '    ("tqdm", "tqdm>=4.65"),',
        '    ("cv2", "opencv-python-headless"),',
        '    ("tensorboard", "tensorboard>=2.14"),',
        "]",
        "missing = []",
        "for mod, pkg in required:",
        "    try:",
        "        importlib.import_module(mod)",
        "    except Exception:",
        "        missing.append(pkg)",
        "if missing:",
        '    print(f"[node_entry] Installing missing deps: {missing}", flush=True)',
        "    subprocess.run([",
        '        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--break-system-packages",',
        f'        "-i", {NEXUS_PYPI!r}, "--timeout", "120", *missing',
        "    ], check=True)",
        "import torch, torchvision, oss2, timm, accelerate, diffusers, einops, safetensors, cv2, tensorboard",
        "from torch.utils.tensorboard import SummaryWriter",
        'assert torch.cuda.is_available(), "CUDA unavailable on A100 worker"',
        'assert "ppu" not in torch.__version__.lower(), f"Unexpected PPU torch build: {torch.__version__}"',
        'print(f"[node_entry] Runtime ready: torch={torch.__version__} gpus={torch.cuda.device_count()} oss2={oss2.__version__} timm={timm.__version__} tb={tensorboard.__version__}", flush=True)',
        "PY",
        "",
        "# 3. Stage frozen 4,235-frame GT5 lossless PNGs to node-local /tmp once",
        "mkdir -p /tmp/pixelfixer_oss_cache /tmp/pixelfixer_meta_cache /tmp/pixelfixer_gt5_cache",
        'if [ ! -f /tmp/pixelfixer_gt5_cache/.ready ]; then',
        '  echo "[node_entry] Staging 4,235 GT5 lossless pairs to /tmp/pixelfixer_gt5_cache ..."',
        f"  cp -a {shlex.quote(spec['gt5_render_src'])} /tmp/pixelfixer_gt5_cache/render",
        f"  cp -a {shlex.quote(spec['gt5_gt_src'])} /tmp/pixelfixer_gt5_cache/gt",
        "  touch /tmp/pixelfixer_gt5_cache/.ready",
        '  echo "[node_entry] GT5 local cache ready ($(du -sh /tmp/pixelfixer_gt5_cache | cut -f1))"',
        "fi",
        "",
        f"mkdir -p {shlex.quote(out_root)}",
    ]

    if not only_1b and cfg_1a:
        lines.extend(
            [
                'echo "[node_entry] === Starting Phase 1A (416x240 warmup) ==="',
                f'"$PYTHON_BIN" -m accelerate.commands.launch --multi_gpu --num_processes {n_gpus} '
                f"train.py --config {shlex.quote(cfg_1a)} --output-dir {shlex.quote(out_1a)}",
            ]
        )

    if cfg_1b:
        tb_offset_arg = " --tb-step-offset 0" if only_1b else ""
        lines.extend(
            [
                "",
                f'if [ ! -f {shlex.quote(stage1a_ckpt)} ]; then',
                f'  echo "[node_entry] ERROR: Missing Phase 1B init checkpoint: {stage1a_ckpt}" >&2',
                "  exit 1",
                "fi",
                'echo "[node_entry] === Starting Phase 1B (832x480 PI-RoPE refinement) ==="',
                f'"$PYTHON_BIN" -m accelerate.commands.launch --multi_gpu --num_processes {n_gpus} '
                f"train.py --config {shlex.quote(cfg_1b)} "
                f"--output-dir {shlex.quote(out_1b)} "
                f"--pretrained {shlex.quote(stage1a_ckpt)}{tb_offset_arg}",
            ]
        )

    lines.append('echo "[node_entry] === Training job completed cleanly ==="')
    return "\n".join(lines) + "\n"


def stage_immutable_release(root: Path, release_dir: Path, spec: dict) -> dict:
    files = collect_release_files(root)
    if not files:
        raise ValueError(f"No release files found under {root}")
    manifest = {rel: sha256_bytes((root / rel).read_bytes()) for rel in files}
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    spec_bytes = json.dumps(spec, indent=2, sort_keys=True).encode("utf-8")
    source_sha = sha256_bytes(manifest_bytes)
    spec_sha = sha256_bytes(spec_bytes)

    release_dir.parent.mkdir(parents=True, exist_ok=True)
    if release_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing immutable release: {release_dir}")

    tmp = Path(tempfile.mkdtemp(prefix=".source-", dir=release_dir.parent))
    try:
        for rel, expected in manifest.items():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, dst)
            if sha256_bytes(dst.read_bytes()) != expected:
                raise ValueError(f"File changed while staging: {rel}")

        entry = tmp / "node_entry.sh"
        entry.write_text(_render_node_entry(spec), encoding="utf-8")
        entry.chmod(0o555)

        (tmp / "source-manifest.json").write_bytes(manifest_bytes)
        (tmp / "job-spec.json").write_bytes(spec_bytes)
        pins = {"source_sha256": source_sha, "spec_sha256": spec_sha, "file_count": len(files)}
        (tmp / "release-sha256.json").write_text(json.dumps(pins, indent=2), encoding="utf-8")

        for path in tmp.rglob("*"):
            if path.is_file() and path.name != "node_entry.sh":
                path.chmod(0o444)
        tmp.rename(release_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    return {
        "release_dir": str(release_dir),
        "source_sha256": source_sha,
        "spec_sha256": spec_sha,
        "file_count": len(files),
    }


def build_deploy_command(spec: dict, release_dir: Path, tag: str) -> list[str]:
    return [
        FUYAO_CLI,
        "deploy",
        "-y",
        "--ignore-artifact-size",
        f"--project={spec['project']}",
        f"--experiment={spec['experiment']}",
        f"--site={spec['site']}",
        f"--queue={spec['queue']}",
        f"--volume={spec['volume']}",
        "--priority=normal",
        f"--gpu-type={spec['gpu']}",
        f"--nodes={spec['nodes']}",
        f"--gpus-per-node={spec['gpus_per_node']}",
        f"--docker-image={spec['image']}",
        "--disable-fault-tolerance",
        "--sdk=false",
        f"--label={tag}",
        "env",
        f"OSS_CONFIG_SOURCE={spec['oss_config']}",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "bash",
        str(release_dir / "node_entry.sh"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare/submit PixelFixer Fuyao Stage 1 release")
    parser.add_argument(
        "--config-stage1a",
        default="configs/drive/pixfixer_s_stage1a_416x240_1x8a100.yaml",
    )
    parser.add_argument(
        "--config-stage1b",
        default="configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml",
    )
    parser.add_argument("--stage1a-steps", type=int, default=25000)
    parser.add_argument(
        "--only-stage1b",
        action="store_true",
        help="Skip Phase 1A and run Phase 1B directly from --pretrained checkpoint",
    )
    parser.add_argument(
        "--pretrained",
        default=None,
        help="Explicit pretrained checkpoint path for --only-stage1b",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Persistent shared NAS output root (defaults to /workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/<tag>)",
    )
    parser.add_argument("--tag", default=None)
    parser.add_argument("--site", default="fuyao_b1_prod2")
    parser.add_argument("--queue", default="adc-sim")
    parser.add_argument("--project", default="adc-sim")
    parser.add_argument("--experiment", default="sim3dgs-sim")
    parser.add_argument("--volume", default="adc-sim")
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--oss-config", default=DEFAULT_OSS_CONFIG)
    parser.add_argument("--gt5-render-src", default=DEFAULT_GT5_RENDER_SRC)
    parser.add_argument("--gt5-gt-src", default=DEFAULT_GT5_GT_SRC)
    parser.add_argument("--stage-release", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()

    if args.only_stage1b:
        if not args.pretrained:
            raise SystemExit("--only-stage1b requires --pretrained <checkpoint_path>")
        if not Path(args.pretrained).is_file():
            raise SystemExit(f"Pretrained checkpoint not found: {args.pretrained}")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_prefix = "pixfixer-s-stage1b" if args.only_stage1b else "pixfixer-s-stage1"
    tag = args.tag or f"{default_prefix}-{ts}"
    out_root = args.output_root or f"/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/{tag}"
    spec = {
        "schema": "pixelfixer-fuyao-stage1-v3",
        "tag": tag,
        "only_stage1b": bool(args.only_stage1b),
        "pretrained": args.pretrained,
        "config_stage1a": None if args.only_stage1b else args.config_stage1a,
        "config_stage1b": args.config_stage1b,
        "stage1a_steps": args.stage1a_steps,
        "output_root": out_root,
        "site": args.site,
        "queue": args.queue,
        "project": args.project,
        "experiment": args.experiment,
        "volume": args.volume,
        "gpu": args.gpu,
        "nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "image": args.image,
        "oss_config": args.oss_config,
        "gt5_render_src": args.gt5_render_src,
        "gt5_gt_src": args.gt5_gt_src,
    }
    release_dir = RELEASES / tag / "source"
    receipt = {
        "tag": tag,
        "dry_run": not args.submit,
        "release_dir": str(release_dir),
        "output_root": out_root,
    }
    if args.stage_release:
        receipt.update(stage_immutable_release(ROOT, release_dir, spec))
    cmd = build_deploy_command(spec, release_dir, tag)
    receipt["command"] = " ".join(shlex.quote(c) for c in cmd)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))

    if args.submit:
        if not args.stage_release:
            raise SystemExit("Refusing --submit without --stage-release")
        # Submit from an empty temp dir so Fuyao does not upload workspace artifacts;
        # all frozen code lives in release_dir on shared storage.
        with tempfile.TemporaryDirectory(prefix="fuyao-submit-") as empty_cwd:
            proc = subprocess.run(cmd, cwd=empty_cwd, capture_output=True, text=True)
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr)
        (release_dir.parent / "submission.log").write_text(
            f"returncode={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
