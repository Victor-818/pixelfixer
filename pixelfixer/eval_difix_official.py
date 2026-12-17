"""Run the unmodified official ArtiFixer 753543c masked DiFix scorer on saved final predictions.

CLI:
  python -m pixelfixer.eval_difix_official --phase1b-dir <dir> --out-dir <dir> [--step 25000]

Reads saved final predictions from
  <phase1b-dir>/difix_eval/step_{step:08d}/<scene>/frames/batch_0000/{pred,rendered}/<id:05d>.png
and scores the 4,463 available-mask frames of the 4,482-frame official DiFix test set
using the untouched official MetricSuite (masked_lpips_backend='torchmetrics',
standard LPIPS normalization, mask threshold >= 1, 960x540 images_4 GT), mirroring
H3fixer/scripts/score_h3_difix_mask_subset.py. The 19 missing-mask frames are excluded
and disclosed in summary.json / metrics YAML metadata.

The official tree is imported read-only; its git revision is verified to be
753543c2b39090c54517b8ed59f7f7c72fffbd6d.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

from .eval_difix import (
    BATCH_DIRNAME,
    DEFAULT_DL3DV_DIR,
    DEFAULT_RECON_RESULTS_DIR,
    DEFAULT_REMAP_PATH,
    DEFAULT_SCENE_LIST,
    DEFAULT_TRAIN_IDS_DIR,
    DEFAULT_VISIBILITY_MASKS_DIR,
    build_difix_items,
)

DIFIX_REVISION = "753543c2b39090c54517b8ed59f7f7c72fffbd6d"
DEFAULT_OFFICIAL_TREE = Path("/workspace/liz78@xiaopeng.com/project/ArtiFixer_difix_753543c")
REQUIRED_DEPENDENCIES = [
    "torch",
    "torchvision",
    "torchmetrics",
    "torch_fidelity",
    "imageio_ffmpeg",
    "yaml",
    "h5py",
    "PIL",
    "numpy",
]


def _verify_official_revision(official_root: Path) -> str:
    git_dir = official_root / ".git"
    if not (official_root / "model_eval" / "metrics_utils.py").is_file():
        raise FileNotFoundError(f"Official ArtiFixer scorer not found under {official_root}")
    revision = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(official_root),
            check=True,
            capture_output=True,
            text=True,
        )
        revision = proc.stdout.strip()
    except Exception:
        if git_dir.exists():
            head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
            if len(head) == 40:
                revision = head
            elif head.startswith("ref:"):
                ref = head.split(":", 1)[1].strip()
                ref_file = git_dir / ref
                if ref_file.is_file():
                    revision = ref_file.read_text(encoding="utf-8").strip()
                elif (git_dir / "packed-refs").is_file():
                    for line in (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines():
                        parts = line.split()
                        if len(parts) == 2 and parts[1] == ref:
                            revision = parts[0]
                            break
    if revision != DIFIX_REVISION:
        raise ValueError(
            f"Official ArtiFixer tree {official_root} is at {revision!r}; expected {DIFIX_REVISION}"
        )
    return revision


def _check_dependencies() -> None:
    missing = [name for name in REQUIRED_DEPENDENCIES if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(
            "Missing official DiFix scorer dependencies: "
            + ", ".join(missing)
            + ". Install them on the training/eval node (e.g. pip install torchmetrics "
            "torch-fidelity imageio-ffmpeg pyyaml h5py) before running eval_difix_official."
        )


def _load_saved_items(pred_step_dir: Path, *, rebuild: bool) -> tuple[list[dict], dict]:
    items_json = pred_step_dir / "items.json"
    if items_json.is_file() and not rebuild:
        payload = json.loads(items_json.read_text(encoding="utf-8"))
        items = payload["items"]
        meta = payload["meta"]
        # Restore scene_idx ordering used by build_difix_items
        scene_to_idx = {scene: i for i, scene in enumerate(meta["scenes"])}
        for item in items:
            item.setdefault("scene_idx", scene_to_idx[item["scene"]])
        return items, meta
    return build_difix_items(
        scene_list=DEFAULT_SCENE_LIST,
        remap_path=DEFAULT_REMAP_PATH,
        train_ids_dir=DEFAULT_TRAIN_IDS_DIR,
        visibility_masks_dir=DEFAULT_VISIBILITY_MASKS_DIR,
        recon_results_dir=DEFAULT_RECON_RESULTS_DIR,
        dl3dv_dir=DEFAULT_DL3DV_DIR,
    )


def _validate_prediction_layout(
    pred_step_dir: Path, items: list[dict], meta: dict
) -> None:
    scenes = list(meta.get("scenes", []))
    if len(scenes) != 27:
        raise ValueError(f"Expected 27 DiFix test scenes, got {len(scenes)}")
    if int(meta.get("test_frames_total", -1)) != 4482:
        raise ValueError(
            f"Expected 4,482 official test frames, got {meta.get('test_frames_total')}"
        )
    if len(items) != 4463:
        raise ValueError(f"Expected 4,463 available-mask frames, got {len(items)}")
    if int(meta.get("excluded_pairs", -1)) != 19:
        raise ValueError(f"Expected 19 missing-mask exclusions, got {meta.get('excluded_pairs')}")
    missing = []
    for item in items:
        base = pred_step_dir / item["scene"] / "frames" / BATCH_DIRNAME
        frame_name = f"{int(item['frame_idx']):05d}.png"
        for label in ("pred", "rendered"):
            path = base / label / frame_name
            if not path.is_file() or path.stat().st_size <= 0:
                missing.append(str(path))
        if not Path(item["mask_path"]).is_file():
            missing.append(str(item["mask_path"]))
    if missing:
        raise FileNotFoundError(
            f"Missing or empty prediction/render/mask files ({len(missing)}): {missing[:5]}"
        )


def run_official_scoring(
    phase1b_dir: str | Path,
    out_dir: str | Path,
    *,
    step: int = 25000,
    official_tree: str | Path = DEFAULT_OFFICIAL_TREE,
    dl3dv_dir: str | Path = DEFAULT_DL3DV_DIR,
    rebuild_items: bool = False,
) -> dict:
    phase1b_dir = Path(phase1b_dir)
    out_dir = Path(out_dir)
    official_root = Path(official_tree)

    pred_step_dir = phase1b_dir / "difix_eval" / f"step_{int(step):08d}"
    if not pred_step_dir.is_dir():
        available = sorted(
            p.name for p in (phase1b_dir / "difix_eval").glob("step_*") if p.is_dir()
        )
        raise FileNotFoundError(
            f"Saved prediction directory not found: {pred_step_dir}. Available: {available}"
        )

    _check_dependencies()
    revision = _verify_official_revision(official_root)

    items, meta = _load_saved_items(pred_step_dir, rebuild=rebuild_items)
    _validate_prediction_layout(pred_step_dir, items, meta)

    sys.path.insert(0, str(official_root.resolve()))
    import torch

    from model_eval import compute_metrics_dl3dv as official

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[eval_difix_official] device={device} revision={revision} step={step} "
        f"frames={len(items)} scenes={len(meta['scenes'])}",
        flush=True,
    )

    suite = official.MetricSuite(
        device,
        use_masks=True,
        masked_lpips_backend="torchmetrics",
        lpips_protocol="standard",
    )

    scene_items: dict[str, list[dict]] = {scene: [] for scene in meta["scenes"]}
    for item in items:
        scene_items[item["scene"]].append(item)

    t0 = time.perf_counter()
    done = 0
    with torch.inference_mode():
        for scene in meta["scenes"]:
            scene_list = scene_items[scene]
            if not scene_list:
                raise ValueError(f"Scene {scene} has no available-mask frames")
            relpaths = sorted({item["gt_relpath"] for item in scene_list})
            gt_bytes = official.load_dl3dv_scene_zip_bytes(
                Path(dl3dv_dir), scene_list[0]["subdir"], scene, relpaths
            )
            frame_base = pred_step_dir / scene / "frames" / BATCH_DIRNAME
            for item in scene_list:
                frame_name = f"{int(item['frame_idx']):05d}.png"
                gt = official.load_image_as_tensor(gt_bytes[item["gt_relpath"]], device)
                pred = official.load_image_as_tensor(frame_base / "pred" / frame_name, device)
                rendered = official.load_image_as_tensor(
                    frame_base / "rendered" / frame_name, device
                )
                if pred.shape != gt.shape or rendered.shape != gt.shape:
                    raise ValueError(
                        f"Shape mismatch at {scene}/{frame_name}: "
                        f"pred={tuple(pred.shape)} rendered={tuple(rendered.shape)} "
                        f"gt={tuple(gt.shape)}"
                    )
                mask = official.load_visibility_mask(
                    Path(item["mask_path"]), (gt.shape[3], gt.shape[2]), device, threshold=1
                )
                suite.update_masked(scene, pred, rendered, gt, mask)
                done += 1
            suite.ours_masked.print_scene_summary(scene, prefix="(masked) ")
            suite.gut_masked.print_scene_summary(scene, prefix="3D-GUT (masked) ")
            print(
                f"[eval_difix_official] scene {scene[:8]} done | total {done}/{len(items)} | "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    if done != len(items):
        raise ValueError(f"Processed {done} frames, expected {len(items)}")

    ours_fid = suite.ours_fid_masked.compute()
    gut_fid = suite.gut_fid_masked.compute()
    protocol = {
        **suite.protocol,
        "masked_lpips_backend": suite.masked_lpips_backend,
        "lpips_backbone": "alex",
        "lpips_input_range": [-1, 1],
    }
    metrics_dir = out_dir / "metrics_standard"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ours_yaml = metrics_dir / "metrics_masked_available_masks_subset.yaml"
    gut_yaml = metrics_dir / "metrics_3dgut_masked_available_masks_subset.yaml"
    ours_json = metrics_dir / "metrics_masked_available_masks_subset.json"
    gut_json = metrics_dir / "metrics_3dgut_masked_available_masks_subset.json"
    suite.ours_masked.save_to_yaml(ours_yaml, protocol=protocol, fid=ours_fid)
    suite.gut_masked.save_to_yaml(gut_yaml, protocol=protocol, fid=gut_fid)

    ours_results = suite.ours_masked.to_results_dict(include_per_frame=False)
    ours_results["protocol"] = protocol
    ours_results["summary"]["fid"] = ours_fid
    gut_results = suite.gut_masked.to_results_dict(include_per_frame=False)
    gut_results["protocol"] = protocol
    gut_results["summary"]["fid"] = gut_fid
    ours_json.write_text(json.dumps(ours_results, indent=2), encoding="utf-8")
    gut_json.write_text(json.dumps(gut_results, indent=2), encoding="utf-8")

    summary = {
        "protocol_name": "official_difix_masked_available_mask_subset",
        "complete_official_benchmark": False,
        "official_revision": revision,
        "official_tree": str(official_root),
        "phase1b_dir": str(phase1b_dir),
        "prediction_step_dir": str(pred_step_dir),
        "step": int(step),
        "valid_pairs": done,
        "test_frames_total": int(meta["test_frames_total"]),
        "excluded_pairs": int(meta["test_frames_total"]) - done,
        "excluded_reason": "missing_visibility_mask",
        "num_scenes": len(meta["scenes"]),
        "metric_scope": "masked_only_on_available_mask_subset",
        "protocol": protocol,
        "summary": dict(ours_results["summary"]),
        "ours_masked": ours_results,
        "baseline_3dgut_masked": gut_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[eval_difix_official] DONE | {done}/{meta['test_frames_total']} pairs "
        f"({summary['excluded_pairs']} missing-mask excluded) | "
        f"PSNR {ours_results['summary'].get('psnr', float('nan')):.4f} dB | "
        f"SSIM {ours_results['summary'].get('ssim', float('nan')):.4f} | "
        f"LPIPS {ours_results['summary'].get('lpips', float('nan')):.4f} | "
        f"FID {ours_fid:.4f} | out={out_dir}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase1b-dir",
        type=Path,
        required=True,
        help="Phase 1B output dir containing difix_eval/step_XXXX/",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for YAML/JSON results")
    parser.add_argument(
        "--step",
        type=int,
        default=25000,
        help="Saved prediction step directory (default 25000; e.g. 5000 for Stage A)",
    )
    parser.add_argument(
        "--official-tree",
        type=Path,
        default=DEFAULT_OFFICIAL_TREE,
        help="Pinned ArtiFixer 753543c checkout (read-only)",
    )
    parser.add_argument("--dl3dv-dir", type=Path, default=DEFAULT_DL3DV_DIR)
    parser.add_argument(
        "--rebuild-items",
        action="store_true",
        help="Rebuild item list from assets instead of reading saved items.json",
    )
    args = parser.parse_args(argv)
    try:
        run_official_scoring(
            args.phase1b_dir,
            args.out_dir,
            step=args.step,
            official_tree=args.official_tree,
            dl3dv_dir=args.dl3dv_dir,
            rebuild_items=args.rebuild_items,
        )
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
