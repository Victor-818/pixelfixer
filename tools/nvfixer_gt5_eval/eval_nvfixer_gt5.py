#!/usr/bin/env python3
"""Evaluate NVFixer checkpoints on the frozen 4,235-frame lossless GT5 benchmark.

Uses the exact same scoring protocol as DriveFixer & PixelFixer:
  - Frozen lossless GT5 render (p04) & GT pairs (5 scenes x 7 cameras x 121 frames = 4,235)
  - Exact float64 PSNR + 11x11 SSIM (pixelfixer.metrics.paired_psnr_ssim)
  - Exact offline AlexNet-LPIPS v0.1 (pixelfixer.metrics.OfflineAlexLPIPS)
  - Equal-weight hierarchical aggregation: frame -> camera -> scene
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as nnf

REPO_ROOT = Path(__file__).resolve().parents[2]
NVFIXER_PKG = Path(__file__).resolve().parent / "nvfixer_pkg"
for p in (str(REPO_ROOT), str(NVFIXER_PKG), str(NVFIXER_PKG / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fixer import NvFixerFixer  # noqa: E402
from pixelfixer.metrics import (  # noqa: E402
    DEFAULT_LPIPS_WEIGHTS_DIR,
    OfflineAlexLPIPS,
    paired_psnr_ssim,
)
from pixelfixer.splits import CAMERAS, DEFAULT_GT5_PATH, load_scene_list  # noqa: E402

DRIVEFIXER_GT5_BASELINES = {
    "raw_p04_render": {"psnr": 17.060229, "ssim": 0.587904, "lpips": 0.587852},
    "drivefixer_v2_legacy_s4500": {"psnr": 17.018914, "ssim": 0.538069, "lpips": 0.384326},
}


def discover_local_gt5_pairs(
    render_root: str | Path,
    gt_root: str | Path,
    *,
    gt5_path: str | Path = DEFAULT_GT5_PATH,
) -> tuple[list[str], list[dict]]:
    rroot = Path(render_root)
    groot = Path(gt_root)
    scenes = load_scene_list(gt5_path)
    pairs: list[dict] = []
    for scene_idx, sid in enumerate(scenes):
        for cam_idx, cam in enumerate(CAMERAS):
            r_dir = rroot / sid / cam
            g_dir = groot / sid / cam
            if not r_dir.is_dir() or not g_dir.is_dir():
                raise FileNotFoundError(f"Missing GT5 dir: {r_dir} or {g_dir}")
            r_files = sorted(p for p in r_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            g_files = sorted(p for p in g_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            if len(r_files) != len(g_files) or not r_files:
                raise ValueError(f"GT5 frame mismatch for {sid}/{cam}: {len(r_files)} vs {len(g_files)}")
            for f_idx, (rf, gf) in enumerate(zip(r_files, g_files)):
                pairs.append(
                    {
                        "scene_idx": scene_idx,
                        "cam_idx": cam_idx,
                        "frame_idx": f_idx,
                        "scene_id": sid,
                        "camera": cam,
                        "render": str(rf),
                        "gt": str(gf),
                    }
                )
    return scenes, pairs


def _aggregate_hierarchical(
    scenes: list[str],
    cameras: tuple[str, ...],
    psnr_sum: np.ndarray,
    ssim_sum: np.ndarray,
    lpips_sum: np.ndarray,
    counts: np.ndarray,
) -> dict:
    per_scene: dict[str, dict] = {}
    scene_psnrs, scene_ssims, scene_lpipss = [], [], []
    total_valid = 0
    for s_i, sid in enumerate(scenes):
        cam_dict: dict[str, dict] = {}
        cam_psnrs, cam_ssims, cam_lpipss = [], [], []
        for c_i, cam in enumerate(cameras):
            n = int(counts[s_i, c_i])
            total_valid += n
            if n > 0:
                p = float(psnr_sum[s_i, c_i] / n)
                s = float(ssim_sum[s_i, c_i] / n)
                l = float(lpips_sum[s_i, c_i] / n)
                cam_psnrs.append(p)
                cam_ssims.append(s)
                cam_lpipss.append(l)
                cam_dict[cam] = {"frames": n, "psnr": p, "ssim": s, "lpips": l}
            else:
                cam_dict[cam] = {"frames": 0, "psnr": None, "ssim": None, "lpips": None}
        sp = float(np.mean(cam_psnrs)) if cam_psnrs else None
        ss = float(np.mean(cam_ssims)) if cam_ssims else None
        sl = float(np.mean(cam_lpipss)) if cam_lpipss else None
        if sp is not None:
            scene_psnrs.append(sp)
            scene_ssims.append(ss)
            scene_lpipss.append(sl)
        per_scene[sid] = {"psnr": sp, "ssim": ss, "lpips": sl, "cameras": cam_dict}

    mean_psnr = float(np.mean(scene_psnrs)) if scene_psnrs else None
    mean_ssim = float(np.mean(scene_ssims)) if scene_ssims else None
    mean_lpips = float(np.mean(scene_lpipss)) if scene_lpipss else None
    raw = DRIVEFIXER_GT5_BASELINES["raw_p04_render"]
    v2 = DRIVEFIXER_GT5_BASELINES["drivefixer_v2_legacy_s4500"]
    return {
        "valid_pairs": total_valid,
        "psnr": mean_psnr,
        "ssim": mean_ssim,
        "lpips": mean_lpips,
        "delta_vs_raw_p04": {
            "psnr": None if mean_psnr is None else mean_psnr - raw["psnr"],
            "ssim": None if mean_ssim is None else mean_ssim - raw["ssim"],
            "lpips": None if mean_lpips is None else mean_lpips - raw["lpips"],
        },
        "delta_vs_drivefixer_s4500": {
            "psnr": None if mean_psnr is None else mean_psnr - v2["psnr"],
            "ssim": None if mean_ssim is None else mean_ssim - v2["ssim"],
            "lpips": None if mean_lpips is None else mean_lpips - v2["lpips"],
        },
        "per_scene": per_scene,
    }


@torch.no_grad()
def evaluate_one_nvfixer(
    *,
    name: str,
    ckpt_dir: str,
    use_reference_image: bool,
    scenes: list[str],
    all_pairs: list[dict],
    lpips_model: OfflineAlexLPIPS,
    device: torch.device,
    batch_size: int,
    out_dir: Path,
    seed: int = 42,
) -> dict:
    t_start = time.perf_counter()
    print(f"\n[nvfixer_gt5] === Loading {name}: {ckpt_dir} (use_ref={use_reference_image}) ===", flush=True)
    fixer = NvFixerFixer(
        {
            "nvfixer_ckpt": ckpt_dir,
            "use_reference_image": use_reference_image,
            "seed": seed,
            "compile_pipeline": False,
        }
    )
    model = fixer.model
    model.set_eval()
    target_h, target_w = int(fixer.default_height), int(fixer.default_width)
    dtype = fixer.dtype

    by_cam: dict[str, list[dict]] = {}
    for item in all_pairs:
        by_cam.setdefault(item["camera"], []).append(item)

    n_scenes = len(scenes)
    n_cams = len(CAMERAS)
    psnr_sum = np.zeros((n_scenes, n_cams), dtype=np.float64)
    ssim_sum = np.zeros((n_scenes, n_cams), dtype=np.float64)
    lpips_sum = np.zeros((n_scenes, n_cams), dtype=np.float64)
    counts = np.zeros((n_scenes, n_cams), dtype=np.int64)

    sample_dir = out_dir / name / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    cv2.setNumThreads(1)
    io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nvf-io")
    score_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nvf-score")

    def _load_pair(item: dict):
        lq_bgr = cv2.imread(item["render"], cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(item["gt"], cv2.IMREAD_COLOR)
        if lq_bgr is None or gt_bgr is None:
            raise OSError(f"Failed to read GT5 pair: {item['render']} / {item['gt']}")
        lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        return item, lq_rgb, gt_rgb

    done_frames = 0
    t_infer = time.perf_counter()
    try:
        for cam in CAMERAS:
            cam_items = by_cam.get(cam, [])
            for start in range(0, len(cam_items), batch_size):
                chunk = cam_items[start : start + batch_size]
                loaded = list(io_pool.map(_load_pair, chunk))

                # Match NvFixerFixer.fix_image_xpeng exact preprocessing:
                # float / 255 -> bicubic resize to (default_height, default_width) -> (x - 0.5) / 0.5
                in_h, in_w = loaded[0][1].shape[:2]
                lq_batch = (
                    torch.from_numpy(np.stack([x[1] for x in loaded], axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32, non_blocking=True)
                    .div_(255.0)
                )
                lq_resized = nnf.interpolate(
                    lq_batch,
                    size=(target_h, target_w),
                    mode="bicubic",
                    align_corners=False,
                )
                lq_norm = ((lq_resized - 0.5) / 0.5).to(dtype=dtype)

                with torch.inference_mode(), torch.autocast(
                    device_type="cuda",
                    dtype=dtype,
                    enabled=(device.type == "cuda"),
                ):
                    if fixer.teacher_mode:
                        out = model.teacher_sample(
                            x_src=lq_norm,
                            ref=None,
                            ref_mask=None,
                            num_steps=fixer.teacher_num_sampling_steps,
                            seed=seed,
                        )
                    elif fixer.use_reference_image:
                        out = model(lq_norm, ref=None, ref_mask=None, car_mask=None)
                    else:
                        out = model(lq_norm)

                # Match NvFixerFixer.fix_image_xpeng exact postprocessing:
                # float * 0.5 + 0.5 -> bicubic resize to (in_h, in_w) -> clamp(0,1)*255 uint8
                out_01 = out.float().mul(0.5).add(0.5)
                out_native = nnf.interpolate(
                    out_01,
                    size=(in_h, in_w),
                    mode="bicubic",
                    align_corners=False,
                )
                preds_u8 = (
                    out_native.clamp(0.0, 1.0)
                    .mul(255.0)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                preds_eval = [np.ascontiguousarray(preds_u8[i]) for i in range(len(loaded))]
                gts_eval = [x[2] for x in loaded]

                for idx, (item, lq_rgb, gt_rgb) in enumerate(loaded):
                    if item["frame_idx"] == 60 and item["camera"] in ("cam0", "cam3"):
                        panel = np.concatenate([lq_rgb, preds_eval[idx], gt_rgb], axis=1)
                        out_png = sample_dir / f"{item['scene_id']}_{item['camera']}_f060.png"
                        cv2.imwrite(str(out_png), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

                lpips_vals = lpips_model.score_uint8_batch(preds_eval, gts_eval, device)
                psnr_ssim_vals = list(
                    score_pool.map(lambda pair: paired_psnr_ssim(pair[0], pair[1]), zip(preds_eval, gts_eval))
                )

                for (item, _, _), m, lp in zip(loaded, psnr_ssim_vals, lpips_vals):
                    s_i = item["scene_idx"]
                    c_i = item["cam_idx"]
                    if m["psnr"] is not None:
                        psnr_sum[s_i, c_i] += float(m["psnr"])
                        ssim_sum[s_i, c_i] += float(m["ssim"])
                        lpips_sum[s_i, c_i] += float(lp)
                        counts[s_i, c_i] += 1

                done_frames += len(loaded)
                if done_frames % 500 < batch_size or done_frames == len(all_pairs):
                    dt = max(1e-3, time.perf_counter() - t_infer)
                    print(
                        f"[nvfixer_gt5] {name}: {done_frames}/{len(all_pairs)} frames "
                        f"({done_frames / dt:.1f} fps)",
                        flush=True,
                    )
    finally:
        io_pool.shutdown(wait=True)
        score_pool.shutdown(wait=True)

    elapsed_s = time.perf_counter() - t_start
    result = _aggregate_hierarchical(scenes, CAMERAS, psnr_sum, ssim_sum, lpips_sum, counts)
    result["name"] = name
    result["ckpt_dir"] = ckpt_dir
    result["use_reference_image"] = use_reference_image
    result["infer_hw"] = [target_h, target_w]
    result["elapsed_s"] = round(elapsed_s, 2)
    result["drivefixer_baselines"] = DRIVEFIXER_GT5_BASELINES

    (out_dir / name / "gt5_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    dr = result["delta_vs_raw_p04"]
    dv = result["delta_vs_drivefixer_s4500"]
    print(
        f"[nvfixer_gt5] DONE {name} ({result['valid_pairs']} pairs, {elapsed_s:.1f}s): "
        f"PSNR={result['psnr']:.4f} ({dr['psnr']:+.4f} raw, {dv['psnr']:+.4f} v2) | "
        f"SSIM={result['ssim']:.4f} ({dr['ssim']:+.4f} raw, {dv['ssim']:+.4f} v2) | "
        f"LPIPS={result['lpips']:.4f} ({dr['lpips']:+.4f} raw, {dv['lpips']:+.4f} v2)",
        flush=True,
    )

    del fixer, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NVFixer checkpoints on frozen GT5")
    parser.add_argument("--render-root", required=True)
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--gt5-path", default=str(REPO_ROOT / DEFAULT_GT5_PATH))
    parser.add_argument("--lpips-weights-dir", default=DEFAULT_LPIPS_WEIGHTS_DIR)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenes, all_pairs = discover_local_gt5_pairs(
        args.render_root, args.gt_root, gt5_path=args.gt5_path
    )
    if args.max_pairs > 0:
        all_pairs = all_pairs[: args.max_pairs]
    print(f"[nvfixer_gt5] Discovered {len(all_pairs)} GT5 pairs across {len(scenes)} scenes", flush=True)

    lpips_model = OfflineAlexLPIPS(args.lpips_weights_dir).to(device)

    targets = [
        (
            "nvfixer_ckpt_gram",
            "/workspace/group_share/adc-sim/users/cloudsim/nvfixer/ckpt_gram",
            False,
        ),
        (
            "nvfixer_ckpt_finetuned_700k_selfref",
            "/workspace/group_share/adc-sim/users/cloudsim/nvfixer/ckpt_finetuned/checkpoints_epoch_0700_step_700000",
            True,
        ),
    ]

    summary_all = {}
    for name, ckpt_dir, use_ref in targets:
        summary_all[name] = evaluate_one_nvfixer(
            name=name,
            ckpt_dir=ckpt_dir,
            use_reference_image=use_ref,
            scenes=scenes,
            all_pairs=all_pairs,
            lpips_model=lpips_model,
            device=device,
            batch_size=args.batch_size,
            out_dir=out_dir,
            seed=args.seed,
        )

    (out_dir / "summary_all.json").write_text(
        json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[nvfixer_gt5] === ALL EVALUATIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
