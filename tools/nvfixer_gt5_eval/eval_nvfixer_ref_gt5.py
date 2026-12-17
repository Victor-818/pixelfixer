#!/usr/bin/env python3
"""Evaluate ref-guided NVFixer (ckpt_finetuned_700k) on frozen 4,235-frame GT5.

Leak-free reference selection (matching NVFixer's find_nearest_ref_image):
  - For each (scene, camera), candidate reference frames are ONLY the legal p04
    sparse training views present in the 121-frame GT5 window (strictly excluding
    the target frame itself so ref_img != gt_img for all 4,235 frames).
  - Selects the candidate with minimum |ts(frame) - ts(ref)|.

Also renders 5 2x2 comparison MP4s (Raw p04 | NVFixer-700k-Ref | PixelFixer-S | GT)
and 10 f060 4-panel PNGs (LQ | Ref | NVFixer-700k-Ref | GT).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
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

VIDEO_CLIPS = [
    ("01_c-99532367_cam0", "c-99532367-8cc7-3002-8f31-5bf1004dca26", "cam0"),
    ("02_c-a6cb8c61_cam0", "c-a6cb8c61-b01e-3952-b04e-68becc0202d0", "cam0"),
    ("03_c-a6c5b153_cam0", "c-a6c5b153-ef9d-309d-b58e-5831c5ed4d8f", "cam0"),
    ("04_c-a867b625_cam0", "c-a867b625-5b79-38ae-bde5-9c21dde43925", "cam0"),
    ("05_c-a871ff62_cam3", "c-a871ff62-eb20-3631-bca9-a103cde1696f", "cam3"),
]


def discover_gt5_pairs_with_legal_refs(
    render_root: str | Path,
    gt_root: str | Path,
    train_ts_json: str | Path,
    *,
    gt5_path: str | Path = DEFAULT_GT5_PATH,
) -> tuple[list[str], list[dict]]:
    rroot = Path(render_root)
    groot = Path(gt_root)
    train_meta = json.loads(Path(train_ts_json).read_text(encoding="utf-8"))
    scenes = load_scene_list(gt5_path)
    pairs: list[dict] = []
    delta_list: list[float] = []

    for scene_idx, sid in enumerate(scenes):
        for cam_idx, cam in enumerate(CAMERAS):
            r_dir = rroot / sid / cam
            g_dir = groot / sid / cam
            r_files = sorted(p for p in r_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            g_files = sorted(p for p in g_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            assert len(r_files) == len(g_files) == 121

            train_ts_set = set(int(t) for t in train_meta[sid]["cam_train_ts"][cam])
            # Anchor candidates present in this 121-frame window
            anchors: list[tuple[int, int, Path]] = []
            for f_idx, gf in enumerate(g_files):
                ts = int(gf.stem)
                if ts in train_ts_set:
                    anchors.append((f_idx, ts, gf))
            assert len(anchors) >= 2, f"Expected >=2 p04 training anchors in window for {sid}/{cam}, got {len(anchors)}"

            for f_idx, (rf, gf) in enumerate(zip(r_files, g_files)):
                ts = int(gf.stem)
                # Strictly exclude current frame itself (zero GT leakage)
                cands = [(abs(ts - a_ts), a_idx, a_path) for (a_idx, a_ts, a_path) in anchors if a_idx != f_idx]
                cands.sort(key=lambda x: x[0])
                dt_ns, ref_idx, ref_path = cands[0]
                assert str(ref_path) != str(gf), "Ref leak detected!"
                delta_list.append(dt_ns / 1e9)
                pairs.append(
                    {
                        "scene_idx": scene_idx,
                        "cam_idx": cam_idx,
                        "frame_idx": f_idx,
                        "ref_frame_idx": ref_idx,
                        "ref_dt_s": dt_ns / 1e9,
                        "scene_id": sid,
                        "camera": cam,
                        "render": str(rf),
                        "gt": str(gf),
                        "ref": str(ref_path),
                    }
                )
    print(
        f"[nvfixer_ref] Built {len(pairs)} leak-free pairs | mean |dt_ref|={np.mean(delta_list):.2f}s "
        f"(median={np.median(delta_list):.2f}s, max={np.max(delta_list):.2f}s)",
        flush=True,
    )
    return scenes, pairs


def _aggregate_hierarchical(scenes, cameras, psnr_sum, ssim_sum, lpips_sum, counts) -> dict:
    per_scene = {}
    scene_psnrs, scene_ssims, scene_lpipss = [], [], []
    total_valid = 0
    for s_i, sid in enumerate(scenes):
        cam_dict = {}
        cam_psnrs, cam_ssims, cam_lpipss = [], [], []
        for c_i, cam in enumerate(cameras):
            n = int(counts[s_i, c_i])
            total_valid += n
            p = float(psnr_sum[s_i, c_i] / n)
            s = float(ssim_sum[s_i, c_i] / n)
            l = float(lpips_sum[s_i, c_i] / n)
            cam_psnrs.append(p)
            cam_ssims.append(s)
            cam_lpipss.append(l)
            cam_dict[cam] = {"frames": n, "psnr": p, "ssim": s, "lpips": l}
        sp, ss, sl = float(np.mean(cam_psnrs)), float(np.mean(cam_ssims)), float(np.mean(cam_lpipss))
        scene_psnrs.append(sp)
        scene_ssims.append(ss)
        scene_lpipss.append(sl)
        per_scene[sid] = {"psnr": sp, "ssim": ss, "lpips": sl, "cameras": cam_dict}

    mean_psnr, mean_ssim, mean_lpips = float(np.mean(scene_psnrs)), float(np.mean(scene_ssims)), float(np.mean(scene_lpipss))
    raw = DRIVEFIXER_GT5_BASELINES["raw_p04_render"]
    v2 = DRIVEFIXER_GT5_BASELINES["drivefixer_v2_legacy_s4500"]
    return {
        "valid_pairs": total_valid,
        "psnr": mean_psnr,
        "ssim": mean_ssim,
        "lpips": mean_lpips,
        "delta_vs_raw_p04": {
            "psnr": mean_psnr - raw["psnr"],
            "ssim": mean_ssim - raw["ssim"],
            "lpips": mean_lpips - raw["lpips"],
        },
        "delta_vs_drivefixer_s4500": {
            "psnr": mean_psnr - v2["psnr"],
            "ssim": mean_ssim - v2["ssim"],
            "lpips": mean_lpips - v2["lpips"],
        },
        "per_scene": per_scene,
    }


def frame_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-10 else 10.0 * math.log10((255.0 ** 2) / mse)


def stamp(img_bgr: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    out = img_bgr.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.rectangle(out, (8, 8), (8 + tw + 16, 8 + th + 14), (0, 0, 0), -1)
    cv2.putText(out, text, (16, 8 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return out


def read_pixelfixer_frames(quad_mp4: Path, h: int, w: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(quad_mp4))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(np.ascontiguousarray(frame[0:h, w : 2 * w]))
    cap.release()
    return frames


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-root", required=True)
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--train-ts-json", required=True)
    parser.add_argument("--pf-videos-dir", required=True)
    parser.add_argument("--gt5-path", default=str(REPO_ROOT / DEFAULT_GT5_PATH))
    parser.add_argument("--lpips-weights-dir", default=DEFAULT_LPIPS_WEIGHTS_DIR)
    parser.add_argument(
        "--ckpt-dir",
        default="/workspace/group_share/adc-sim/users/cloudsim/nvfixer/ckpt_finetuned/checkpoints_epoch_0700_step_700000",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    sample_dir = out_dir / "samples"
    video_dir = out_dir / "videos"
    sample_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    scenes, all_pairs = discover_gt5_pairs_with_legal_refs(
        args.render_root, args.gt_root, args.train_ts_json, gt5_path=args.gt5_path
    )
    lpips_model = OfflineAlexLPIPS(args.lpips_weights_dir).to(device)

    fixer = NvFixerFixer(
        {
            "nvfixer_ckpt": args.ckpt_dir,
            "use_reference_image": True,
            "seed": args.seed,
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

    video_targets = {(sid, cam): tag for tag, sid, cam in VIDEO_CLIPS}
    saved_vid_preds: dict[tuple[str, str], dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {
        k: {} for k in video_targets
    }

    psnr_sum = np.zeros((len(scenes), len(CAMERAS)), dtype=np.float64)
    ssim_sum = np.zeros((len(scenes), len(CAMERAS)), dtype=np.float64)
    lpips_sum = np.zeros((len(scenes), len(CAMERAS)), dtype=np.float64)
    counts = np.zeros((len(scenes), len(CAMERAS)), dtype=np.int64)

    cv2.setNumThreads(1)
    io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nvf-ref-io")
    score_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nvf-ref-score")

    def _load_triple(item: dict):
        lq_bgr = cv2.imread(item["render"], cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(item["gt"], cv2.IMREAD_COLOR)
        ref_bgr = cv2.imread(item["ref"], cv2.IMREAD_COLOR)
        if lq_bgr is None or gt_bgr is None or ref_bgr is None:
            raise OSError(f"Failed to read triple for {item['render']}")
        return (
            item,
            cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB),
        )

    done = 0
    t_infer = time.perf_counter()
    try:
        for cam in CAMERAS:
            cam_items = by_cam.get(cam, [])
            for start in range(0, len(cam_items), args.batch_size):
                chunk = cam_items[start : start + args.batch_size]
                loaded = list(io_pool.map(_load_triple, chunk))
                in_h, in_w = loaded[0][1].shape[:2]

                lq_b = (
                    torch.from_numpy(np.stack([x[1] for x in loaded], axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32, non_blocking=True)
                    .div_(255.0)
                )
                ref_b = (
                    torch.from_numpy(np.stack([x[3] for x in loaded], axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32, non_blocking=True)
                    .div_(255.0)
                )
                lq_rs = nnf.interpolate(lq_b, size=(target_h, target_w), mode="bicubic", align_corners=False)
                ref_rs = nnf.interpolate(ref_b, size=(target_h, target_w), mode="bicubic", align_corners=False)
                lq_norm = ((lq_rs - 0.5) / 0.5).to(dtype=dtype)
                ref_norm = ((ref_rs - 0.5) / 0.5).to(dtype=dtype)

                with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=dtype, enabled=(device.type == "cuda")
                ):
                    out = model(lq_norm, ref=ref_norm, ref_mask=None, car_mask=None)

                out_01 = out.float().mul(0.5).add(0.5)
                out_native = nnf.interpolate(out_01, size=(in_h, in_w), mode="bicubic", align_corners=False)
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

                for idx, (item, lq_rgb, gt_rgb, ref_rgb) in enumerate(loaded):
                    if item["frame_idx"] == 60 and item["camera"] in ("cam0", "cam3"):
                        panel = np.concatenate([lq_rgb, ref_rgb, preds_eval[idx], gt_rgb], axis=1)
                        out_png = sample_dir / f"{item['scene_id']}_{item['camera']}_f060_lq_ref_pred_gt.png"
                        cv2.imwrite(str(out_png), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
                    vk = (item["scene_id"], item["camera"])
                    if vk in saved_vid_preds:
                        saved_vid_preds[vk][item["frame_idx"]] = (
                            cv2.cvtColor(lq_rgb, cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(preds_eval[idx], cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR),
                            item["ref_frame_idx"],
                        )

                lpips_vals = lpips_model.score_uint8_batch(preds_eval, gts_eval, device)
                psnr_ssim_vals = list(
                    score_pool.map(lambda pair: paired_psnr_ssim(pair[0], pair[1]), zip(preds_eval, gts_eval))
                )
                for (item, _, _, _), m, lp in zip(loaded, psnr_ssim_vals, lpips_vals):
                    s_i, c_i = item["scene_idx"], item["cam_idx"]
                    if m["psnr"] is not None:
                        psnr_sum[s_i, c_i] += float(m["psnr"])
                        ssim_sum[s_i, c_i] += float(m["ssim"])
                        lpips_sum[s_i, c_i] += float(lp)
                        counts[s_i, c_i] += 1

                done += len(loaded)
                if done % 500 < args.batch_size or done == len(all_pairs):
                    dt = max(1e-3, time.perf_counter() - t_infer)
                    print(f"[nvfixer_ref] {done}/{len(all_pairs)} frames ({done / dt:.1f} fps)", flush=True)
    finally:
        io_pool.shutdown(wait=True)
        score_pool.shutdown(wait=True)

    elapsed_s = time.perf_counter() - t0
    result = _aggregate_hierarchical(scenes, CAMERAS, psnr_sum, ssim_sum, lpips_sum, counts)
    result["name"] = "nvfixer_ckpt_finetuned_700k_p04ref"
    result["ckpt_dir"] = args.ckpt_dir
    result["ref_policy"] = "nearest_legal_p04_train_frame_excluding_self"
    result["infer_hw"] = [target_h, target_w]
    result["elapsed_s"] = round(elapsed_s, 2)
    result["drivefixer_baselines"] = DRIVEFIXER_GT5_BASELINES
    (out_dir / "gt5_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    dr, dv = result["delta_vs_raw_p04"], result["delta_vs_drivefixer_s4500"]
    print(
        f"[nvfixer_ref] DONE ({result['valid_pairs']} pairs, {elapsed_s:.1f}s): "
        f"PSNR={result['psnr']:.4f} ({dr['psnr']:+.4f} raw, {dv['psnr']:+.4f} v2) | "
        f"SSIM={result['ssim']:.4f} ({dr['ssim']:+.4f} raw, {dv['ssim']:+.4f} v2) | "
        f"LPIPS={result['lpips']:.4f} ({dr['lpips']:+.4f} raw, {dv['lpips']:+.4f} v2)",
        flush=True,
    )

    # Encode 5 2x2 videos (Raw p04 | NVFixer-700k-Ref | PixelFixer-S | GT)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    pf_dir = Path(args.pf_videos_dir)
    for tag, sid, cam in VIDEO_CLIPS:
        fdict = saved_vid_preds[(sid, cam)]
        if len(fdict) != 121:
            continue
        h, w = fdict[0][0].shape[:2]
        pf_mp4 = pf_dir / f"{tag}_quad.mp4"
        pf_frames = read_pixelfixer_frames(pf_mp4, h, w) if pf_mp4.is_file() else []
        use_pf = len(pf_frames) == 121
        mp4_path = video_dir / f"{tag}_nvfixer700k_ref_vs_pixelfixer.mp4"
        cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{w * 2}x{h * 2}", "-r", "15",
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-preset", "fast", "-movflags", "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for fidx in range(121):
            rb, pb, gb, ridx = fdict[fidx]
            pr = frame_psnr(rb, gb)
            pn = frame_psnr(pb, gb)
            tl = stamp(rb, f"Raw 3DGS p04 | {pr:.2f} dB", (180, 220, 255))
            tr = stamp(pb, f"NVFixer 700k (Ref f{ridx:03d}) | {pn:.2f} dB", (255, 210, 130))
            bl = pf_frames[fidx] if use_pf else stamp(rb, "PixelFixer N/A")
            br = stamp(gb, f"Ground Truth | {sid[:10]} {cam} f{fidx:03d}/120", (255, 255, 255))
            quad = np.concatenate([np.concatenate([tl, tr], axis=1), np.concatenate([bl, br], axis=1)], axis=0)
            quad[h - 1 : h + 1, :] = 255
            quad[:, w - 1 : w + 1] = 255
            assert proc.stdin is not None
            proc.stdin.write(quad.tobytes())
        assert proc.stdin is not None
        proc.stdin.close()
        assert proc.wait() == 0
        print(f"[nvfixer_ref] Video OK: {mp4_path.name}", flush=True)


if __name__ == "__main__":
    main()
