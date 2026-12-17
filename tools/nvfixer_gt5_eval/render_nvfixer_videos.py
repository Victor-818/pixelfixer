#!/usr/bin/env python3
"""Render 5 side-by-side 2x2 GT5 comparison videos including NVFixer (ckpt_gram, no-ref):
  Top-Left:     Raw 3DGS p04
  Top-Right:    NVFixer ckpt_gram (751M, 1-step, no-ref)
  Bottom-Left:  PixelFixer-S (Ours, 31.6M, 10-step) [from rendered gt5_compare_videos_20261216]
  Bottom-Right: Ground Truth
"""

from __future__ import annotations

import argparse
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

CLIPS = [
    ("01_c-99532367_cam0", "c-99532367-8cc7-3002-8f31-5bf1004dca26", "cam0"),
    ("02_c-a6cb8c61_cam0", "c-a6cb8c61-b01e-3952-b04e-68becc0202d0", "cam0"),
    ("03_c-a6c5b153_cam0", "c-a6c5b153-ef9d-309d-b58e-5831c5ed4d8f", "cam0"),
    ("04_c-a867b625_cam0", "c-a867b625-5b79-38ae-bde5-9c21dde43925", "cam0"),
    ("05_c-a871ff62_cam3", "c-a871ff62-eb20-3631-bca9-a103cde1696f", "cam3"),
]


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
    """Extract PixelFixer-S top-right quadrant (already labeled) from existing 2x2 quad mp4."""
    cap = cv2.VideoCapture(str(quad_mp4))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Top-right panel is rows [0:h], cols [w:2*w]
        frames.append(np.ascontiguousarray(frame[0:h, w : 2 * w]))
    cap.release()
    return frames


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-root", required=True)
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--pf-videos-dir", required=True)
    parser.add_argument("--ckpt-dir", default="/workspace/group_share/adc-sim/users/cloudsim/nvfixer/ckpt_gram")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    render_root = Path(args.render_root)
    gt_root = Path(args.gt_root)
    pf_dir = Path(args.pf_videos_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    fixer = NvFixerFixer(
        {
            "nvfixer_ckpt": args.ckpt_dir,
            "use_reference_image": False,
            "seed": 42,
            "compile_pipeline": False,
        }
    )
    model = fixer.model
    model.set_eval()
    target_h, target_w = int(fixer.default_height), int(fixer.default_width)
    dtype = fixer.dtype

    for tag, sid, cam in CLIPS:
        t0 = time.perf_counter()
        r_files = sorted((render_root / sid / cam).glob("*.png"))
        g_files = sorted((gt_root / sid / cam).glob("*.png"))
        assert len(r_files) == len(g_files) == 121

        first_img = cv2.imread(str(g_files[0]), cv2.IMREAD_COLOR)
        h, w = first_img.shape[:2]
        pf_mp4 = pf_dir / f"{tag}_quad.mp4"
        pf_frames = read_pixelfixer_frames(pf_mp4, h, w) if pf_mp4.is_file() else []
        use_pf = len(pf_frames) == len(r_files)

        out_w, out_h = w * 2, h * 2
        mp4_path = out_dir / f"{tag}_nvfixer_vs_pixelfixer.mp4"
        cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", "15",
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-preset", "fast", "-movflags", "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        raw_psnrs, nvf_psnrs = [], []
        for start in range(0, len(r_files), args.batch_size):
            end = min(start + args.batch_size, len(r_files))
            raw_bgrs, gt_bgrs, rgb_list = [], [], []
            for i in range(start, end):
                rb = cv2.imread(str(r_files[i]), cv2.IMREAD_COLOR)
                gb = cv2.imread(str(g_files[i]), cv2.IMREAD_COLOR)
                raw_bgrs.append(rb)
                gt_bgrs.append(gb)
                rgb_list.append(cv2.cvtColor(rb, cv2.COLOR_BGR2RGB))

            lq_batch = (
                torch.from_numpy(np.stack(rgb_list, axis=0))
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32, non_blocking=True)
                .div_(255.0)
            )
            lq_resized = nnf.interpolate(
                lq_batch, size=(target_h, target_w), mode="bicubic", align_corners=False
            )
            lq_norm = ((lq_resized - 0.5) / 0.5).to(dtype=dtype)

            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=dtype, enabled=(device.type == "cuda")
            ):
                out = model(lq_norm)

            out_01 = out.float().mul(0.5).add(0.5)
            out_native = nnf.interpolate(
                out_01, size=(h, w), mode="bicubic", align_corners=False
            )
            preds_rgb = (
                out_native.clamp(0.0, 1.0)
                .mul(255.0)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )

            for j in range(len(raw_bgrs)):
                fidx = start + j
                nvf_bgr = cv2.cvtColor(preds_rgb[j], cv2.COLOR_RGB2BGR)
                rb, gb = raw_bgrs[j], gt_bgrs[j]
                pr = frame_psnr(rb, gb)
                pn = frame_psnr(nvf_bgr, gb)
                raw_psnrs.append(pr)
                nvf_psnrs.append(pn)

                tl = stamp(rb, f"Raw 3DGS p04 | {pr:.2f} dB", (180, 220, 255))
                tr = stamp(nvf_bgr, f"NVFixer ckpt_gram (751M, 1s) | {pn:.2f} dB", (255, 220, 140))
                bl = pf_frames[fidx] if use_pf else stamp(rb, "PixelFixer N/A")
                br = stamp(gb, f"Ground Truth | {sid[:10]} {cam} f{fidx:03d}/120", (255, 255, 255))

                top = np.concatenate([tl, tr], axis=1)
                bot = np.concatenate([bl, br], axis=1)
                quad = np.concatenate([top, bot], axis=0)
                quad[h - 1 : h + 1, :] = 255
                quad[:, w - 1 : w + 1] = 255
                assert proc.stdin is not None
                proc.stdin.write(quad.tobytes())

        assert proc.stdin is not None
        proc.stdin.close()
        rc = proc.wait()
        assert rc == 0, f"ffmpeg failed with {rc}"
        dt = time.perf_counter() - t0
        sz = mp4_path.stat().st_size / (1 << 20)
        print(
            f"[OK] {mp4_path.name} ({sz:.1f} MB, {dt:.1f}s) | mean PSNR: Raw={np.mean(raw_psnrs):.2f} -> NVFixer={np.mean(nvf_psnrs):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
