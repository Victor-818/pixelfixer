#!/usr/bin/env python3
"""Render 5 2x2 comparison MP4s on PixelFixer-S's top-winning clips vs NVFixer-700k-Ref.

Quadrants:
  Top-Left     : Raw 3DGS p04 (with per-frame PSNR)
  Top-Right    : NVFixer 700k (Legal p04 Nearest Ref, excluding self)
  Bottom-Left  : PixelFixer-S (Ours, 31.65M DiT, Pure Single-Frame No-Ref)
  Bottom-Right : Ground Truth
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as nnf

REPO_ROOT = Path(__file__).resolve().parents[2]
NVFIXER_PKG = Path(__file__).resolve().parent / "nvfixer_pkg"
for p in (str(REPO_ROOT), str(NVFIXER_PKG), str(NVFIXER_PKG / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fixer import NvFixerFixer  # noqa: E402
from pixelfixer.eval_gt5 import _load_merged_config  # noqa: E402
from pixelfixer.geometry import letterbox_image, normalize_canvas_hw, resize_image, unletterbox_rgb  # noqa: E402
from pixrestore import LightningDiT_PixelDiffusion, PixelDiffusion  # noqa: E402
from pixrestore.vision import extract_layers, load_dinov2  # noqa: E402

BEST5_CLIPS = [
    ("01_c-a871ff62_cam5", "c-a871ff62-eb20-3631-bca9-a103cde1696f", "cam5"),
    ("02_c-a871ff62_cam3", "c-a871ff62-eb20-3631-bca9-a103cde1696f", "cam3"),
    ("03_c-a871ff62_cam2", "c-a871ff62-eb20-3631-bca9-a103cde1696f", "cam2"),
    ("04_c-a6cb8c61_cam6", "c-a6cb8c61-b01e-3952-b04e-68becc0202d0", "cam6"),
    ("05_c-a6c5b153_cam2", "c-a6c5b153-ef9d-309d-b58e-5831c5ed4d8f", "cam2"),
]


def frame_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-10 else 10.0 * math.log10((255.0 ** 2) / mse)


def stamp(img_bgr: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    out = img_bgr.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    cv2.rectangle(out, (8, 8), (8 + tw + 14, 8 + th + 12), (0, 0, 0), -1)
    cv2.putText(out, text, (15, 8 + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)
    return out


def load_clip_items(render_root: Path, gt_root: Path, train_meta: dict, sid: str, cam: str) -> list[dict]:
    r_files = sorted(p for p in (render_root / sid / cam).iterdir() if p.suffix.lower() == ".png")
    g_files = sorted(p for p in (gt_root / sid / cam).iterdir() if p.suffix.lower() == ".png")
    assert len(r_files) == len(g_files) == 121
    train_ts_set = set(int(t) for t in train_meta[sid]["cam_train_ts"][cam])
    anchors = [(i, int(gf.stem), gf) for i, gf in enumerate(g_files) if int(gf.stem) in train_ts_set]
    assert len(anchors) >= 2
    items = []
    for f_idx, (rf, gf) in enumerate(zip(r_files, g_files)):
        ts = int(gf.stem)
        cands = [(abs(ts - a_ts), a_idx, a_path) for (a_idx, a_ts, a_path) in anchors if a_idx != f_idx]
        cands.sort(key=lambda x: x[0])
        _, ref_idx, ref_path = cands[0]
        assert str(ref_path) != str(gf)
        items.append({"frame_idx": f_idx, "ref_frame_idx": ref_idx, "render": rf, "gt": gf, "ref": ref_path})
    return items


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-root", required=True)
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--train-ts-json", required=True)
    parser.add_argument("--pf-config", required=True)
    parser.add_argument("--pf-ckpt", required=True)
    parser.add_argument(
        "--nv-ckpt",
        default="/workspace/group_share/adc-sim/users/cloudsim/nvfixer/ckpt_finetuned/checkpoints_epoch_0700_step_700000",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    render_root = Path(args.render_root)
    gt_root = Path(args.gt_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_meta = json.loads(Path(args.train_ts_json).read_text(encoding="utf-8"))

    # 1. Load clip RGBs into RAM (5 * 121 = 605 frames, ~600MB)
    clip_data: dict[str, list[dict]] = {}
    for tag, sid, cam in BEST5_CLIPS:
        items = load_clip_items(render_root, gt_root, train_meta, sid, cam)
        for it in items:
            it["lq_rgb"] = cv2.cvtColor(cv2.imread(str(it["render"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            it["gt_rgb"] = cv2.cvtColor(cv2.imread(str(it["gt"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            it["ref_rgb"] = cv2.cvtColor(cv2.imread(str(it["ref"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        clip_data[tag] = items
    print(f"[best5] Loaded 5 clips (605 frames) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Run PixelFixer-S (10-step Stage 1 EMA)
    t_pf = time.perf_counter()
    cfg = _load_merged_config(args.pf_config)
    canvas_hw = normalize_canvas_hw(cfg.resolution)
    rope_base = getattr(cfg, "rope_base_resolution", None)
    rope_base_hw = normalize_canvas_hw(rope_base) if rope_base is not None else None
    preprocess_mode = str(getattr(cfg, "preprocess_mode", "resize"))
    pf_model = LightningDiT_PixelDiffusion(
        input_size=canvas_hw,
        patch_size=cfg.patch_size,
        in_channels=6,
        out_channels=3,
        hidden_size=cfg.hidden_size,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio,
        z_dims=cfg.encoder_dim,
        encdim_ratio=cfg.encoder_dim_ratio,
        use_qknorm=cfg.use_qknorm,
        use_swiglu=cfg.use_swiglu,
        use_rope=cfg.use_rope,
        use_rmsnorm=cfg.use_rmsnorm,
        adain_single=True,
        num_fused_layers=len(cfg.encoder_layers),
        pca_dim=cfg.bottleneck_dim,
        use_bottleneck_patch_embed=True,
        use_dino_layer_router=cfg.use_dino_layer_router,
        dino_layer_router_mode=cfg.dino_layer_router_mode,
        same_condition_layer_weights=cfg.same_condition_layer_weights,
        gate_temperature=cfg.gate_temperature,
        feature_norm=cfg.feature_norm,
        use_lq_degradation_token=bool(getattr(cfg, "use_lq_degradation_token", False)),
        rope_base_size=rope_base_hw,
    )
    pf_model.load_state_dict(load_file(args.pf_ckpt), strict=True)
    pf_model = pf_model.to(device).eval()
    encoder = load_dinov2(
        cfg.encoder_type,
        device,
        repository=cfg.dinov2_repository,
        checkpoint=cfg.dinov2_checkpoint,
    )
    flow = PixelDiffusion(
        flow_ratio=cfg.flow_ratio,
        time_dist=cfg.time_distribution,
        alpha=cfg.alpha,
        z_start="noise",
        cfg_ratio=cfg.cfg_ratio,
        cfg_scale=1.0,
        image_size=canvas_hw,
        channels=3,
        interp_type="lin",
        uncond_type="zero",
        norm_p=cfg.adaptive_loss_power,
        accelerator=None,
        args=cfg,
    )
    flow.device = device
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    for tag, _, _ in BEST5_CLIPS:
        items = clip_data[tag]
        for start in range(0, len(items), args.batch_size):
            chunk = items[start : start + args.batch_size]
            canvases, rects = [], []
            for it in chunk:
                if preprocess_mode == "resize":
                    c, r, _ = resize_image(it["lq_rgb"], canvas_hw)
                else:
                    c, r, _ = letterbox_image(it["lq_rgb"], canvas_hw)
                canvases.append(c)
                rects.append(r)
            lq_b = torch.stack(canvases, dim=0).to(device, non_blocking=True)
            content_rects = None if preprocess_mode == "resize" else rects
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                feats = extract_layers(
                    encoder, lq_b, cfg.encoder_layers, cfg.encoder_input_size, content_rects=content_rects
                )
                restored = flow.sample_multistep_fm(pf_model, lq_b, venc_fea=feats, n_steps=10)
            preds_c = restored.float().add(1.0).mul(127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            for idx, it in enumerate(chunk):
                th, tw = it["gt_rgb"].shape[:2]
                if preprocess_mode == "resize":
                    p_rgb = cv2.resize(preds_c[idx], (tw, th), interpolation=cv2.INTER_CUBIC)
                else:
                    p_rgb = unletterbox_rgb(preds_c[idx], rects[idx], target_hw=(th, tw))
                it["pf_rgb"] = p_rgb
        print(f"[best5] PixelFixer-S done: {tag}", flush=True)

    del pf_model, encoder, flow
    torch.cuda.empty_cache()
    print(f"[best5] PixelFixer-S finished all 5 clips in {time.perf_counter() - t_pf:.1f}s", flush=True)

    # 3. Run NVFixer 700k (Legal p04 Ref)
    t_nv = time.perf_counter()
    fixer = NvFixerFixer(
        {
            "nvfixer_ckpt": args.nv_ckpt,
            "use_reference_image": True,
            "seed": args.seed,
            "compile_pipeline": False,
        }
    )
    nv_model = fixer.model
    nv_model.set_eval()
    target_h, target_w = int(fixer.default_height), int(fixer.default_width)
    nv_dtype = fixer.dtype

    for tag, _, _ in BEST5_CLIPS:
        items = clip_data[tag]
        in_h, in_w = items[0]["lq_rgb"].shape[:2]
        for start in range(0, len(items), args.batch_size):
            chunk = items[start : start + args.batch_size]
            lq_b = (
                torch.from_numpy(np.stack([it["lq_rgb"] for it in chunk], axis=0))
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32, non_blocking=True)
                .div_(255.0)
            )
            ref_b = (
                torch.from_numpy(np.stack([it["ref_rgb"] for it in chunk], axis=0))
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32, non_blocking=True)
                .div_(255.0)
            )
            lq_rs = nnf.interpolate(lq_b, size=(target_h, target_w), mode="bicubic", align_corners=False)
            ref_rs = nnf.interpolate(ref_b, size=(target_h, target_w), mode="bicubic", align_corners=False)
            lq_norm = ((lq_rs - 0.5) / 0.5).to(dtype=nv_dtype)
            ref_norm = ((ref_rs - 0.5) / 0.5).to(dtype=nv_dtype)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=nv_dtype, enabled=True):
                out = nv_model(lq_norm, ref=ref_norm, ref_mask=None, car_mask=None)
            out_01 = out.float().mul(0.5).add(0.5)
            out_nat = nnf.interpolate(out_01, size=(in_h, in_w), mode="bicubic", align_corners=False)
            preds_u8 = out_nat.clamp(0.0, 1.0).mul(255.0).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for idx, it in enumerate(chunk):
                it["nv_rgb"] = np.ascontiguousarray(preds_u8[idx])
        print(f"[best5] NVFixer-700k-Ref done: {tag}", flush=True)
    print(f"[best5] NVFixer-700k-Ref finished all 5 clips in {time.perf_counter() - t_nv:.1f}s", flush=True)

    # 4. Encode 5 2x2 MP4s + save f060 4-panel PNGs (Raw | NVFixer-Ref | PixelFixer-S | GT)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    for tag, sid, cam in BEST5_CLIPS:
        items = clip_data[tag]
        h, w = items[0]["lq_rgb"].shape[:2]
        mp4_path = out_dir / f"{tag}_best_pixelfixer_vs_nvfixer700k_ref.mp4"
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
        for it in items:
            rb = cv2.cvtColor(it["lq_rgb"], cv2.COLOR_RGB2BGR)
            nb = cv2.cvtColor(it["nv_rgb"], cv2.COLOR_RGB2BGR)
            pb = cv2.cvtColor(it["pf_rgb"], cv2.COLOR_RGB2BGR)
            gb = cv2.cvtColor(it["gt_rgb"], cv2.COLOR_RGB2BGR)
            pr = frame_psnr(rb, gb)
            pn = frame_psnr(nb, gb)
            pp = frame_psnr(pb, gb)
            tl = stamp(rb, f"Raw 3DGS p04 | {pr:.2f} dB", (180, 220, 255))
            tr = stamp(nb, f"NVFixer 700k (Ref f{it['ref_frame_idx']:03d}) | {pn:.2f} dB", (255, 210, 130))
            bl = stamp(pb, f"PixelFixer-S (Ours, No-Ref) | {pp:.2f} dB", (140, 255, 160))
            br = stamp(gb, f"Ground Truth | {sid[:10]} {cam} f{it['frame_idx']:03d}/120", (255, 255, 255))
            quad = np.concatenate([np.concatenate([tl, tr], axis=1), np.concatenate([bl, br], axis=1)], axis=0)
            quad[h - 1 : h + 1, :] = 255
            quad[:, w - 1 : w + 1] = 255
            assert proc.stdin is not None
            proc.stdin.write(quad.tobytes())
            if it["frame_idx"] == 60:
                cv2.imwrite(str(out_dir / f"{tag}_f060_quad.png"), quad)
        assert proc.stdin is not None
        proc.stdin.close()
        assert proc.wait() == 0
        print(f"[best5] Video OK: {mp4_path.name}", flush=True)

    print(f"[best5] ALL DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
