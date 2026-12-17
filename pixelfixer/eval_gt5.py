"""GT5 paired evaluation (offline & online 8-GPU distributed) aligned with DriveFixer.

Protocol:
  - Fixed 5 GT5 scenes x 7 cameras x 121 frames = 4,235 lossless PNG pairs (p04).
  - Metrics: exact DriveFixer float64 PSNR, 11x11 Gaussian SSIM, and offline AlexNet-LPIPS v0.1.
  - Aggregation: equal-weight frame -> camera -> scene mean.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.distributed as dist
import yaml
from safetensors.torch import load_file

from pixrestore import LightningDiT_PixelDiffusion, PixelDiffusion
from pixrestore.vision import extract_layers, load_dinov2
from .geometry import letterbox_image, normalize_canvas_hw, resize_image, unletterbox_rgb
from .metrics import DEFAULT_LPIPS_WEIGHTS_DIR, OfflineAlexLPIPS, paired_psnr_ssim
from .oss_cache import NodeLocalOSSCache
from .splits import (
    CAMERAS,
    DEFAULT_GT25_PATH,
    DEFAULT_GT25_SHA256,
    DEFAULT_GT5_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_INDEX_SHA256,
    load_frozen_partition,
    load_scene_list,
)

# Verified DriveFixer GT5 lossless asset roots on shared disk (4,235 exact pairs)
DEFAULT_GT5_RENDER_ROOT = (
    "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
    "gt5_render_baseline_20261211T063734Z/render"
)
DEFAULT_GT5_GT_ROOT = (
    "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
    "unified_v2_legacy_s4500_n50_reuse_20261211T030159Z/gt5-inference/gt"
)

DRIVEFIXER_GT5_BASELINES = {
    "raw_p04_render": {"psnr": 17.060229, "ssim": 0.587904, "lpips": 0.587852},
    "drivefixer_v2_legacy_s4500": {"psnr": 17.018914, "ssim": 0.538069, "lpips": 0.384326},
    "drivefixer_v2_fullres_s1200": {"psnr": 16.224791, "ssim": 0.510484, "lpips": 0.427354},
}

DRIVEFIXER_GT5_CAMERA_HW = {
    "cam0": (480, 832),
    "cam2": (480, 832),
    "cam7": (480, 832),
    "cam5": (480, 624),
    "cam3": (480, 624),
    "cam4": (480, 624),
    "cam6": (480, 624),
}


def discover_local_gt5_pairs(
    render_root: str | Path = DEFAULT_GT5_RENDER_ROOT,
    gt_root: str | Path = DEFAULT_GT5_GT_ROOT,
    *,
    gt5_path: str | Path = DEFAULT_GT5_PATH,
    cameras: tuple[str, ...] = CAMERAS,
) -> tuple[list[str], list[dict]]:
    """Enumerate all aligned (render_png, gt_png) pairs from the frozen GT5 roots."""
    scenes = load_scene_list(gt5_path)
    r_root = Path(render_root)
    g_root = Path(gt_root)
    pairs: list[dict] = []
    for s_idx, sid in enumerate(scenes):
        for c_idx, cam in enumerate(cameras):
            r_dir = r_root / sid / cam
            g_dir = g_root / sid / cam
            if not r_dir.is_dir() or not g_dir.is_dir():
                raise FileNotFoundError(f"Missing GT5 dir for {sid}/{cam}: {r_dir} or {g_dir}")
            r_files = sorted(p.name for p in r_dir.iterdir() if p.suffix == ".png")
            g_files = sorted(p.name for p in g_dir.iterdir() if p.suffix == ".png")
            if r_files != g_files or not r_files:
                raise ValueError(
                    f"GT5 render/gt filename mismatch for {sid}/{cam}: "
                    f"{len(r_files)} vs {len(g_files)}"
                )
            for f_idx, name in enumerate(r_files):
                pairs.append(
                    {
                        "global_idx": len(pairs),
                        "scene_idx": s_idx,
                        "cam_idx": c_idx,
                        "frame_idx": f_idx,
                        "scene_id": sid,
                        "camera": cam,
                        "filename": name,
                        "render": str(r_dir / name),
                        "gt": str(g_dir / name),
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
    """Equal-weight frame -> camera -> scene aggregation matching DriveFixer."""
    per_scene = {}
    scene_psnrs, scene_ssims, scene_lpipss = [], [], []
    total_valid = int(counts.sum())
    for s_idx, sid in enumerate(scenes):
        cam_dict = {}
        c_psnrs, c_ssims, c_lpipss = [], [], []
        for c_idx, cam in enumerate(cameras):
            n = int(counts[s_idx, c_idx])
            if n <= 0:
                cam_dict[cam] = {"frames": 0, "psnr": None, "ssim": None, "lpips": None}
                continue
            p = float(psnr_sum[s_idx, c_idx] / n)
            s = float(ssim_sum[s_idx, c_idx] / n)
            l = float(lpips_sum[s_idx, c_idx] / n)
            cam_dict[cam] = {"frames": n, "psnr": p, "ssim": s, "lpips": l}
            c_psnrs.append(p)
            c_ssims.append(s)
            c_lpipss.append(l)
        sp = float(np.mean(c_psnrs)) if c_psnrs else None
        ss = float(np.mean(c_ssims)) if c_ssims else None
        sl = float(np.mean(c_lpipss)) if c_lpipss else None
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
def evaluate_gt5_distributed(
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    flow: PixelDiffusion,
    lpips_model: OfflineAlexLPIPS,
    *,
    canvas_hw: tuple[int, int],
    preprocess_mode: str,
    encoder_layers: list[int],
    encoder_input_size: int,
    n_steps: int = 10,
    batch_size: int = 16,
    render_root: str | Path = DEFAULT_GT5_RENDER_ROOT,
    gt_root: str | Path = DEFAULT_GT5_GT_ROOT,
    gt5_path: str | Path = DEFAULT_GT5_PATH,
    device: torch.device,
    autocast_dtype: torch.dtype = torch.bfloat16,
    rank: int = 0,
    world_size: int = 1,
    save_samples_dir: str | Path | None = None,
    seed: int = 42,
    max_pairs: int = 0,
) -> dict:
    """Fast multi-GPU distributed GT5 evaluation (all 4,235 frames, 10-step, PSNR+SSIM+LPIPS)."""
    t_start = time.perf_counter()
    scenes, all_pairs = discover_local_gt5_pairs(render_root, gt_root, gt5_path=gt5_path)
    if max_pairs > 0:
        all_pairs = all_pairs[:max_pairs]

    # Group by camera so every batch shares identical output HxW for batched GPU LPIPS
    my_pairs = all_pairs[rank::world_size]
    by_cam: dict[str, list[dict]] = {}
    for item in my_pairs:
        by_cam.setdefault(item["camera"], []).append(item)

    n_scenes = len(scenes)
    n_cams = len(CAMERAS)
    psnr_sum = torch.zeros((n_scenes, n_cams), dtype=torch.float64, device=device)
    ssim_sum = torch.zeros((n_scenes, n_cams), dtype=torch.float64, device=device)
    lpips_sum = torch.zeros((n_scenes, n_cams), dtype=torch.float64, device=device)
    counts = torch.zeros((n_scenes, n_cams), dtype=torch.int64, device=device)

    model.eval()
    # Deterministic sampling seed across ranks/steps
    prev_rng = torch.get_rng_state()
    prev_cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed + rank)

    sample_dir = Path(save_samples_dir) if save_samples_dir else None
    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)
    local_vis_panels: dict[str, np.ndarray] = {}

    def _make_tb_panel(lq_rgb: np.ndarray, pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> np.ndarray:
        th, tw = gt_rgb.shape[:2]
        panel_w = 480
        panel_h = max(16, int(round(panel_w * th / max(1, tw))))
        panels = []
        for img, label in ((lq_rgb, "LQ (p04)"), (pred_rgb, f"Pred ({int(n_steps)}s)"), (gt_rgb, "GT")):
            resized = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(resized, (4, 4), (165, 28), (0, 0, 0), -1)
            cv2.putText(
                resized,
                label,
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            panels.append(resized)
        return np.ascontiguousarray(np.concatenate(panels, axis=1))

    cv2.setNumThreads(1)
    io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gt5-io")
    score_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gt5-score")

    def _load_pair(item: dict):
        lq_bgr = cv2.imread(item["render"], cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(item["gt"], cv2.IMREAD_COLOR)
        if lq_bgr is None or gt_bgr is None:
            raise OSError(f"Failed to read GT5 pair: {item['render']} / {item['gt']}")
        lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        if preprocess_mode == "resize":
            lq_canvas, rect, _ = resize_image(lq_rgb, canvas_hw)
        else:
            lq_canvas, rect, _ = letterbox_image(lq_rgb, canvas_hw)
        return item, lq_rgb, gt_rgb, lq_canvas, rect

    try:
        for cam, cam_items in by_cam.items():
            for start in range(0, len(cam_items), batch_size):
                chunk = cam_items[start : start + batch_size]
                loaded = list(io_pool.map(_load_pair, chunk))

                lq_batch = torch.stack([x[3] for x in loaded], dim=0).to(device, non_blocking=True)
                content_rects = None if preprocess_mode == "resize" else [x[4] for x in loaded]

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=(device.type == "cuda" and autocast_dtype != torch.float32),
                ):
                    feats = extract_layers(
                        encoder,
                        lq_batch,
                        encoder_layers,
                        encoder_input_size,
                        content_rects=content_rects,
                    )
                    restored = flow.sample_multistep_fm(
                        model,
                        lq_batch,
                        venc_fea=feats,
                        n_steps=int(n_steps),
                    )

                preds_canvas = (
                    restored.float().add(1.0).mul(127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                )
                preds_eval: list[np.ndarray] = []
                gts_eval: list[np.ndarray] = []
                for idx, (item, lq_rgb, gt_rgb, _, rect) in enumerate(loaded):
                    th, tw = gt_rgb.shape[:2]
                    if preprocess_mode == "resize":
                        p_img = cv2.resize(preds_canvas[idx], (tw, th), interpolation=cv2.INTER_CUBIC)
                    else:
                        p_img = unletterbox_rgb(preds_canvas[idx], rect, target_hw=(th, tw))
                    preds_eval.append(p_img)
                    gts_eval.append(gt_rgb)
                    if (
                        item["frame_idx"] == 60
                        and item["camera"] in ("cam0", "cam3")
                    ):
                        tag = f"{item['scene_id']}_{item['camera']}_f060"
                        local_vis_panels[tag] = _make_tb_panel(lq_rgb, p_img, gt_rgb)
                        if sample_dir is not None:
                            panel = np.concatenate([lq_rgb, p_img, gt_rgb], axis=1)
                            out_png = sample_dir / f"{tag}.png"
                            cv2.imwrite(str(out_png), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

                lpips_vals = lpips_model.score_uint8_batch(preds_eval, gts_eval, device)
                psnr_ssim_vals = list(
                    score_pool.map(lambda pair: paired_psnr_ssim(pair[0], pair[1]), zip(preds_eval, gts_eval))
                )

                for (item, _, _, _, _), m, lp in zip(loaded, psnr_ssim_vals, lpips_vals):
                    s_i = item["scene_idx"]
                    c_i = item["cam_idx"]
                    if m["psnr"] is not None:
                        psnr_sum[s_i, c_i] += float(m["psnr"])
                        ssim_sum[s_i, c_i] += float(m["ssim"])
                        lpips_sum[s_i, c_i] += float(lp)
                        counts[s_i, c_i] += 1
    finally:
        io_pool.shutdown(wait=True)
        score_pool.shutdown(wait=True)
        torch.set_rng_state(prev_rng)
        if prev_cuda_rng is not None:
            torch.cuda.set_rng_state(prev_cuda_rng, device)

    gathered_vis: dict[str, np.ndarray] = {}
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(psnr_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(ssim_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(lpips_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        vis_list = [None for _ in range(world_size)]
        dist.all_gather_object(vis_list, local_vis_panels)
        if rank == 0:
            for d in vis_list:
                if d:
                    gathered_vis.update(d)
    elif rank == 0:
        gathered_vis.update(local_vis_panels)

    elapsed_s = time.perf_counter() - t_start
    result = _aggregate_hierarchical(
        scenes,
        CAMERAS,
        psnr_sum.cpu().numpy(),
        ssim_sum.cpu().numpy(),
        lpips_sum.cpu().numpy(),
        counts.cpu().numpy(),
    )
    result["n_steps"] = int(n_steps)
    result["elapsed_s"] = round(elapsed_s, 2)
    result["canvas_hw"] = list(canvas_hw)
    result["preprocess_mode"] = preprocess_mode
    result["vis_panels"] = gathered_vis
    return result


def _load_merged_config(config_path: str | Path, seen: set[Path] | None = None) -> SimpleNamespace:
    resolved = Path(config_path).resolve()
    seen = set() if seen is None else seen
    if resolved in seen:
        raise ValueError(f"Cyclic base_config reference detected: {resolved}")
    seen.add(resolved)
    with resolved.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    base = cfg.pop("base_config", None)
    if base:
        merged = vars(_load_merged_config(base, seen))
        merged.update(cfg)
        cfg = merged
    return SimpleNamespace(**cfg)


def _resolve_weights(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_dir():
        for name in ("ema_model.safetensors", "model.safetensors"):
            cand = p / name
            if cand.is_file():
                return cand
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


def evaluate_gt5(args: argparse.Namespace) -> dict:
    cfg = _load_merged_config(args.config)
    canvas_hw = normalize_canvas_hw(cfg.resolution)
    rope_base = getattr(cfg, "rope_base_resolution", None)
    rope_base_hw = normalize_canvas_hw(rope_base) if rope_base is not None else None
    preprocess_mode = str(getattr(cfg, "preprocess_mode", "resize"))
    device = torch.device(args.device)
    dtype = torch.bfloat16 if (args.precision == "bf16" and device.type == "cuda") else torch.float32

    model = LightningDiT_PixelDiffusion(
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
    weight_file = _resolve_weights(args.checkpoint)
    state = load_file(weight_file) if weight_file.suffix == ".safetensors" else torch.load(weight_file, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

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
    lpips_fn = OfflineAlexLPIPS(args.lpips_weights_dir).to(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = evaluate_gt5_distributed(
        model,
        encoder,
        flow,
        lpips_fn,
        canvas_hw=canvas_hw,
        preprocess_mode=preprocess_mode,
        encoder_layers=cfg.encoder_layers,
        encoder_input_size=cfg.encoder_input_size,
        n_steps=args.infer_steps,
        batch_size=args.batch_size,
        render_root=args.render_root,
        gt_root=args.gt_root,
        gt5_path=args.gt5_path,
        device=device,
        autocast_dtype=dtype,
        rank=0,
        world_size=1,
        save_samples_dir=out_dir / "samples",
        seed=args.seed,
        max_pairs=args.max_pairs,
    )
    summary.pop("vis_panels", None)
    summary["checkpoint"] = str(weight_file)
    summary["config"] = str(args.config)
    summary["drivefixer_baselines"] = DRIVEFIXER_GT5_BASELINES
    (out_dir / "gt5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PixelFixer on frozen DriveFixer GT5")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--infer-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--render-root", default=DEFAULT_GT5_RENDER_ROOT)
    parser.add_argument("--gt-root", default=DEFAULT_GT5_GT_ROOT)
    parser.add_argument("--gt5-path", default=DEFAULT_GT5_PATH)
    parser.add_argument("--lpips-weights-dir", default=DEFAULT_LPIPS_WEIGHTS_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = evaluate_gt5(args)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_scene"}, indent=2))


if __name__ == "__main__":
    main()
