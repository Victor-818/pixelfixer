#!/usr/bin/env python
"""Train PixRestore on paired LQ/GT manifests."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, IterableDataset
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm

from pixrestore import LightningDiT_PixelDiffusion, PixelDiffusion
from pixrestore.data import PairedJsonlDataset, collate_pairs
from pixrestore.gan import MultiLayerDinoDiscriminator, as_feature_list, set_requires_grad
from pixrestore.vision import extract_layers, load_dinov2

LOGGER = logging.getLogger("pixrestore")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--manifest", nargs="+", help="Override training manifests")
    parser.add_argument("--output-dir", help="Override output directory")
    parser.add_argument("--test-lq-dir", help="Override evaluation LQ directory")
    parser.add_argument("--test-gt-dir", help="Override evaluation GT directory")
    parser.add_argument("--pretrained", help="Model weights or a checkpoint directory")
    parser.add_argument("--dinov2-repository", help="Optional local DINOv2 repository clone")
    parser.add_argument("--dinov2-checkpoint", help="Optional local DINOv2 checkpoint")
    parser.add_argument("--max-steps", type=int, help="Override the number of training steps")
    parser.add_argument("--checkpoint-steps", type=int, help="Override checkpoint frequency")
    parser.add_argument("--eval-steps", type=int, help="Override evaluation frequency")
    parser.add_argument("--global-batch-size", type=int, help="Override global batch size")
    parser.add_argument("--num-workers", type=int, help="Override data loader workers")
    parser.add_argument(
        "--resolution",
        type=str,
        help="Override resolution: int (e.g. 512) or H,W / HxW (e.g. 480,832)",
    )
    parser.add_argument(
        "--tb-step-offset",
        type=int,
        default=None,
        help="Override TensorBoard step offset",
    )
    return parser.parse_args()


def _parse_resolution(value) -> int | tuple[int, int]:
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"resolution list must have 2 elements [H, W], got {value!r}")
        h, w = int(value[0]), int(value[1])
        return h if h == w else (h, w)
    text = str(value).strip().lower()
    for sep in ("x", ","):
        if sep in text:
            parts = [int(p.strip()) for p in text.split(sep)]
            if len(parts) != 2:
                raise ValueError(f"Invalid resolution string: {value!r}")
            return parts[0] if parts[0] == parts[1] else (parts[0], parts[1])
    return int(text)


def _load_yaml_chain(path: str | Path, seen: set[Path] | None = None) -> dict:
    resolved = Path(path).resolve()
    seen = set() if seen is None else seen
    if resolved in seen:
        raise ValueError(f"Cyclic base_config reference detected: {resolved}")
    seen.add(resolved)
    with resolved.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    base_config = config.pop("base_config", None)
    if base_config:
        merged = _load_yaml_chain(base_config, seen)
        merged.update(config)
        config = merged
    return config


def load_config(cli: argparse.Namespace) -> SimpleNamespace:
    config = _load_yaml_chain(cli.config)
    overrides = {
        "manifests": cli.manifest,
        "output_dir": cli.output_dir,
        "test_lq_dir": cli.test_lq_dir,
        "test_gt_dir": cli.test_gt_dir,
        "pretrained": cli.pretrained,
        "dinov2_repository": cli.dinov2_repository,
        "dinov2_checkpoint": cli.dinov2_checkpoint,
        "max_steps": cli.max_steps,
        "checkpoint_steps": cli.checkpoint_steps,
        "eval_steps": cli.eval_steps,
        "global_batch_size": cli.global_batch_size,
        "num_workers": cli.num_workers,
        "resolution": cli.resolution,
        "tensorboard_step_offset": cli.tb_step_offset,
    }
    config.update({key: value for key, value in overrides.items() if value is not None})
    data_source = str(config.get("data_source", "jsonl")).lower()
    config["data_source"] = data_source
    if data_source in ("jsonl", "sparserecon_nas") and not config.get("manifests"):
        raise ValueError("Set manifests in the config or pass --manifest")
    resolution = _parse_resolution(config["resolution"])
    config["resolution"] = resolution
    rope_base = config.get("rope_base_resolution")
    config["rope_base_resolution"] = (
        _parse_resolution(rope_base) if rope_base is not None else None
    )
    patch_size = int(config["patch_size"])
    res_hw = (resolution, resolution) if isinstance(resolution, int) else resolution
    if res_hw[0] <= 0 or res_hw[1] <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    if res_hw[0] % patch_size or res_hw[1] % patch_size:
        raise ValueError(
            f"resolution {resolution} must be divisible by patch_size {patch_size}"
        )
    return SimpleNamespace(**config)


def build_model(config: SimpleNamespace) -> LightningDiT_PixelDiffusion:
    return LightningDiT_PixelDiffusion(
        input_size=config.resolution,
        patch_size=config.patch_size,
        in_channels=6,
        out_channels=3,
        hidden_size=config.hidden_size,
        depth=config.depth,
        num_heads=config.num_heads,
        mlp_ratio=config.mlp_ratio,
        z_dims=config.encoder_dim,
        encdim_ratio=config.encoder_dim_ratio,
        use_qknorm=config.use_qknorm,
        use_swiglu=config.use_swiglu,
        use_rope=config.use_rope,
        use_rmsnorm=config.use_rmsnorm,
        adain_single=True,
        num_fused_layers=len(config.encoder_layers),
        pca_dim=config.bottleneck_dim,
        use_bottleneck_patch_embed=True,
        use_dino_layer_router=config.use_dino_layer_router,
        dino_layer_router_mode=config.dino_layer_router_mode,
        same_condition_layer_weights=config.same_condition_layer_weights,
        gate_temperature=config.gate_temperature,
        feature_norm=config.feature_norm,
        use_lq_degradation_token=bool(getattr(config, "use_lq_degradation_token", False)),
        register_local_gate_logit_scale=bool(
            getattr(config, "register_local_gate_logit_scale", False)
        ),
        rope_base_size=getattr(config, "rope_base_resolution", None),
    )


def build_lr_scheduler(optimizer, config: SimpleNamespace):
    min_ratio = getattr(config, "min_lr_ratio", None)
    if config.lr_scheduler == "cosine" and min_ratio is not None:
        min_ratio = float(min_ratio)
        warmup = max(0, int(config.warmup_steps))
        total = max(1, int(config.max_steps))

        def lr_lambda(current_step: int) -> float:
            if warmup > 0 and current_step < warmup:
                return float(current_step + 1) / float(warmup)
            progress = min(1.0, max(0.0, (current_step - warmup) / float(max(1, total - warmup))))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return get_scheduler(
        config.lr_scheduler,
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=config.max_steps,
    )


def effective_ema_decay(base_decay: float, step: int, warmup: bool) -> float:
    if not warmup:
        return float(base_decay)
    return min(float(base_decay), (1.0 + step) / (10.0 + step))


def build_flow(config: SimpleNamespace, accelerator: Accelerator) -> PixelDiffusion:
    return PixelDiffusion(
        flow_ratio=config.flow_ratio,
        time_dist=config.time_distribution,
        alpha=config.alpha,
        z_start="noise",
        cfg_ratio=config.cfg_ratio,
        cfg_scale=config.cfg_scale,
        image_size=config.resolution,
        channels=3,
        interp_type="lin",
        uncond_type="zero",
        norm_p=config.adaptive_loss_power,
        accelerator=accelerator,
        t_start=0,
        t_end=1,
        use_cos=False,
        args=config,
    )


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    source = dict(model.named_parameters())
    for name, parameter in ema.named_parameters():
        parameter.mul_(decay).add_(source[name].detach(), alpha=1 - decay)


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = sorted(
        output_dir.glob("checkpoints/checkpoint-*"),
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )
    return checkpoints[-1] if checkpoints else None


def load_pretrained(
    model: torch.nn.Module,
    ema: torch.nn.Module,
    path: str | Path,
) -> None:
    path = Path(path).expanduser()
    if path.is_dir():
        candidates = [
            path / "ema_model.safetensors",
            path / "clean_weights" / "ema_model.safetensors",
            path / "model.safetensors",
            path / "clean_weights" / "model.safetensors",
        ]
        path = next((candidate for candidate in candidates if candidate.is_file()), path)
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {path}")
    state = load_file(path) if path.suffix == ".safetensors" else torch.load(path, map_location="cpu")
    current = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in state.items():
        if key in current and tuple(current[key].shape) != tuple(value.shape):
            skipped.append(f"{key}: ckpt {tuple(value.shape)} vs model {tuple(current[key].shape)}")
            continue
        filtered[key] = value
    if skipped:
        LOGGER.warning(
            "Skipped %d pretrained keys with mismatched shapes (common when changing resolution): %s",
            len(skipped),
            skipped,
        )
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    skipped_keys = {item.split(":", 1)[0] for item in skipped}
    missing = [key for key in missing if key not in skipped_keys]
    if unexpected:
        LOGGER.warning("Ignored %d unexpected pretrained keys", len(unexpected))
    if missing:
        LOGGER.warning("Pretrained checkpoint is missing %d model keys", len(missing))
    ema.load_state_dict(model.state_dict())


def build_tensorboard_writer(
    config: SimpleNamespace,
    output_dir: Path,
    is_main_process: bool,
):
    """Create TensorBoard SummaryWriter under /workspace/liz78@xiaopeng.com/{BIFROST_JOB_NAME}/xflow_logs."""
    if not is_main_process:
        return None
    if getattr(config, "tensorboard_enabled", True) is False:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        LOGGER.warning("TensorBoard unavailable (%s); skipping SummaryWriter.", exc)
        return None
    job_name = os.environ.get("BIFROST_JOB_NAME")
    if job_name:
        save_path = f"/workspace/liz78@xiaopeng.com/{job_name}"
        base_dir = Path(save_path) / "xflow_logs"
    else:
        base_dir = output_dir / "xflow_logs"
    tb_subdir = getattr(config, "tensorboard_subdir", None)
    log_dir = base_dir / tb_subdir if tb_subdir else base_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("TensorBoard SummaryWriter log_dir: %s", log_dir)
    return SummaryWriter(log_dir=str(log_dir))


def save_preview(
    batch: dict,
    output_dir: Path,
    *,
    tb_writer=None,
    tb_step: int = 0,
) -> None:
    preview = output_dir / "first_batch"
    preview.mkdir(parents=True, exist_ok=True)
    lq = batch["lq"].float().cpu().add(1).mul(0.5).clamp(0, 1)
    hq = batch["hq"].float().cpu().add(1).mul(0.5).clamp(0, 1)
    nrow = min(8, len(lq))
    save_image(lq, preview / "lq.png", nrow=nrow)
    save_image(hq, preview / "gt.png", nrow=nrow)
    if tb_writer is not None:
        vis_n = min(8, len(lq))
        tb_writer.add_image("train_preview/first_batch_lq", make_grid(lq[:vis_n], nrow=min(4, vis_n)), tb_step)
        tb_writer.add_image("train_preview/first_batch_gt", make_grid(hq[:vis_n], nrow=min(4, vis_n)), tb_step)
    if "invalid_mask" in batch:
        mask = batch["invalid_mask"].float().cpu().clamp(0, 1)
        save_image(mask, preview / "invalid_mask.png", nrow=nrow)
        if tb_writer is not None:
            vis_n = min(8, len(mask))
            tb_writer.add_image(
                "train_preview/first_batch_invalid_mask",
                make_grid(mask[:vis_n], nrow=min(4, vis_n)),
                tb_step,
            )
    with (preview / "pairs.jsonl").open("w", encoding="utf-8") as stream:
        rects = batch.get("content_rect")
        for idx, (lq_path, gt_path) in enumerate(zip(batch["lq_path"], batch["gt_path"])):
            row = {"lq": lq_path, "gt": gt_path}
            if rects is not None:
                row["content_rect"] = [int(v) for v in rects[idx].tolist()]
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def center_crop(image, size: int):
    width, height = image.size
    scale = size / min(width, height)
    image = image.resize((round(width * scale), round(height * scale)))
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


@torch.no_grad()
def evaluate_val_manifest(
    config: SimpleNamespace,
    accelerator: Accelerator,
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    flow: PixelDiffusion,
    step: int,
) -> None:
    import cv2
    import numpy as np
    from pixelfixer.geometry import letterbox_image, normalize_canvas_hw, resize_image, unletterbox_rgb
    from pixelfixer.eval_gt5 import paired_psnr_ssim

    val_manifest = getattr(config, "val_manifest", None)
    if not val_manifest:
        return
    rows = []
    with Path(val_manifest).open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    max_samples = int(getattr(config, "val_max_samples", 16) or 16)
    if len(rows) > max_samples:
        stride = max(1, len(rows) // max_samples)
        rows = rows[::stride][:max_samples]
    rows = rows[accelerator.process_index :: accelerator.num_processes]

    canvas_hw = normalize_canvas_hw(config.resolution)
    preprocess_mode = str(getattr(config, "preprocess_mode", "letterbox"))
    output_dir = Path(config.output_dir) / "samples" / f"{step:08d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    psnr_sum = torch.zeros(1, device=accelerator.device)
    ssim_sum = torch.zeros(1, device=accelerator.device)
    count = torch.zeros(1, device=accelerator.device)

    model.eval()
    for idx, row in enumerate(rows):
        lq_bgr = cv2.imread(row["lq"], cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(row["gt"], cv2.IMREAD_COLOR)
        if lq_bgr is None or gt_bgr is None:
            continue
        lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        if preprocess_mode == "resize":
            lq_canvas, rect, _ = resize_image(lq_rgb, canvas_hw)
            content_rects = None
        else:
            lq_canvas, rect, _ = letterbox_image(lq_rgb, canvas_hw)
            content_rects = [rect]
        lq_t = lq_canvas.unsqueeze(0).to(accelerator.device)
        with accelerator.autocast():
            features = extract_layers(
                encoder,
                lq_t,
                config.encoder_layers,
                config.encoder_input_size,
                content_rects=content_rects,
            )
            restored = flow.sample_multistep_fm(
                model,
                lq_t,
                venc_fea=features,
                n_steps=config.eval_sampling_steps,
            )
        pred_u8 = (
            restored[0].float().add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        )
        if preprocess_mode == "resize":
            orig_h, orig_w = gt_rgb.shape[:2]
            pred_crop = cv2.resize(pred_u8, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            lq_crop = lq_rgb
            gt_crop = gt_rgb
        else:
            lq_u8 = (
                lq_canvas.float().add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
            )
            pred_crop = unletterbox_rgb(pred_u8, rect)
            lq_crop = unletterbox_rgb(lq_u8, rect)
            gt_crop = cv2.resize(
                gt_rgb, (pred_crop.shape[1], pred_crop.shape[0]), interpolation=cv2.INTER_AREA
            )
        metrics = paired_psnr_ssim(pred_crop, gt_crop)
        if metrics["psnr"] is not None:
            psnr_sum += metrics["psnr"]
            ssim_sum += metrics["ssim"]
            count += 1
        panel = np.concatenate([lq_crop, pred_crop, gt_crop], axis=1)
        tag = f"r{accelerator.process_index}_{idx:03d}_{row.get('camera', 'cam')}.png"
        cv2.imwrite(str(output_dir / tag), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    psnr_sum = accelerator.reduce(psnr_sum, reduction="sum")
    ssim_sum = accelerator.reduce(ssim_sum, reduction="sum")
    count = accelerator.reduce(count, reduction="sum")
    if accelerator.is_main_process and count.item():
        psnr = (psnr_sum / count).item()
        ssim = (ssim_sum / count).item()
        LOGGER.info("Val manifest at step %d (%d samples): PSNR %.4f dB | SSIM %.4f", step, int(count.item()), psnr, ssim)
        if config.report_to:
            accelerator.log({"eval/psnr": psnr, "eval/ssim": ssim}, step=step)
    model.train()


@torch.no_grad()
def evaluate(
    config: SimpleNamespace,
    accelerator: Accelerator,
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    flow: PixelDiffusion,
    step: int,
    *,
    lpips_model=None,
    best_state: dict | None = None,
    tb_writer=None,
    tb_step: int | None = None,
) -> None:
    gt5_cfg = getattr(config, "gt5_eval", None)
    if isinstance(gt5_cfg, dict) and gt5_cfg.get("enabled", False):
        from pixelfixer.eval_gt5 import (
            DEFAULT_GT5_GT_ROOT,
            DEFAULT_GT5_RENDER_ROOT,
            evaluate_gt5_distributed,
        )
        from pixelfixer.geometry import normalize_canvas_hw

        if lpips_model is None:
            raise RuntimeError("gt5_eval.enabled=true requires OfflineAlexLPIPS to be initialized")
        canvas_hw = normalize_canvas_hw(config.resolution)
        preprocess_mode = str(getattr(config, "preprocess_mode", "resize"))
        autocast_dtype = (
            torch.bfloat16
            if (config.mixed_precision == "bf16" and accelerator.device.type == "cuda")
            else torch.float32
        )
        samples_dir = Path(config.output_dir) / "gt5_samples" / f"step_{step:08d}"
        res = evaluate_gt5_distributed(
            model,
            encoder,
            flow,
            lpips_model,
            canvas_hw=canvas_hw,
            preprocess_mode=preprocess_mode,
            encoder_layers=config.encoder_layers,
            encoder_input_size=config.encoder_input_size,
            n_steps=int(gt5_cfg.get("infer_steps", config.eval_sampling_steps)),
            batch_size=int(gt5_cfg.get("batch_size", 16)),
            render_root=gt5_cfg.get("render_root", DEFAULT_GT5_RENDER_ROOT),
            gt_root=gt5_cfg.get("gt_root", DEFAULT_GT5_GT_ROOT),
            gt5_path=gt5_cfg.get("gt5_path", getattr(config, "gt5_path", "assets/gt5_test.txt")),
            device=accelerator.device,
            autocast_dtype=autocast_dtype,
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
            save_samples_dir=samples_dir,
            seed=int(gt5_cfg.get("seed", 42)),
            max_pairs=int(gt5_cfg.get("max_pairs", 0)),
        )
        if accelerator.is_main_process:
            record = {
                "step": step,
                "valid_pairs": res["valid_pairs"],
                "n_steps": res["n_steps"],
                "elapsed_s": res["elapsed_s"],
                "psnr": res["psnr"],
                "ssim": res["ssim"],
                "lpips": res["lpips"],
                "delta_vs_raw_p04": res["delta_vs_raw_p04"],
                "delta_vs_drivefixer_s4500": res["delta_vs_drivefixer_s4500"],
                "per_scene": res["per_scene"],
            }
            with (Path(config.output_dir) / "gt5_history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            dr = res["delta_vs_raw_p04"]
            dv = res["delta_vs_drivefixer_s4500"]
            LOGGER.info(
                "GT5 @ step %d (%d pairs, %d-step, %.1fs): PSNR=%.4f dB (%+.4f vs raw, %+.4f vs s4500) | "
                "SSIM=%.4f (%+.4f vs raw, %+.4f vs s4500) | LPIPS=%.4f (%+.4f vs raw, %+.4f vs s4500)",
                step,
                res["valid_pairs"],
                res["n_steps"],
                res["elapsed_s"],
                res["psnr"],
                dr["psnr"],
                dv["psnr"],
                res["ssim"],
                dr["ssim"],
                dv["ssim"],
                res["lpips"],
                dr["lpips"],
                dv["lpips"],
            )
            if config.report_to:
                accelerator.log(
                    {
                        "gt5/psnr": res["psnr"],
                        "gt5/ssim": res["ssim"],
                        "gt5/lpips": res["lpips"],
                    },
                    step=step,
                )
            if tb_writer is not None:
                log_step = step if tb_step is None else tb_step
                if res["psnr"] is not None:
                    tb_writer.add_scalar("val_gt5/psnr", float(res["psnr"]), log_step)
                if res["ssim"] is not None:
                    tb_writer.add_scalar("val_gt5/ssim", float(res["ssim"]), log_step)
                if res["lpips"] is not None:
                    tb_writer.add_scalar("val_gt5/lpips", float(res["lpips"]), log_step)
                if dr["psnr"] is not None:
                    tb_writer.add_scalar("val_gt5/delta_psnr_vs_raw", float(dr["psnr"]), log_step)
                    tb_writer.add_scalar("val_gt5/delta_ssim_vs_raw", float(dr["ssim"]), log_step)
                    tb_writer.add_scalar("val_gt5/delta_lpips_vs_raw", float(dr["lpips"]), log_step)
                if dv["psnr"] is not None:
                    tb_writer.add_scalar("val_gt5/delta_psnr_vs_v2", float(dv["psnr"]), log_step)
                    tb_writer.add_scalar("val_gt5/delta_ssim_vs_v2", float(dv["ssim"]), log_step)
                    tb_writer.add_scalar("val_gt5/delta_lpips_vs_v2", float(dv["lpips"]), log_step)
                for sid, sm in res["per_scene"].items():
                    if sm.get("psnr") is not None:
                        tb_writer.add_scalar(f"val_gt5_scene/{sid}_psnr", float(sm["psnr"]), log_step)
                    if sm.get("ssim") is not None:
                        tb_writer.add_scalar(f"val_gt5_scene/{sid}_ssim", float(sm["ssim"]), log_step)
                    if sm.get("lpips") is not None:
                        tb_writer.add_scalar(f"val_gt5_scene/{sid}_lpips", float(sm["lpips"]), log_step)
                for tag, rgb_hwc in sorted((res.get("vis_panels") or {}).items()):
                    tb_writer.add_image(f"val_gt5_vis/{tag}", rgb_hwc, log_step, dataformats="HWC")
                tb_writer.flush()
            if best_state is not None and res["lpips"] is not None:
                if res["lpips"] < best_state.get("best_lpips", float("inf")):
                    best_state["best_lpips"] = res["lpips"]
                    best_state["best_step"] = step
                    best_state["best_psnr"] = res["psnr"]
                    best_state["best_ssim"] = res["ssim"]
                    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    save_file(weights, Path(config.output_dir) / "best_gt5_ema.safetensors")
                    (Path(config.output_dir) / "best_gt5.json").write_text(
                        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
        return
    if getattr(config, "val_manifest", None):
        evaluate_val_manifest(config, accelerator, model, encoder, flow, step)
        return
    if not config.test_lq_dir:
        return
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    paths = sorted(
        path
        for path in Path(config.test_lq_dir).iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    paths = paths[accelerator.process_index :: accelerator.num_processes]
    output_dir = Path(config.output_dir) / "samples" / f"{step:08d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_paths = {}
    if config.test_gt_dir:
        gt_paths = {
            path.stem: path
            for path in Path(config.test_gt_dir).iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        }
    psnr_sum = torch.zeros(1, device=accelerator.device)
    psnr_count = torch.zeros(1, device=accelerator.device)
    model.eval()
    for path in paths:
        with Image.open(path) as image:
            image = center_crop(image.convert("RGB"), config.resolution)
        lq = pil_to_tensor(image).unsqueeze(0).to(accelerator.device).float().div_(127.5).sub_(1)
        with accelerator.autocast():
            features = extract_layers(encoder, lq, config.encoder_layers, config.encoder_input_size)
            restored = flow.sample_multistep_fm(
                model,
                lq,
                venc_fea=features,
                n_steps=config.eval_sampling_steps,
            )
        restored = restored.add(1).mul(0.5).clamp(0, 1)
        save_image(restored, output_dir / f"{path.stem}.png")
        if path.stem in gt_paths:
            with Image.open(gt_paths[path.stem]) as image:
                gt = center_crop(image.convert("RGB"), config.resolution)
            gt = pil_to_tensor(gt).unsqueeze(0).to(accelerator.device).float().div_(255)
            mse = (restored.float() - gt).square().mean().clamp_min(1e-12)
            psnr_sum += -10 * torch.log10(mse)
            psnr_count += 1
    psnr_sum = accelerator.reduce(psnr_sum, reduction="sum")
    psnr_count = accelerator.reduce(psnr_count, reduction="sum")
    if accelerator.is_main_process and psnr_count.item():
        psnr = (psnr_sum / psnr_count).item()
        LOGGER.info("Evaluation at step %d: PSNR %.4f dB", step, psnr)
        if config.report_to:
            accelerator.log({"eval/psnr": psnr}, step=step)
    model.train()


def evaluate_difix_benchmark(
    config: SimpleNamespace,
    accelerator: Accelerator,
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    flow: PixelDiffusion,
    step: int,
    *,
    lpips_model=None,
    tb_writer=None,
    tb_step: int | None = None,
) -> dict | None:
    """Distributed official-protocol DiFix masked benchmark hook (distinct from evaluate())."""
    dcfg = getattr(config, "difix_eval", None)
    if not (isinstance(dcfg, dict) and dcfg.get("enabled", False)):
        return None
    eval_steps = int(dcfg.get("eval_steps", 5000) or 0)
    if eval_steps <= 0 or step % eval_steps != 0:
        return None
    from pixelfixer.eval_difix import (
        DEFAULT_DL3DV_DIR,
        DEFAULT_RECON_RESULTS_DIR,
        DEFAULT_REMAP_PATH,
        DEFAULT_SCENE_LIST,
        DEFAULT_TRAIN_IDS_DIR,
        DEFAULT_VISIBILITY_MASKS_DIR,
        evaluate_difix_distributed,
    )
    from pixelfixer.geometry import normalize_canvas_hw

    canvas_hw = normalize_canvas_hw(config.resolution)
    autocast_dtype = (
        torch.bfloat16
        if (config.mixed_precision == "bf16" and accelerator.device.type == "cuda")
        else torch.float32
    )
    save_predictions = bool(dcfg.get("save_final_predictions", False)) and step >= int(
        config.max_steps
    )
    res = evaluate_difix_distributed(
        model,
        encoder,
        flow,
        lpips_model,
        canvas_hw=canvas_hw,
        preprocess_mode=str(getattr(config, "preprocess_mode", "resize")),
        encoder_layers=config.encoder_layers,
        encoder_input_size=config.encoder_input_size,
        n_steps=int(dcfg.get("infer_steps", 10)),
        batch_size=int(dcfg.get("batch_size", 8)),
        device=accelerator.device,
        autocast_dtype=autocast_dtype,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
        seed=int(dcfg.get("seed", 42)),
        output_root=Path(config.output_dir) / "difix_eval",
        step=step,
        save_predictions=save_predictions,
        scene_list=dcfg.get("scene_list", DEFAULT_SCENE_LIST),
        remap_path=dcfg.get("remap", DEFAULT_REMAP_PATH),
        train_ids_dir=dcfg.get("train_ids_dir", DEFAULT_TRAIN_IDS_DIR),
        visibility_masks_dir=dcfg.get("visibility_masks_dir", DEFAULT_VISIBILITY_MASKS_DIR),
        recon_results_dir=dcfg.get("recon_results_dir", DEFAULT_RECON_RESULTS_DIR),
        dl3dv_dir=dcfg.get("dl3dv_dir", DEFAULT_DL3DV_DIR),
    )
    if accelerator.is_main_process and tb_writer is not None and res is not None:
        log_step = step if tb_step is None else tb_step
        for key in ("psnr", "ssim", "lpips"):
            if res.get(key) is not None:
                tb_writer.add_scalar(f"val_difix/{key}", float(res[key]), log_step)
        delta = res.get("delta_vs_previous")
        if delta:
            for key in ("psnr", "ssim", "lpips"):
                if delta.get(key) is not None:
                    tb_writer.add_scalar(
                        f"val_difix/delta_{key}", float(delta[key]), log_step
                    )
        scene_mean = res.get("scene_mean") or {}
        for key in ("psnr", "ssim", "lpips"):
            if scene_mean.get(key) is not None:
                tb_writer.add_scalar(
                    f"val_difix/scene_mean_{key}", float(scene_mean[key]), log_step
                )
        tb_writer.flush()
    if accelerator.is_main_process and res is not None and config.report_to:
        accumulator_logs = {
            "difix/psnr": res.get("psnr"),
            "difix/ssim": res.get("ssim"),
            "difix/lpips": res.get("lpips"),
        }
        accelerator.log(
            {k: v for k, v in accumulator_logs.items() if v is not None}, step=step
        )
    return res


def main() -> None:
    config = load_config(parse_args())
    output_dir = Path(config.output_dir)
    project = ProjectConfiguration(project_dir=output_dir, logging_dir=output_dir / "logs")
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
        log_with=config.report_to or None,
        project_config=project,
        kwargs_handlers=[ddp_kwargs],
    )
    logging.basicConfig(
        level=logging.INFO if accelerator.is_local_main_process else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    set_seed(config.seed)

    local_batch_size = config.global_batch_size // accelerator.num_processes
    if config.global_batch_size % accelerator.num_processes:
        raise ValueError("global_batch_size must be divisible by the number of processes")
    data_source = getattr(config, "data_source", "jsonl")
    use_node_oss_stream = data_source == "sparserecon_oss_stream"
    use_node_dl3dv_stream = data_source == "dl3dv_h5_stream"
    use_node_stream = use_node_oss_stream or use_node_dl3dv_stream
    dataset = None
    collate_fn = None
    if data_source == "jsonl":
        dataset = PairedJsonlDataset(config.manifests, config.resolution)
        collate_fn = collate_pairs
    elif data_source == "sparserecon_nas":
        from pixelfixer.datasets import SparseReconManifestDataset, collate_pixelfixer

        dataset = SparseReconManifestDataset(
            config.manifests,
            config.resolution,
            preprocess_mode=getattr(config, "preprocess_mode", "letterbox"),
            hflip_prob=float(getattr(config, "hflip_prob", 0.5)),
        )
        collate_fn = collate_pixelfixer
    elif data_source == "sparserecon_oss":
        from pixelfixer.datasets import SparseReconOSSDataset, collate_pixelfixer

        dataset = SparseReconOSSDataset(
            split=getattr(config, "oss_split", "train"),
            resolution=config.resolution,
            preprocess_mode=getattr(config, "preprocess_mode", "letterbox"),
            index_path=getattr(config, "index_path", "assets/sparserecon-index.json"),
            index_sha256=getattr(config, "index_sha256", None),
            gt25_path=getattr(config, "gt25_path", "assets/gt25_test.txt"),
            gt25_sha256=getattr(config, "gt25_sha256", None),
            gt5_path=getattr(config, "gt5_path", "assets/gt5_test.txt"),
            oss_cache_dir=getattr(config, "oss_cache_dir", "/tmp/pixelfixer_oss_cache"),
            oss_config_path=getattr(config, "oss_config_path", None),
            cache_gib=float(getattr(config, "oss_cache_gib", 64.0)),
            reserve_gib=float(getattr(config, "oss_reserve_gib", 16.0)),
            level_weights=getattr(config, "level_weights", None),
            frames_per_scene=int(getattr(config, "frames_per_scene", 32)),
            working_set_size=int(getattr(config, "working_set_size", 64)),
            prefetch_threads=int(getattr(config, "prefetch_threads", 8)),
            train_view_keep_prob=float(getattr(config, "train_view_keep_prob", 0.05)),
            use_carmask=bool(getattr(config, "use_carmask", True)),
            hflip_prob=float(getattr(config, "hflip_prob", 0.5)),
            seed=config.seed,
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
        )
        collate_fn = collate_pixelfixer
    elif use_node_oss_stream or use_node_dl3dv_stream:
        pass
    else:
        raise ValueError(f"Unsupported data_source: {data_source!r}")

    is_iterable = use_node_stream or isinstance(dataset, IterableDataset)
    dataloader = None
    if not use_node_stream:
        dataloader = DataLoader(
            dataset,
            batch_size=local_batch_size,
            shuffle=not is_iterable,
            num_workers=config.num_workers,
            pin_memory=True,
            persistent_workers=config.num_workers > 0,
            drop_last=True,
            collate_fn=collate_fn,
        )

    model = build_model(config)
    ema = copy.deepcopy(model).to(accelerator.device).eval().requires_grad_(False)
    discriminator = None
    if config.use_dino_gan:
        discriminator = MultiLayerDinoDiscriminator(
            feature_dim=config.encoder_dim,
            num_layers=len(config.encoder_layers),
            hidden_ratio=config.dino_gan_hidden_ratio,
            max_hidden=config.dino_gan_max_hidden,
            real_label=config.dino_gan_real_label,
        ).to(accelerator.device)
    encoder = load_dinov2(
        config.encoder_type,
        accelerator.device,
        repository=config.dinov2_repository,
        checkpoint=config.dinov2_checkpoint,
    )
    flow = build_flow(config, accelerator)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=tuple(config.adam_betas),
        weight_decay=config.weight_decay,
        eps=config.adam_epsilon,
    )
    discriminator_optimizer = None
    if discriminator is not None:
        discriminator_optimizer = torch.optim.AdamW(
            discriminator.parameters(),
            lr=config.dino_gan_learning_rate,
            betas=tuple(config.adam_betas),
            weight_decay=config.weight_decay,
            eps=config.adam_epsilon,
        )
    lpips_model = None
    gt5_cfg = getattr(config, "gt5_eval", None)
    difix_cfg = getattr(config, "difix_eval", None)
    difix_enabled = isinstance(difix_cfg, dict) and bool(difix_cfg.get("enabled", False))
    if (isinstance(gt5_cfg, dict) and gt5_cfg.get("enabled", False)) or difix_enabled:
        from pixelfixer.metrics import DEFAULT_LPIPS_WEIGHTS_DIR, OfflineAlexLPIPS

        lpips_weights_dir = DEFAULT_LPIPS_WEIGHTS_DIR
        if isinstance(gt5_cfg, dict) and gt5_cfg.get("enabled", False):
            lpips_weights_dir = gt5_cfg.get("lpips_weights_dir", DEFAULT_LPIPS_WEIGHTS_DIR)
        elif difix_enabled:
            lpips_weights_dir = difix_cfg.get("lpips_weights_dir", DEFAULT_LPIPS_WEIGHTS_DIR)
        lpips_model = OfflineAlexLPIPS(lpips_weights_dir).to(accelerator.device)
    accelerator.register_for_checkpointing(ema)
    # Note: do NOT pass step-based LR schedulers into accelerator.prepare();
    # AcceleratedScheduler steps `num_processes` times per call by default.
    if discriminator is None:
        if is_iterable:
            model, optimizer = accelerator.prepare(model, optimizer)
        else:
            model, optimizer, dataloader = accelerator.prepare(
                model, optimizer, dataloader
            )
    else:
        if is_iterable:
            (
                model,
                discriminator,
                optimizer,
                discriminator_optimizer,
            ) = accelerator.prepare(
                model,
                discriminator,
                optimizer,
                discriminator_optimizer,
            )
        else:
            (
                model,
                discriminator,
                optimizer,
                discriminator_optimizer,
                dataloader,
            ) = accelerator.prepare(
                model,
                discriminator,
                optimizer,
                discriminator_optimizer,
                dataloader,
            )
    base_opt = optimizer.optimizer if hasattr(optimizer, "optimizer") else optimizer
    scheduler = build_lr_scheduler(base_opt, config)
    accelerator.register_for_checkpointing(scheduler)
    discriminator_scheduler = None
    if discriminator_optimizer is not None:
        base_disc_opt = (
            discriminator_optimizer.optimizer
            if hasattr(discriminator_optimizer, "optimizer")
            else discriminator_optimizer
        )
        discriminator_scheduler = build_lr_scheduler(base_disc_opt, config)
        accelerator.register_for_checkpointing(discriminator_scheduler)

    output_dir.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        with (output_dir / "config.json").open("w") as stream:
            json.dump(vars(config), stream, indent=2)
        if config.report_to:
            accelerator.init_trackers(config.project_name, config=vars(config))

    step = 0
    resume = latest_checkpoint(output_dir) if config.resume == "latest" else None
    if config.resume and config.resume != "latest":
        resume = Path(config.resume)
    if resume:
        accelerator.load_state(resume)
        step = int(resume.name.rsplit("-", 1)[-1])
        LOGGER.info("Resumed from %s", resume)
    elif config.pretrained:
        load_pretrained(accelerator.unwrap_model(model), ema, config.pretrained)
        LOGGER.info("Loaded pretrained model from %s", config.pretrained)

    tb_writer = build_tensorboard_writer(config, output_dir, accelerator.is_main_process)
    tb_step_offset = int(getattr(config, "tensorboard_step_offset", 0) or 0)

    if use_node_oss_stream:
        from pixelfixer.oss_stream import NodeOSSDataLoader

        remaining_batches = max(0, config.max_steps - step) * int(config.gradient_accumulation_steps)
        dataloader = NodeOSSDataLoader(
            accelerator=accelerator,
            local_batch_size=local_batch_size,
            resolution=config.resolution,
            preprocess_mode=getattr(config, "preprocess_mode", "resize"),
            hflip_prob=float(getattr(config, "hflip_prob", 0.5)),
            split=getattr(config, "oss_split", "train"),
            pool_size=int(getattr(config, "oss_pool_size", 8192)),
            min_ready_pairs=int(getattr(config, "oss_min_ready_pairs", 1024)),
            num_worker_procs=int(getattr(config, "oss_worker_procs", 16)),
            threads_per_proc=int(getattr(config, "oss_threads_per_proc", 2)),
            allow_reuse=bool(getattr(config, "oss_allow_reuse", True)),
            verify_sha256=bool(getattr(config, "oss_verify_sha256", True)),
            index_path=getattr(config, "index_path", "assets/sparserecon-index.json"),
            index_sha256=getattr(config, "index_sha256", None),
            gt25_path=getattr(config, "gt25_path", "assets/gt25_test.txt"),
            gt25_sha256=getattr(config, "gt25_sha256", None),
            gt5_path=getattr(config, "gt5_path", "assets/gt5_test.txt"),
            meta_cache_dir=getattr(config, "oss_meta_cache_dir", "/tmp/pixelfixer_meta_cache"),
            oss_config_path=getattr(config, "oss_config_path", None),
            level_weights=getattr(config, "level_weights", None),
            frames_per_scene=int(getattr(config, "frames_per_scene", 16)),
            train_view_keep_prob=float(getattr(config, "train_view_keep_prob", 0.05)),
            use_carmask=bool(getattr(config, "use_carmask", True)),
            seed=config.seed,
            max_steps=remaining_batches,
        )
    elif use_node_dl3dv_stream:
        from pixelfixer.dl3dv_stream import NodeDL3DVDataLoader

        remaining_batches = max(0, config.max_steps - step) * int(config.gradient_accumulation_steps)
        dataloader = NodeDL3DVDataLoader(
            accelerator=accelerator,
            local_batch_size=local_batch_size,
            resolution=config.resolution,
            preprocess_mode=getattr(config, "preprocess_mode", "resize"),
            hflip_prob=float(getattr(config, "hflip_prob", 0.5)),
            split="train",
            cache_root=getattr(config, "dl3dv_cache_root", "/tmp/pixelfixer_dl3dv_cache"),
            inventory_path=getattr(
                config, "dl3dv_inventory_path", "assets/dl3dv_oss_inventory.json"
            ),
            split_path=getattr(
                config,
                "dl3dv_split_path",
                "assets/dl3dv_trainval_test_split_1000scenes.json",
            ),
            difix_scenes_path=getattr(
                config,
                "dl3dv_difix_scenes_path",
                "assets/dl3dv_benchmark_difix_test_scenes.txt",
            ),
            level_weights=getattr(config, "dl3dv_level_weights", None),
            pool_size=int(getattr(config, "dl3dv_pool_size", 2048)),
            min_ready_pairs=int(getattr(config, "dl3dv_min_ready_pairs", 256)),
            num_worker_procs=int(getattr(config, "dl3dv_worker_procs", 24)),
            frames_per_window=int(getattr(config, "dl3dv_frames_per_window", 8)),
            seed=config.seed,
            max_steps=remaining_batches,
        )

    progress = tqdm(
        total=config.max_steps,
        initial=step,
        disable=not accelerator.is_local_main_process,
        desc="Training",
    )
    preview_saved = False
    best_state: dict = {}
    ema_warmup = bool(getattr(config, "ema_warmup", False))
    max_ckpts = int(getattr(config, "max_checkpoints_to_keep", 0) or 0)
    log_every = int(getattr(config, "log_every", 20) or 20)
    early_log_steps = {1, 2, 5, 10, 20}
    preprocess_mode = str(getattr(config, "preprocess_mode", "letterbox"))
    t_loop_end = time.perf_counter()

    try:
        while step < config.max_steps:
            for batch in dataloader:
                t_data = (time.perf_counter() - t_loop_end) * 1000.0
                t_step_start = time.perf_counter()
                if not preview_saved:
                    if accelerator.is_main_process and config.save_first_batch:
                        save_preview(
                            batch,
                            output_dir,
                            tb_writer=tb_writer,
                            tb_step=tb_step_offset + step + 1,
                        )
                    preview_saved = True

                lq = batch["lq"] if batch["lq"].device == accelerator.device else batch["lq"].to(accelerator.device, non_blocking=True)
                hq = batch["hq"] if batch["hq"].device == accelerator.device else batch["hq"].to(accelerator.device, non_blocking=True)
                invalid_mask = batch.get("invalid_mask")
                if invalid_mask is not None and invalid_mask.device != accelerator.device:
                    invalid_mask = invalid_mask.to(accelerator.device, non_blocking=True)
                content_rects = None if preprocess_mode == "resize" else batch.get("content_rect")

                with torch.no_grad(), accelerator.autocast():
                    lq_features = extract_layers(
                        encoder,
                        lq,
                        config.encoder_layers,
                        config.encoder_input_size,
                        content_rects=content_rects,
                    )
                    hq_features = extract_layers(
                        encoder,
                        hq,
                        config.encoder_layers,
                        config.encoder_input_size,
                        content_rects=content_rects,
                    )

                accumulate_models = (model,) if discriminator is None else (model, discriminator)
                grad_norm_val = None
                with accelerator.accumulate(*accumulate_models):
                    fake_features = None

                    def dino_loss_fn(image):
                        nonlocal fake_features
                        fake_features = extract_layers(
                            encoder,
                            image,
                            config.encoder_layers,
                            config.encoder_input_size,
                            content_rects=content_rects,
                        )
                        return fake_features

                    loss, backward_loss, _ = flow.loss_fm(
                        model,
                        lq,
                        hq,
                        lq_features,
                        invalid_mask=invalid_mask,
                        z_hq=hq_features,
                        dino_loss_fn=dino_loss_fn,
                    )
                    generator_gan_loss = None
                    discriminator_real_loss = None
                    discriminator_fake_loss = None
                    if discriminator is not None:
                        if fake_features is None:
                            raise RuntimeError("DINO-GAN requires use_hierar_loss=true")
                        set_requires_grad(discriminator, False)
                        generator_gan_loss = (
                            discriminator(fake_features, real=True) * config.dino_gan_loss_weight
                        )
                        backward_loss = backward_loss + generator_gan_loss

                    accelerator.backward(backward_loss)
                    if accelerator.sync_gradients:
                        gn = accelerator.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                        if gn is not None:
                            grad_norm_val = float(gn.detach().item() if hasattr(gn, "detach") else gn)
                    optimizer.step()
                    if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    if discriminator is not None:
                        set_requires_grad(discriminator, True)
                        discriminator_fake_loss = (
                            discriminator(
                                [feature.detach() for feature in as_feature_list(fake_features)],
                                real=False,
                            )
                            * config.dino_gan_loss_weight
                        )
                        discriminator_real_loss = (
                            discriminator(
                                [feature.detach() for feature in as_feature_list(hq_features)],
                                real=True,
                            )
                            * config.dino_gan_loss_weight
                        )
                        accelerator.backward(discriminator_fake_loss + discriminator_real_loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                discriminator.parameters(), config.max_grad_norm
                            )
                        discriminator_optimizer.step()
                        if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                            discriminator_scheduler.step()
                        discriminator_optimizer.zero_grad(set_to_none=True)

                if not accelerator.sync_gradients:
                    t_loop_end = time.perf_counter()
                    continue
                step += 1
                tb_step = tb_step_offset + step
                t_step_ms = (time.perf_counter() - t_step_start) * 1000.0
                progress.update(1)
                decay = effective_ema_decay(config.ema_decay, step, ema_warmup)
                update_ema(ema, accelerator.unwrap_model(model), decay)
                loss_val = float(loss.detach().item())
                lr_val = float(scheduler.get_last_lr()[0])
                logs = {"loss": loss.detach(), "lr": lr_val}
                router_loss = getattr(accelerator.unwrap_model(model), "last_dino_layer_router_loss", None)
                router_val = None if router_loss is None else float(router_loss.detach().item())
                if router_loss is not None:
                    logs["router_loss"] = router_loss.detach()
                hierar_val = None if flow.last_hierar_loss is None else float(flow.last_hierar_loss.detach().item())
                if flow.last_hierar_loss is not None:
                    logs["hierar_loss"] = flow.last_hierar_loss.detach()
                if generator_gan_loss is not None:
                    logs.update(
                        {
                            "dino_gan/generator": generator_gan_loss.detach(),
                            "dino_gan/discriminator_real": discriminator_real_loss.detach(),
                            "dino_gan/discriminator_fake": discriminator_fake_loss.detach(),
                        }
                    )
                progress.set_postfix(loss=f"{loss_val:.4f}")
                if config.report_to:
                    accelerator.log(logs, step=step)

                # Every-step TensorBoard logging (main process)
                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", loss_val, tb_step)
                    if router_val is not None:
                        tb_writer.add_scalar("train/router_loss", router_val, tb_step)
                    if hierar_val is not None:
                        tb_writer.add_scalar("train/hierar_loss", hierar_val, tb_step)
                    tb_writer.add_scalar("train/lr", lr_val, tb_step)
                    tb_writer.add_scalar("train/ema_decay", decay, tb_step)
                    if grad_norm_val is not None and math.isfinite(grad_norm_val):
                        tb_writer.add_scalar("train/grad_norm", grad_norm_val, tb_step)
                    if generator_gan_loss is not None:
                        tb_writer.add_scalar("train/gan_generator", float(generator_gan_loss.detach().item()), tb_step)
                        tb_writer.add_scalar("train/gan_disc_real", float(discriminator_real_loss.detach().item()), tb_step)
                        tb_writer.add_scalar("train/gan_disc_fake", float(discriminator_fake_loss.detach().item()), tb_step)
                    total_step_s = max(1e-6, (t_data + t_step_ms) / 1000.0)
                    tb_writer.add_scalar("perf/data_ms", t_data, tb_step)
                    tb_writer.add_scalar("perf/step_ms", t_step_ms, tb_step)
                    tb_writer.add_scalar("perf/samples_per_sec", config.global_batch_size / total_step_s, tb_step)
                    oss_stats = getattr(dataloader, "last_stats", None)
                    if oss_stats:
                        tb_writer.add_scalar("data/batch_fresh_ratio", oss_stats["batch_fresh_ratio"], tb_step)
                        tb_writer.add_scalar("data/cum_fresh_ratio", oss_stats["cum_fresh_ratio"], tb_step)
                        tb_writer.add_scalar("data/oss_pairs_per_sec", oss_stats["oss_pairs_per_sec"], tb_step)
                        tb_writer.add_scalar("data/ready_fresh", oss_stats["ready_fresh"], tb_step)
                        tb_writer.add_scalar("data/pool_filled", oss_stats["pool_filled"], tb_step)
                    if step in early_log_steps or step % log_every == 0 or step == config.max_steps:
                        tb_writer.flush()

                if accelerator.is_main_process and (
                    step in early_log_steps or step % log_every == 0 or step == config.max_steps
                ):
                    peak_gib = (
                        round(torch.cuda.max_memory_allocated(accelerator.device) / (1 << 30), 2)
                        if accelerator.device.type == "cuda"
                        else 0.0
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar("perf/peak_mem_gib", peak_gib, tb_step)
                    oss_stats = getattr(dataloader, "last_stats", None) or {}
                    row = {
                        "step": step,
                        "tb_step": tb_step,
                        "loss": round(loss_val, 5),
                        "router_loss": None if router_val is None else round(router_val, 5),
                        "hierar_loss": None if hierar_val is None else round(hierar_val, 5),
                        "lr": lr_val,
                        "ema_decay": round(decay, 6),
                        "grad_norm": None if grad_norm_val is None else round(grad_norm_val, 4),
                        "data_ms": round(t_data, 1),
                        "step_ms": round(t_step_ms, 1),
                        "peak_mem_gib": peak_gib,
                    }
                    if oss_stats:
                        row["fresh_ratio"] = round(oss_stats["cum_fresh_ratio"], 3)
                        row["oss_pps"] = round(oss_stats["oss_pairs_per_sec"], 1)
                    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(row) + "\n")
                    extra_oss = (
                        f" | oss={oss_stats['oss_pairs_per_sec']:.1f}p/s fresh={oss_stats['batch_fresh_ratio']*100:.0f}%"
                        f" pool={int(oss_stats['pool_filled'])}"
                        if oss_stats
                        else ""
                    )
                    LOGGER.info(
                        "step %d/%d | loss=%.4f router=%s hierar=%s | lr=%.2e | data=%.0fms step=%.0fms | mem=%.2fGiB%s",
                        step,
                        config.max_steps,
                        row["loss"],
                        f"{row['router_loss']:.4f}" if row["router_loss"] is not None else "-",
                        f"{row['hierar_loss']:.4f}" if row["hierar_loss"] is not None else "-",
                        row["lr"],
                        row["data_ms"],
                        row["step_ms"],
                        row["peak_mem_gib"],
                        extra_oss,
                    )

                if step % config.checkpoint_steps == 0:
                    checkpoint = output_dir / "checkpoints" / f"checkpoint-{step:08d}"
                    accelerator.save_state(checkpoint)
                    if accelerator.is_main_process:
                        weights = {
                            name: value.detach().cpu()
                            for name, value in ema.state_dict().items()
                        }
                        save_file(weights, checkpoint / "ema_model.safetensors")
                        milestones = output_dir / "milestones"
                        milestones.mkdir(parents=True, exist_ok=True)
                        save_file(weights, milestones / f"ema_step_{step:08d}.safetensors")
                        if discriminator is not None:
                            discriminator_weights = {
                                name: value.detach().cpu()
                                for name, value in accelerator.unwrap_model(
                                    discriminator
                                ).state_dict().items()
                            }
                            save_file(
                                discriminator_weights,
                                checkpoint / "dino_gan_discriminator.safetensors",
                            )
                        if max_ckpts > 0:
                            existing = sorted(
                                output_dir.glob("checkpoints/checkpoint-*"),
                                key=lambda p: int(p.name.rsplit("-", 1)[-1]),
                            )
                            for stale in existing[:-max_ckpts]:
                                shutil.rmtree(stale, ignore_errors=True)

                if config.eval_steps and step % config.eval_steps == 0:
                    evaluate(
                        config,
                        accelerator,
                        ema,
                        encoder,
                        flow,
                        step,
                        lpips_model=lpips_model,
                        best_state=best_state,
                        tb_writer=tb_writer,
                        tb_step=tb_step,
                    )
                    accelerator.wait_for_everyone()
                difix_cfg_loop = getattr(config, "difix_eval", None)
                if (
                    isinstance(difix_cfg_loop, dict)
                    and difix_cfg_loop.get("enabled", False)
                    and int(difix_cfg_loop.get("eval_steps", 5000) or 0) > 0
                    and step % int(difix_cfg_loop.get("eval_steps", 5000)) == 0
                ):
                    evaluate_difix_benchmark(
                        config,
                        accelerator,
                        ema,
                        encoder,
                        flow,
                        step,
                        lpips_model=lpips_model,
                        tb_writer=tb_writer,
                        tb_step=tb_step,
                    )
                    accelerator.wait_for_everyone()
                t_loop_end = time.perf_counter()
                if step >= config.max_steps:
                    break
    finally:
        if hasattr(dataloader, "close"):
            dataloader.close()
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()
        progress.close()
        accelerator.end_training()


if __name__ == "__main__":
    main()
