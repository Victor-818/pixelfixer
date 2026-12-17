"""Fast distributed DiFix/DL3DV masked benchmark evaluator for PixelFixer.

Official protocol reference (read-only):
  - /workspace/liz78@xiaopeng.com/project/ArtiFixer_difix_753543c
  - H3fixer/scripts/score_h3_difix_mask_subset.py

Benchmark facts (verified against the official helpers):
  - 27 scenes in assets/dl3dv_benchmark_difix_test_scenes.txt
  - 4,482 official test frames (all remapped compact frames minus difix_train_ids)
  - 4,463 test frames have visibility masks; 19 frames are excluded and disclosed
  - GT = DL3DV-ALL-960P/<subdir>/<scene>.zip images_4/... (remapped frame space)
  - Input renders = frozen ArtiFixer reconstruction renders (ours_30000/renders)
  - Visibility masks indexed by sorted test frame basename -> mask index, threshold >= 1

Masked metric definition follows official MetricSuite.update_masked:
  pred_m = pred * mask, gt_m = gt * mask on full 960x540 canvas (float [0, 1]),
  then PSNR/SSIM (torchmetrics, official formulas) and LPIPS on the masked images.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist

from pixrestore.vision import extract_layers
from .geometry import normalize_canvas_hw, resize_image

DEFAULT_SCENE_LIST = "assets/dl3dv_benchmark_difix_test_scenes.txt"
DEFAULT_REMAP_PATH = "assets/dl3dv_difix_frame_remap.json"

SHARED_ROOT = Path("/workspace/group_share/adc-sim/users/liz78")
DEFAULT_TRAIN_IDS_DIR = (
    SHARED_ROOT / "checkpoints/ArtiFixer/eval-assets/dl3dv_difix/train_ids"
)
DEFAULT_VISIBILITY_MASKS_DIR = (
    SHARED_ROOT / "checkpoints/ArtiFixer/eval-assets/dl3dv_difix/visibility_masks"
)
DEFAULT_RECON_RESULTS_DIR = SHARED_ROOT / "artifixer_difix_work_v1/results"
DEFAULT_DL3DV_DIR = SHARED_ROOT / "checkpoints/DL3DV-ALL-960P"
DEFAULT_LPIPS_WEIGHTS_DIR = (
    SHARED_ROOT
    / "drivefixer_runs/evaluation/unified_v1_s3700_20261211/metric-weights"
)

RECON_EVAL_DIRNAME = "difix_split_reconstruction_eval"
RECON_SUBDIR = "difix_split_reconstruction"
RECON_CHECKPOINT = "30000"
MASK_SUBDIR = "visibility_median_count"
TRAIN_IDS_FILENAME = "difix_train_ids.json"
BATCH_DIRNAME = "batch_0000"

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_asset_path(path: str | Path) -> Path:
    """Resolve relative asset paths against cwd first, then the project root."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    candidate = PROJECT_ROOT / p
    return candidate if candidate.exists() else p


def read_scene_list(path: str | Path) -> list[str]:
    path = _resolve_asset_path(path)
    scenes = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            scenes.append(line)
    if not scenes:
        raise ValueError(f"Empty scene list: {path}")
    return scenes


def load_frame_remap(path: str | Path) -> dict[str, set[str]]:
    data = json.loads(_resolve_asset_path(path).read_text(encoding="utf-8"))
    scenes = data.get("scenes", {})
    if not isinstance(scenes, dict):
        raise ValueError(f"{path} must contain a 'scenes' mapping")
    remap: dict[str, set[str]] = {}
    for scene_id, meta in scenes.items():
        dropped = meta.get("dropped_file_basenames", [])
        if not isinstance(dropped, list) or not all(isinstance(n, str) for n in dropped):
            raise ValueError(f"Invalid dropped_file_basenames for {scene_id}")
        remap[scene_id] = set(dropped)
    return remap


def _zip_scene_root(names: set[str], scene: str) -> str:
    candidates = [
        (f"{scene}/nerfstudio/transforms.json", scene),
        (f"{scene}/transforms.json", scene),
        ("nerfstudio/transforms.json", ""),
        ("transforms.json", ""),
    ]
    for member, root in candidates:
        if member in names:
            return root
    formatted = "\n  ".join(member for member, _ in candidates)
    raise FileNotFoundError(
        f"transforms.json not found in scene {scene} zip. Tried:\n  {formatted}"
    )


def load_zip_transforms(zip_path: str | Path, scene: str) -> dict:
    with ZipFile(str(zip_path), "r") as zf:
        root = _zip_scene_root(set(zf.namelist()), scene)
        member = f"{root}/nerfstudio/transforms.json" if root else "nerfstudio/transforms.json"
        if member not in zf.namelist():
            member = f"{root}/transforms.json" if root else "transforms.json"
        return json.loads(zf.read(member))


def apply_frame_remap(
    transforms: dict, scene: str, remap: dict[str, set[str]]
) -> dict:
    """Drop DL3DV-ALL-960P frames absent from the compact DiFix frame list (idempotent)."""
    dropped = remap.get(scene)
    if not dropped:
        return transforms
    frames = transforms.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"Scene {scene} transforms must contain a frames list")
    basenames = [os.path.basename(frame["file_path"]) for frame in frames]
    present = dropped & set(basenames)
    if not present:
        return transforms
    if present != dropped:
        missing = sorted(dropped - present)
        raise ValueError(f"Scene {scene} has a partial DiFix frame-remap match; missing {missing}")
    filtered = [
        frame
        for frame, name in zip(frames, basenames, strict=True)
        if name not in dropped
    ]
    return {**transforms, "frames": filtered}


def downsampled_image_path(file_path: str, downsample_factor: int | float = 4) -> str:
    normalized = file_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if float(downsample_factor) == 1.0:
        return normalized
    factor = int(downsample_factor)
    if float(factor) != float(downsample_factor):
        raise ValueError(f"downsample_factor must be integer or 1.0, got {downsample_factor}")
    target = f"images_{factor}"
    parts = normalized.split("/")
    for index, part in enumerate(parts):
        if part == target:
            return normalized
        if part == "images":
            parts[index] = target
            return "/".join(parts)
    raise ValueError(f"Expected an images/ component in frame path: {file_path}")


def load_scene_subdirs(dl3dv_dir: str | Path) -> dict[str, str]:
    """Map scene_id -> DL3DV subdir from staging metadata (fallback: split json)."""
    dl3dv_dir = Path(dl3dv_dir)
    manifest_path = dl3dv_dir / ".download-manifest.json"
    mapping: dict[str, str] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("files", []):
            rel = entry.get("path", "")
            if not rel.endswith(".zip") or "/" not in rel:
                continue
            subdir, name = rel.split("/", 1)
            mapping[name[: -len(".zip")]] = subdir
    if mapping:
        return mapping
    split_path = _resolve_asset_path("assets/dl3dv_trainval_test_split_1000scenes.json")
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        for bucket in ("test", "trainval"):
            for scene_id, recons in split.get(bucket, {}).items():
                for recon in recons or []:
                    if "subdir" in recon:
                        mapping[scene_id] = recon["subdir"]
                        break
    if not mapping:
        raise ValueError(f"Could not derive DL3DV subdirs from {dl3dv_dir} or split json")
    return mapping


def build_sorted_test_mask_index(transforms: dict, test_indices: set[int]) -> dict[int, int]:
    """Map frame index -> compact mask id (sorted test frame basenames)."""
    test_frames = []
    for frame_idx, frame in enumerate(transforms["frames"]):
        if frame_idx not in test_indices:
            continue
        test_frames.append((frame_idx, os.path.basename(frame["file_path"])))
    test_frames.sort(key=lambda item: item[1])
    return {frame_idx: mask_idx for mask_idx, (frame_idx, _) in enumerate(test_frames)}


def find_recon_renders_dir(
    recon_results_dir: str | Path,
    scene: str,
    *,
    recon_subdir: str = RECON_SUBDIR,
    checkpoint: str = RECON_CHECKPOINT,
) -> Path:
    root = Path(recon_results_dir)
    candidates = [
        root / RECON_EVAL_DIRNAME / scene / recon_subdir / scene / f"ours_{checkpoint}" / "renders",
        root / scene / recon_subdir / scene / f"ours_{checkpoint}" / "renders",
        root / RECON_EVAL_DIRNAME / scene / recon_subdir / f"ours_{checkpoint}" / "renders",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    scene_root = root / RECON_EVAL_DIRNAME / scene
    if scene_root.is_dir():
        for candidate in sorted(scene_root.glob(f"*/*/ours_{checkpoint}/renders")):
            if candidate.is_dir():
                return candidate
    raise FileNotFoundError(f"Missing DiFix reconstruction renders for scene {scene} under {root}")


def build_difix_items(
    *,
    scene_list: str | Path = DEFAULT_SCENE_LIST,
    remap_path: str | Path = DEFAULT_REMAP_PATH,
    train_ids_dir: str | Path = DEFAULT_TRAIN_IDS_DIR,
    visibility_masks_dir: str | Path = DEFAULT_VISIBILITY_MASKS_DIR,
    recon_results_dir: str | Path = DEFAULT_RECON_RESULTS_DIR,
    dl3dv_dir: str | Path = DEFAULT_DL3DV_DIR,
    recon_subdir: str = RECON_SUBDIR,
    checkpoint: str = RECON_CHECKPOINT,
) -> tuple[list[dict], dict]:
    """Build the available-mask DiFix evaluation items over all 27 scenes."""
    scenes = read_scene_list(scene_list)
    remap = load_frame_remap(remap_path)
    subdirs = load_scene_subdirs(dl3dv_dir)
    train_ids_dir = Path(train_ids_dir)
    visibility_masks_dir = Path(visibility_masks_dir)
    dl3dv_dir = Path(dl3dv_dir)

    items: list[dict] = []
    per_scene: dict[str, dict] = {}
    total_test_frames = 0
    total_excluded = 0
    for scene_idx, scene in enumerate(scenes):
        if scene not in subdirs:
            raise KeyError(f"Scene {scene} missing from DL3DV subdir map")
        subdir = subdirs[scene]
        transforms = apply_frame_remap(
            load_zip_transforms(dl3dv_dir / subdir / f"{scene}.zip", scene), scene, remap
        )
        frames = transforms["frames"]
        n_frames = len(frames)
        train_path = train_ids_dir / scene / TRAIN_IDS_FILENAME
        train_ids = set(json.loads(train_path.read_text(encoding="utf-8")))
        if any(i < 0 or i >= n_frames for i in train_ids):
            raise ValueError(f"Train IDs exceed remapped frame count for {scene}")
        test_indices = set(range(n_frames)) - train_ids
        mask_index = build_sorted_test_mask_index(transforms, test_indices)
        renders_dir = find_recon_renders_dir(
            recon_results_dir, scene, recon_subdir=recon_subdir, checkpoint=checkpoint
        )
        render_ids = sorted(int(p.stem) for p in renders_dir.glob("*.png"))
        if len(render_ids) != n_frames or render_ids != list(range(n_frames)):
            raise ValueError(
                f"Reconstruction renders mismatch for {scene}: {len(render_ids)} renders vs "
                f"{n_frames} remapped frames"
            )
        kept = 0
        skipped: list[dict] = []
        for frame_idx in sorted(test_indices):
            mask_idx = mask_index[frame_idx]
            mask_path = (
                visibility_masks_dir / scene / MASK_SUBDIR / f"{mask_idx:05d}.png"
            )
            if not mask_path.is_file():
                skipped.append({"frame_idx": frame_idx, "mask_idx": mask_idx})
                continue
            render_path = renders_dir / f"{frame_idx:05d}.png"
            if not render_path.is_file():
                raise FileNotFoundError(f"Missing reconstruction render: {render_path}")
            gt_relpath = downsampled_image_path(frames[frame_idx]["file_path"], 4)
            items.append(
                {
                    "scene": scene,
                    "scene_idx": scene_idx,
                    "subdir": subdir,
                    "frame_idx": int(frame_idx),
                    "mask_idx": int(mask_idx),
                    "render_path": str(render_path),
                    "mask_path": str(mask_path),
                    "gt_relpath": gt_relpath,
                }
            )
            kept += 1
        total_test_frames += len(test_indices)
        total_excluded += len(skipped)
        per_scene[scene] = {
            "subdir": subdir,
            "transforms_frames": n_frames,
            "train_frames": len(train_ids),
            "test_frames": len(test_indices),
            "valid_pairs": kept,
            "excluded_frames": skipped,
        }
    meta = {
        "scenes": scenes,
        "num_scenes": len(scenes),
        "test_frames_total": total_test_frames,
        "valid_pairs": len(items),
        "excluded_pairs": total_excluded,
        "excluded_reason": "missing_visibility_mask",
        "mask_threshold": ">=1",
        "remap_path": str(remap_path),
        "scene_list": str(scene_list),
        "per_scene": per_scene,
    }
    return items, meta


def load_scene_gt_bytes(
    dl3dv_dir: str | Path, subdir: str, scene: str, relpaths: list[str]
) -> dict[str, bytes]:
    zip_path = Path(dl3dv_dir) / subdir / f"{scene}.zip"
    with ZipFile(str(zip_path), "r") as zf:
        root = _zip_scene_root(set(zf.namelist()), scene)
        out: dict[str, bytes] = {}
        for rel in relpaths:
            member = f"{root}/{rel}" if root else rel
            out[rel] = zf.read(member)
        return out


def _decode_rgb_bytes(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB")).copy()


def _read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def _load_mask_numpy(mask_path: str | Path, height: int, width: int) -> np.ndarray:
    resample_nearest = getattr(Image, "Resampling", Image).NEAREST
    with Image.open(mask_path) as image:
        mask = image.convert("L").resize((width, height), resample_nearest)
        arr = np.asarray(mask)
    return (arr >= 1).astype(np.float32)


def _resize_uint8_official(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Official exporter bilinear float resize then uint8 rounding."""
    tensor = (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .div_(255.0)
    )
    if tuple(tensor.shape[-2:]) != (height, width):
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return (
        (tensor.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    )


def masked_metric_batch(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    lpips_model,
    *,
    ssim_fn=None,
    psnr_obj=None,
) -> tuple[list[float | None], list[float], list[float]]:
    """Masked PSNR/SSIM/LPIPS for a batch of [B,3,H,W] float [0,1] tensors.

    Matches official MetricSuite.update_masked: images are multiplied by the binary
    visibility mask before all metrics (zero background shared by pred/GT).
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch pred={pred.shape} gt={gt.shape}")
    if mask.shape[0] != pred.shape[0] or mask.shape[-2:] != pred.shape[-2:]:
        raise ValueError(f"Mask shape {mask.shape} incompatible with pred {pred.shape}")
    pred_m = pred.float() * mask.float()
    gt_m = gt.float() * mask.float()
    bsz = pred_m.shape[0]

    psnr_vals: list[float | None] = []
    if psnr_obj is not None:
        for idx in range(bsz):
            value = float(psnr_obj(pred_m[idx : idx + 1], gt_m[idx : idx + 1]).detach().cpu().item())
            psnr_vals.append(None if not np.isfinite(value) else value)
    else:
        mse = (pred_m - gt_m).square().flatten(1).mean(dim=1)
        for idx in range(bsz):
            m = float(mse[idx].item())
            psnr_vals.append(None if m <= 0 else float(-10.0 * np.log10(m)))

    if ssim_fn is not None:
        ssim_batch = float(ssim_fn(pred_m, gt_m, data_range=1.0).detach().cpu().item())
        ssim_vals = [ssim_batch] * bsz  # torchmetrics elementwise_mean averages per-frame SSIM
    else:
        ssim_vals = [
            float(psnr_ssim_fallback(pred_m[idx].cpu().numpy(), gt_m[idx].cpu().numpy())["ssim"])
            for idx in range(bsz)
        ]

    if lpips_model is None:
        lpips_vals = [float("nan")] * bsz
    else:
        lp = lpips_model(pred_m * 2.0 - 1.0, gt_m * 2.0 - 1.0)
        lpips_vals = [float(v) for v in lp.detach().cpu().tolist()]
    return psnr_vals, ssim_vals, lpips_vals


def psnr_ssim_fallback(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> dict[str, float]:
    """Float fallback SSIM matching 11x11 Gaussian DriveFixer/original formula (valid conv)."""
    x = pred_hwc.astype(np.float64)
    y = gt_hwc.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)

    def blur(z: np.ndarray) -> np.ndarray:
        return cv2.sepFilter2D(z, -1, kernel, kernel, borderType=cv2.BORDER_REFLECT)[5:-5, 5:-5]

    ux, uy = blur(x), blur(y)
    vx, vy = blur(x * x) - ux * ux, blur(y * y) - uy * uy
    cov = blur(x * y) - ux * uy
    ssim = float(
        np.mean(
            ((2 * ux * uy + 0.01**2) * (2 * cov + 0.03**2))
            / ((ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2))
        )
    )
    mse = float(np.mean((x - y) ** 2))
    return {"ssim": ssim, "psnr": None if mse <= 0 else float(-10.0 * np.log10(mse))}


@torch.no_grad()
def evaluate_difix_distributed(
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    flow,
    lpips_model,
    *,
    canvas_hw: int | tuple[int, int] | list[int],
    preprocess_mode: str = "resize",
    encoder_layers: list[int],
    encoder_input_size: int,
    n_steps: int = 10,
    batch_size: int = 8,
    device: torch.device | str,
    autocast_dtype: torch.dtype = torch.bfloat16,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
    output_root: str | Path,
    step: int,
    save_predictions: bool = False,
    scene_list: str | Path = DEFAULT_SCENE_LIST,
    remap_path: str | Path = DEFAULT_REMAP_PATH,
    train_ids_dir: str | Path = DEFAULT_TRAIN_IDS_DIR,
    visibility_masks_dir: str | Path = DEFAULT_VISIBILITY_MASKS_DIR,
    recon_results_dir: str | Path = DEFAULT_RECON_RESULTS_DIR,
    dl3dv_dir: str | Path = DEFAULT_DL3DV_DIR,
    recon_subdir: str = RECON_SUBDIR,
    checkpoint: str = RECON_CHECKPOINT,
    items_and_meta: tuple[list[dict], dict] | None = None,
    verbose: bool = True,
) -> dict:
    """Distributed masked DiFix evaluation over the 4,463 available-mask test frames."""
    t_start = time.perf_counter()
    device = torch.device(device)
    if isinstance(canvas_hw, (int, np.integer)):
        canvas_hw = (int(canvas_hw), int(canvas_hw))
    else:
        canvas_hw = normalize_canvas_hw(canvas_hw)
    if preprocess_mode != "resize":
        raise ValueError(f"eval_difix supports preprocess_mode='resize' only, got {preprocess_mode!r}")

    if items_and_meta is None:
        items, meta = build_difix_items(
            scene_list=scene_list,
            remap_path=remap_path,
            train_ids_dir=train_ids_dir,
            visibility_masks_dir=visibility_masks_dir,
            recon_results_dir=recon_results_dir,
            dl3dv_dir=dl3dv_dir,
            recon_subdir=recon_subdir,
            checkpoint=checkpoint,
        )
    else:
        items, meta = items_and_meta
    scenes: list[str] = list(meta["scenes"])
    per_scene_meta = meta["per_scene"]

    try:
        from torchmetrics import PeakSignalNoiseRatio
        from torchmetrics.functional import structural_similarity_index_measure as _ssim_fn

        psnr_obj = PeakSignalNoiseRatio(data_range=1.0).to(device)
        ssim_fn = _ssim_fn
        metric_backend = "torchmetrics_masked_official_formula"
    except Exception:  # pragma: no cover - torchmetrics is installed on training nodes
        psnr_obj = None
        ssim_fn = None
        metric_backend = "float_fallback"

    output_root = Path(output_root)
    step_dir = output_root / f"step_{step:08d}"

    scene_items: dict[str, list[dict]] = {scene: [] for scene in scenes}
    for item in items:
        scene_items[item["scene"]].append(item)

    n_scenes = len(scenes)
    psnr_sum = torch.zeros(n_scenes, dtype=torch.float64, device=device)
    ssim_sum = torch.zeros(n_scenes, dtype=torch.float64, device=device)
    lpips_sum = torch.zeros(n_scenes, dtype=torch.float64, device=device)
    counts = torch.zeros(n_scenes, dtype=torch.int64, device=device)

    cv2.setNumThreads(1)
    was_training = model.training
    model.eval()
    prev_rng = torch.get_rng_state()
    prev_cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(int(seed) + int(rank))
    if device.type == "cuda":
        torch.cuda.manual_seed(int(seed) + int(rank))

    try:
        for scene_idx, scene in enumerate(scenes):
            all_scene_items = scene_items[scene]
            my_items = all_scene_items[rank::world_size] if world_size > 1 else all_scene_items
            if not my_items:
                continue
            relpaths = sorted({item["gt_relpath"] for item in my_items})
            gt_bytes = load_scene_gt_bytes(dl3dv_dir, my_items[0]["subdir"], scene, relpaths)
            for start in range(0, len(my_items), batch_size):
                chunk = my_items[start : start + batch_size]
                lq_tensors: list[torch.Tensor] = []
                records: list[dict] = []
                for item in chunk:
                    render_rgb = _read_rgb(item["render_path"])
                    lq_canvas, _, _ = resize_image(render_rgb, canvas_hw)
                    gt_rgb = _decode_rgb_bytes(gt_bytes[item["gt_relpath"]])
                    th, tw = gt_rgb.shape[:2]
                    gt_t = (
                        torch.from_numpy(np.ascontiguousarray(gt_rgb))
                        .permute(2, 0, 1)
                        .float()
                        .div_(255.0)
                    )
                    mask_t = torch.from_numpy(_load_mask_numpy(item["mask_path"], th, tw)).unsqueeze(0)
                    lq_tensors.append(lq_canvas)
                    records.append(
                        {
                            "item": item,
                            "render_rgb": render_rgb if save_predictions else None,
                            "gt": gt_t,
                            "mask": mask_t,
                            "size": (th, tw),
                        }
                    )
                lq_batch = torch.stack(lq_tensors, dim=0).to(device, non_blocking=True)
                autocast_enabled = device.type == "cuda" and autocast_dtype != torch.float32
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_enabled,
                ):
                    feats = extract_layers(
                        encoder, lq_batch, encoder_layers, encoder_input_size
                    )
                    restored = flow.sample_multistep_fm(
                        model,
                        lq_batch,
                        venc_fea=feats,
                        n_steps=int(n_steps),
                    )
                preds_canvas = (
                    restored.float()
                    .add(1.0)
                    .mul(127.5)
                    .clamp(0, 255)
                    .byte()
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )

                # Group by target size for batched masked metrics (normally all identical)
                by_size: dict[tuple[int, int], list[int]] = {}
                for idx, rec in enumerate(records):
                    by_size.setdefault(rec["size"], []).append(idx)
                for (th, tw), indices in by_size.items():
                    pred_list = []
                    gt_list = []
                    mask_list = []
                    for idx in indices:
                        p_u8 = cv2.resize(
                            preds_canvas[idx], (tw, th), interpolation=cv2.INTER_CUBIC
                        )
                        p_t = (
                            torch.from_numpy(np.ascontiguousarray(p_u8))
                            .permute(2, 0, 1)
                            .float()
                            .div_(255.0)
                        )
                        pred_list.append(p_t)
                        gt_list.append(records[idx]["gt"])
                        mask_list.append(records[idx]["mask"])
                    pred_b = torch.stack(pred_list, dim=0).to(device)
                    gt_b = torch.stack(gt_list, dim=0).to(device)
                    mask_b = torch.stack(mask_list, dim=0).to(device)
                    psnr_vals, ssim_vals, lpips_vals = masked_metric_batch(
                        pred_b,
                        gt_b,
                        mask_b,
                        lpips_model,
                        ssim_fn=ssim_fn,
                        psnr_obj=psnr_obj,
                    )
                    for i_local, v_psnr, v_ssim, v_lpips in zip(
                        indices, psnr_vals, ssim_vals, lpips_vals
                    ):
                        psnr_sum[scene_idx] += float(v_psnr or 0.0)
                        ssim_sum[scene_idx] += float(v_ssim)
                        lpips_sum[scene_idx] += float(v_lpips)
                        counts[scene_idx] += 1

                if save_predictions:
                    pred_dir = step_dir / scene / "frames" / BATCH_DIRNAME / "pred"
                    render_dir = step_dir / scene / "frames" / BATCH_DIRNAME / "rendered"
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    render_dir.mkdir(parents=True, exist_ok=True)
                    for idx, rec in enumerate(records):
                        item = rec["item"]
                        th, tw = rec["size"]
                        frame_name = f"{int(item['frame_idx']):05d}.png"
                        p_u8 = cv2.resize(
                            preds_canvas[idx], (tw, th), interpolation=cv2.INTER_CUBIC
                        )
                        Image.fromarray(np.ascontiguousarray(p_u8)).save(pred_dir / frame_name)
                        render_u8 = _resize_uint8_official(rec["render_rgb"], th, tw)
                        Image.fromarray(np.ascontiguousarray(render_u8)).save(
                            render_dir / frame_name
                        )
    finally:
        torch.set_rng_state(prev_rng)
        if prev_cuda_rng is not None:
            torch.cuda.set_rng_state(prev_cuda_rng, device)
        model.train(was_training)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(psnr_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(ssim_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(lpips_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    psnr_np = psnr_sum.detach().cpu().numpy()
    ssim_np = ssim_sum.detach().cpu().numpy()
    lpips_np = lpips_sum.detach().cpu().numpy()
    counts_np = counts.detach().cpu().numpy()

    per_scene: dict[str, dict] = {}
    scene_psnr, scene_ssim, scene_lpips = [], [], []
    total_count = int(counts_np.sum())
    for idx, scene in enumerate(scenes):
        n = int(counts_np[idx])
        scene_info = {
            "frames": n,
            "test_frames": per_scene_meta[scene]["test_frames"],
            "excluded_frames": len(per_scene_meta[scene]["excluded_frames"]),
            "psnr": float(psnr_np[idx] / n) if n else None,
            "ssim": float(ssim_np[idx] / n) if n else None,
            "lpips": float(lpips_np[idx] / n) if n else None,
        }
        per_scene[scene] = scene_info
        if n:
            scene_psnr.append(scene_info["psnr"])
            scene_ssim.append(scene_info["ssim"])
            scene_lpips.append(scene_info["lpips"])

    frame_mean = {
        "psnr": float(psnr_np.sum() / total_count) if total_count else None,
        "ssim": float(ssim_np.sum() / total_count) if total_count else None,
        "lpips": float(lpips_np.sum() / total_count) if total_count else None,
    }
    scene_mean = {
        "psnr": float(np.mean(scene_psnr)) if scene_psnr else None,
        "ssim": float(np.mean(scene_ssim)) if scene_ssim else None,
        "lpips": float(np.mean(scene_lpips)) if scene_lpips else None,
    }
    elapsed_s = round(time.perf_counter() - t_start, 2)
    result = {
        "step": int(step),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "valid_pairs": total_count,
        "test_frames_total": int(meta["test_frames_total"]),
        "excluded_pairs": int(meta["test_frames_total"] - total_count),
        "excluded_reason": "missing_visibility_mask",
        "num_scenes": int(len(scenes)),
        "n_steps": int(n_steps),
        "elapsed_s": elapsed_s,
        "psnr": frame_mean["psnr"],
        "ssim": frame_mean["ssim"],
        "lpips": frame_mean["lpips"],
        "frame_mean": frame_mean,
        "scene_mean": scene_mean,
        "per_scene": per_scene,
        "protocol": {
            "name": "official_difix_masked_available_mask_subset",
            "complete_official_benchmark": False,
            "mask_threshold": ">=1",
            "masked_definition": "pred*mask vs gt*mask full canvas",
            "psnr_ssim_backend": metric_backend,
            "lpips_backend": "offline_alex_v0.1",
            "canvas_hw": list(canvas_hw),
            "target_size_note": "images_4 GT size (960x540)",
        },
        "predictions_saved": bool(save_predictions),
        "prediction_step_dir": str(step_dir) if save_predictions else None,
    }

    if rank == 0:
        output_root.mkdir(parents=True, exist_ok=True)
        history_path = output_root / "history.jsonl"
        previous = None
        if history_path.is_file():
            lines = [line for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                try:
                    previous = json.loads(lines[-1])
                except json.JSONDecodeError:
                    previous = None
        if previous is not None and previous.get("psnr") is not None:
            result["delta_vs_previous"] = {
                "previous_step": previous.get("step"),
                "psnr": None
                if result["psnr"] is None
                else result["psnr"] - previous["psnr"],
                "ssim": None
                if result["ssim"] is None
                else result["ssim"] - previous["ssim"],
                "lpips": None
                if result["lpips"] is None
                else result["lpips"] - previous["lpips"],
            }
        else:
            result["delta_vs_previous"] = None

        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "metrics.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if save_predictions:
            (step_dir / "items.json").write_text(
                json.dumps(
                    {
                        "meta": meta,
                        "items": [
                            {k: v for k, v in item.items() if k != "scene_idx"}
                            for item in items
                        ],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        if verbose:
            delta = result["delta_vs_previous"]
            dp = f" ({delta['psnr']:+.4f})" if delta and delta.get("psnr") is not None else ""
            ds = f" ({delta['ssim']:+.4f})" if delta and delta.get("ssim") is not None else ""
            dl = f" ({delta['lpips']:+.4f})" if delta and delta.get("lpips") is not None else ""
            print(
                f"[DiFix] step {step} | {result['valid_pairs']}/{result['test_frames_total']} pairs"
                f" ({result['excluded_pairs']} missing-mask excluded) | "
                f"PSNR {result['psnr']:.4f} dB{dp} | SSIM {result['ssim']:.4f}{ds} | "
                f"LPIPS {result['lpips']:.4f}{dl} | {elapsed_s:.1f}s | "
                f"{n_steps}-step",
                flush=True,
            )
    return result
