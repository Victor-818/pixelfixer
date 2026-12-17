"""Single-camera aspect-preserving letterbox and crop geometry for PixelFixer."""

from __future__ import annotations

import random
from typing import Sequence

import cv2
import numpy as np
import torch

DEFAULT_CANVAS_HW = (480, 832)


def normalize_canvas_hw(resolution: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(resolution, int):
        return (int(resolution), int(resolution))
    values = list(resolution)
    if len(values) != 2:
        raise ValueError(f"resolution must be int or [H, W], got {resolution!r}")
    return (int(values[0]), int(values[1]))


def compute_letterbox_rect(
    src_hw: tuple[int, int],
    canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW,
) -> tuple[int, int, int, int]:
    """Compute centered aspect-preserving content rectangle (x, y, w, h).

    Examples on (480, 832):
      - cam0/cam2/cam7 (1080, 1920) -> (0, 6, 832, 468)
      - cam3/cam4/cam5/cam6 (774, 968) -> (116, 0, 600, 480)
    """
    src_h, src_w = int(src_hw[0]), int(src_hw[1])
    dst_h, dst_w = int(canvas_hw[0]), int(canvas_hw[1])
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        raise ValueError(f"Invalid sizes: src_hw={src_hw}, canvas_hw={canvas_hw}")
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = min(dst_w, max(1, int(round(src_w * scale))))
    new_h = min(dst_h, max(1, int(round(src_h * scale))))
    x0 = (dst_w - new_w) // 2
    y0 = (dst_h - new_h) // 2
    return (x0, y0, new_w, new_h)


def _resize_rgb(rgb: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    dst_w, dst_h = int(size_wh[0]), int(size_wh[1])
    src_h, src_w = rgb.shape[:2]
    if (src_w, src_h) == (dst_w, dst_h):
        return rgb
    interp = cv2.INTER_AREA if (dst_w <= src_w and dst_h <= src_h) else cv2.INTER_LINEAR
    return cv2.resize(rgb, (dst_w, dst_h), interpolation=interp)


def _rgb_to_norm_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def letterbox_image(
    rgb: np.ndarray,
    canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW,
) -> tuple[torch.Tensor, tuple[int, int, int, int], torch.Tensor]:
    """Letterbox a single uint8 RGB image into neutral-zero [-1, 1] canvas.

    Returns (canvas_tensor[3,H,W], content_rect(x,y,w,h), pad_invalid_mask[1,H,W]).
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got {rgb.shape}")
    dst_h, dst_w = int(canvas_hw[0]), int(canvas_hw[1])
    x0, y0, new_w, new_h = compute_letterbox_rect((rgb.shape[0], rgb.shape[1]), (dst_h, dst_w))
    resized = _resize_rgb(rgb, (new_w, new_h))

    canvas = torch.zeros((3, dst_h, dst_w), dtype=torch.float32)
    canvas[:, y0 : y0 + new_h, x0 : x0 + new_w] = _rgb_to_norm_tensor(resized)

    invalid_mask = torch.ones((1, dst_h, dst_w), dtype=torch.float32)
    invalid_mask[:, y0 : y0 + new_h, x0 : x0 + new_w] = 0.0
    return canvas, (x0, y0, new_w, new_h), invalid_mask


def letterbox_pair(
    lq_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    *,
    carmask: np.ndarray | None = None,
    canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW,
    flip_h: bool = False,
) -> dict[str, torch.Tensor]:
    """Align (LQ, GT, optional carmask) onto a unified letterbox canvas.

    DriveFixer carmask convention: 0 = ego vehicle (invalid), 255 = valid scene.
    PixRestore invalid_mask convention: 1.0 = invalid (masked out of flow loss), 0.0 = valid.
    """
    if lq_rgb.shape != gt_rgb.shape:
        raise ValueError(f"LQ/GT shape mismatch: {lq_rgb.shape} vs {gt_rgb.shape}")
    if carmask is not None:
        if carmask.ndim == 3:
            carmask = carmask[..., 0]
        if carmask.shape[:2] != lq_rgb.shape[:2]:
            raise ValueError(
                f"Carmask shape mismatch: {carmask.shape[:2]} vs {lq_rgb.shape[:2]}"
            )

    if flip_h:
        lq_rgb = np.ascontiguousarray(lq_rgb[:, ::-1])
        gt_rgb = np.ascontiguousarray(gt_rgb[:, ::-1])
        if carmask is not None:
            carmask = np.ascontiguousarray(carmask[:, ::-1])

    lq_canvas, rect, invalid_mask = letterbox_image(lq_rgb, canvas_hw)
    gt_canvas, rect_gt, _ = letterbox_image(gt_rgb, canvas_hw)
    assert rect == rect_gt
    x0, y0, new_w, new_h = rect

    if carmask is not None:
        car_resized = cv2.resize(carmask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        ego_invalid = torch.from_numpy((car_resized == 0).astype(np.float32))
        invalid_mask[0, y0 : y0 + new_h, x0 : x0 + new_w] = torch.maximum(
            invalid_mask[0, y0 : y0 + new_h, x0 : x0 + new_w], ego_invalid
        )

    return {
        "lq": lq_canvas,
        "hq": gt_canvas,
        "invalid_mask": invalid_mask,
        "content_rect": torch.tensor([x0, y0, new_w, new_h], dtype=torch.int64),
    }


def short_edge_crop_pair(
    lq_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    *,
    carmask: np.ndarray | None = None,
    crop_size: int = 512,
    flip_h: bool = False,
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    """Optional Option-B preprocessing: aspect-preserving short-edge resize + aligned square crop."""
    if lq_rgb.shape != gt_rgb.shape:
        raise ValueError(f"LQ/GT shape mismatch: {lq_rgb.shape} vs {gt_rgb.shape}")
    if carmask is not None:
        if carmask.ndim == 3:
            carmask = carmask[..., 0]
        if carmask.shape[:2] != lq_rgb.shape[:2]:
            raise ValueError(
                f"Carmask shape mismatch: {carmask.shape[:2]} vs {lq_rgb.shape[:2]}"
            )

    src_h, src_w = lq_rgb.shape[:2]
    scale = crop_size / min(src_h, src_w)
    new_w = max(crop_size, int(round(src_w * scale)))
    new_h = max(crop_size, int(round(src_h * scale)))
    lq_rs = _resize_rgb(lq_rgb, (new_w, new_h))
    gt_rs = _resize_rgb(gt_rgb, (new_w, new_h))
    car_rs = (
        cv2.resize(carmask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        if carmask is not None
        else None
    )

    gen = rng if rng is not None else random
    left = gen.randint(0, new_w - crop_size)
    top = gen.randint(0, new_h - crop_size)
    lq_crop = lq_rs[top : top + crop_size, left : left + crop_size]
    gt_crop = gt_rs[top : top + crop_size, left : left + crop_size]
    car_crop = car_rs[top : top + crop_size, left : left + crop_size] if car_rs is not None else None

    if flip_h:
        lq_crop = np.ascontiguousarray(lq_crop[:, ::-1])
        gt_crop = np.ascontiguousarray(gt_crop[:, ::-1])
        if car_crop is not None:
            car_crop = np.ascontiguousarray(car_crop[:, ::-1])

    invalid_mask = (
        torch.from_numpy((car_crop == 0).astype(np.float32)).unsqueeze(0)
        if car_crop is not None
        else torch.zeros((1, crop_size, crop_size), dtype=torch.float32)
    )
    return {
        "lq": _rgb_to_norm_tensor(lq_crop),
        "hq": _rgb_to_norm_tensor(gt_crop),
        "invalid_mask": invalid_mask,
        "content_rect": torch.tensor([0, 0, crop_size, crop_size], dtype=torch.int64),
    }


def resize_image(
    rgb: np.ndarray,
    canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW,
) -> tuple[torch.Tensor, tuple[int, int, int, int], torch.Tensor]:
    """Directly resize a uint8 RGB image to full canvas_hw (zero letterbox borders)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got {rgb.shape}")
    dst_h, dst_w = int(canvas_hw[0]), int(canvas_hw[1])
    resized = _resize_rgb(rgb, (dst_w, dst_h))
    canvas = _rgb_to_norm_tensor(resized)
    invalid_mask = torch.zeros((1, dst_h, dst_w), dtype=torch.float32)
    return canvas, (0, 0, dst_w, dst_h), invalid_mask


def resize_pair(
    lq_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    *,
    carmask: np.ndarray | None = None,
    canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW,
    flip_h: bool = False,
) -> dict[str, torch.Tensor]:
    """Directly resize (LQ, GT, optional carmask) to full canvas_hw (100% token utilization)."""
    if lq_rgb.shape != gt_rgb.shape:
        raise ValueError(f"LQ/GT shape mismatch: {lq_rgb.shape} vs {gt_rgb.shape}")
    if carmask is not None:
        if carmask.ndim == 3:
            carmask = carmask[..., 0]
        if carmask.shape[:2] != lq_rgb.shape[:2]:
            raise ValueError(
                f"Carmask shape mismatch: {carmask.shape[:2]} vs {lq_rgb.shape[:2]}"
            )
    if flip_h:
        lq_rgb = np.ascontiguousarray(lq_rgb[:, ::-1])
        gt_rgb = np.ascontiguousarray(gt_rgb[:, ::-1])
        if carmask is not None:
            carmask = np.ascontiguousarray(carmask[:, ::-1])

    dst_h, dst_w = int(canvas_hw[0]), int(canvas_hw[1])
    lq_canvas, rect, invalid_mask = resize_image(lq_rgb, (dst_h, dst_w))
    gt_canvas, _, _ = resize_image(gt_rgb, (dst_h, dst_w))
    if carmask is not None:
        car_resized = cv2.resize(carmask, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
        invalid_mask[0] = torch.from_numpy((car_resized == 0).astype(np.float32))

    return {
        "lq": lq_canvas,
        "hq": gt_canvas,
        "invalid_mask": invalid_mask,
        "content_rect": torch.tensor(list(rect), dtype=torch.int64),
    }


def unletterbox_rgb(
    canvas_rgb: np.ndarray,
    content_rect: Sequence[int],
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Crop valid content region from letterboxed uint8 RGB canvas and optionally resize."""
    x0, y0, w, h = (int(v) for v in content_rect)
    cropped = np.ascontiguousarray(canvas_rgb[y0 : y0 + h, x0 : x0 + w])
    if target_hw is not None:
        th, tw = int(target_hw[0]), int(target_hw[1])
        if cropped.shape[:2] != (th, tw):
            interp = cv2.INTER_AREA if (tw <= w and th <= h) else cv2.INTER_CUBIC
            cropped = cv2.resize(cropped, (tw, th), interpolation=interp)
    return cropped
