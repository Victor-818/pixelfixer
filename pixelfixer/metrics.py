"""Exact offline PSNR, SSIM, and AlexNet-LPIPS v0.1 matching DriveFixer GT5 protocol.

No external `lpips` pip package required; loads the verified offline weights:
  - alexnet-owt-7be5be79.pth
  - lpips-alex-v0.1.pth
and matches DriveFixer's lpips==0.1.4 scores to <1e-6.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as tv_models

DEFAULT_LPIPS_WEIGHTS_DIR = (
    "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
    "unified_v1_s3700_20261211/metric-weights"
)


def paired_psnr_ssim(pred: np.ndarray, gt: np.ndarray) -> dict[str, float | bool | None]:
    """Exact copy of DriveFixer evaluation/scoring.py::paired (float64 PSNR + 11x11 SSIM)."""
    if (
        pred.dtype != np.uint8
        or gt.dtype != np.uint8
        or pred.shape != gt.shape
        or pred.ndim != 3
        or pred.shape[2] != 3
    ):
        raise ValueError(f"Aligned uint8 RGB inputs required, got {pred.shape} vs {gt.shape}")
    if min(pred.shape[:2]) < 11:
        raise ValueError("SSIM requires full 11x11 support")
    x = pred.astype("float64") / 255.0
    y = gt.astype("float64") / 255.0
    mse = float(np.mean((x - y) ** 2))
    kernel = cv2.getGaussianKernel(11, 1.5)

    def blur(z: np.ndarray) -> np.ndarray:
        return cv2.sepFilter2D(z, -1, kernel, kernel)[5:-5, 5:-5]

    ux, uy = blur(x), blur(y)
    vx, vy = blur(x * x) - ux * ux, blur(y * y) - uy * uy
    cov = blur(x * y) - ux * uy
    ssim = float(
        np.mean(
            ((2 * ux * uy + 0.01**2) * (2 * cov + 0.03**2))
            / ((ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2))
        )
    )
    return {
        "psnr": None if mse == 0 else -10.0 * math.log10(mse),
        "ssim": ssim,
        "exact_match": mse == 0,
    }


class OfflineAlexLPIPS(nn.Module):
    """Pure-PyTorch LPIPS(net='alex', version='0.1') using verified offline weights."""

    def __init__(self, weights_dir: str | Path = DEFAULT_LPIPS_WEIGHTS_DIR) -> None:
        super().__init__()
        wdir = Path(weights_dir)
        alex_path = wdir / "alexnet-owt-7be5be79.pth"
        lin_path = wdir / "lpips-alex-v0.1.pth"
        if not alex_path.is_file():
            raise FileNotFoundError(f"AlexNet weights not found: {alex_path}")
        if not lin_path.is_file():
            raise FileNotFoundError(f"LPIPS Alex v0.1 weights not found: {lin_path}")

        backbone = tv_models.alexnet(weights=None)
        backbone.load_state_dict(torch.load(alex_path, map_location="cpu", weights_only=True))
        feats = backbone.features
        self.slices = nn.ModuleList(
            [
                nn.Sequential(*[feats[i] for i in range(0, 2)]),
                nn.Sequential(*[feats[i] for i in range(2, 5)]),
                nn.Sequential(*[feats[i] for i in range(5, 8)]),
                nn.Sequential(*[feats[i] for i in range(8, 10)]),
                nn.Sequential(*[feats[i] for i in range(10, 12)]),
            ]
        )

        lin_state = torch.load(lin_path, map_location="cpu", weights_only=True)
        self.lin_weights = nn.ParameterList(
            [nn.Parameter(lin_state[f"lin{i}.model.1.weight"].float(), requires_grad=False) for i in range(5)]
        )
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def _extract(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = (x - self.shift) / self.scale
        outs = []
        for sl in self.slices:
            h = sl(h)
            norm = torch.sqrt(torch.sum(h * h, dim=1, keepdim=True) + 1e-10)
            outs.append(h / norm)
        return outs

    @torch.no_grad()
    def forward(self, pred_neg1_1: torch.Tensor, gt_neg1_1: torch.Tensor) -> torch.Tensor:
        """Compute per-sample LPIPS in FP32 (returns shape [B])."""
        x = pred_neg1_1.float()
        y = gt_neg1_1.float()
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            fx = self._extract(x)
            fy = self._extract(y)
            total = None
            for a, b, w in zip(fx, fy, self.lin_weights):
                diff = (a - b) ** 2
                score = F.conv2d(diff, w).mean(dim=(1, 2, 3))
                total = score if total is None else (total + score)
            assert total is not None
            return total
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    @torch.no_grad()
    def score_uint8_batch(self, preds_u8: list[np.ndarray], gts_u8: list[np.ndarray], device: torch.device) -> list[float]:
        """Score a batch of same-shape HxWx3 uint8 RGB pairs."""
        p = torch.from_numpy(np.stack(preds_u8, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)
        g = torch.from_numpy(np.stack(gts_u8, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)
        return self.forward(p, g).cpu().tolist()
