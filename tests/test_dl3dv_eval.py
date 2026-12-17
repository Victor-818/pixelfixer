"""Tests for DL3DV DiFix fast evaluator / official scorer wrapper (no training needed)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from pixelfixer.eval_difix import (
    build_difix_items,
    evaluate_difix_distributed,
    masked_metric_batch,
)

OFFICIAL_TREE = Path("/workspace/liz78@xiaopeng.com/project/ArtiFixer_difix_753543c")
SHARED = Path("/workspace/group_share/adc-sim/users/liz78")


@pytest.fixture(scope="module")
def difix_items_and_meta():
    dl3dv_dir = SHARED / "checkpoints/DL3DV-ALL-960P"
    train_ids = SHARED / "checkpoints/ArtiFixer/eval-assets/dl3dv_difix/train_ids"
    masks = SHARED / "checkpoints/ArtiFixer/eval-assets/dl3dv_difix/visibility_masks"
    recon = SHARED / "artifixer_difix_work_v1/results"
    if not all(p.exists() for p in (dl3dv_dir, train_ids, masks, recon)):
        pytest.skip("Frozen DiFix evaluation assets not mounted")
    return build_difix_items(
        train_ids_dir=train_ids,
        visibility_masks_dir=masks,
        recon_results_dir=recon,
        dl3dv_dir=dl3dv_dir,
    )


def test_difix_item_counts_and_missing_mask_disclosure(difix_items_and_meta):
    items, meta = difix_items_and_meta
    assert meta["num_scenes"] == 27
    assert meta["test_frames_total"] == 4482
    assert meta["valid_pairs"] == 4463
    assert meta["excluded_pairs"] == 19
    assert len(items) == 4463
    assert len({(it["scene"], it["frame_idx"]) for it in items}) == 4463
    assert sum(len(v["excluded_frames"]) for v in meta["per_scene"].values()) == 19
    assert sum(v["valid_pairs"] for v in meta["per_scene"].values()) == 4463
    # Sorted-test-name mask index convention: mask file name equals mask_idx
    for item in items[:20]:
        assert Path(item["mask_path"]).stem == f"{item['mask_idx']:05d}"
        assert item["gt_relpath"].startswith("images_4/")


def test_masked_metric_protocol_matches_torchmetrics():
    from torchmetrics import PeakSignalNoiseRatio
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn

    torch.manual_seed(0)
    pred = torch.rand(2, 3, 48, 64)
    gt = pred * 0.7 + torch.rand_like(pred) * 0.3
    mask = (torch.rand(2, 1, 48, 64) > 0.5).float()
    psnr_obj = PeakSignalNoiseRatio(data_range=1.0)
    psnr_vals, ssim_vals, _ = masked_metric_batch(
        pred, gt, mask, None, ssim_fn=ssim_fn, psnr_obj=psnr_obj
    )
    for i in range(2):
        pm = pred[i : i + 1] * mask[i : i + 1]
        gm = gt[i : i + 1] * mask[i : i + 1]
        assert psnr_vals[i] == pytest.approx(psnr_obj(pm, gm).item(), abs=1e-5)
        assert sum(ssim_vals) / 2 == pytest.approx(
            ssim_fn(pred * mask, gt * mask, data_range=1.0).item(), abs=1e-5
        )


class _FakeEncoder(torch.nn.Module):
    pass


class _FakeFlow:
    def sample_multistep_fm(self, model, lq, venc_fea=None, n_steps=10):
        return (lq * 0.5).clamp(-1, 1)


class _FakeLPIPS(torch.nn.Module):
    def forward(self, pred, gt):
        return (pred - gt).abs().mean(dim=(1, 2, 3))


def test_eval_difix_distributed_synthetic_layout_and_history(tmp_path, monkeypatch):
    import pixelfixer.eval_difix as eval_difix

    monkeypatch.setattr(eval_difix, "extract_layers", lambda *a, **k: None)
    scene = "s" * 64
    subdir = "1K"
    dl3dv_dir = tmp_path / "dl3dv"
    (dl3dv_dir / subdir).mkdir(parents=True)
    zip_path = dl3dv_dir / subdir / f"{scene}.zip"
    gt = (np.random.default_rng(0).random((40, 64, 3)) * 255).astype(np.uint8)
    render = (np.random.default_rng(1).random((80, 128, 3)) * 255).astype(np.uint8)
    with ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{scene}/nerfstudio/transforms.json", json.dumps({"frames": []}))
        import io

        buf = io.BytesIO()
        Image.fromarray(gt).save(buf, format="PNG")
        zf.writestr(f"{scene}/images_4/frame_00000.png", buf.getvalue())

    render_dir = tmp_path / "recon_renders"
    render_dir.mkdir()
    Image.fromarray(render).save(render_dir / "00000.png")
    mask_path = tmp_path / "mask.png"
    Image.fromarray((np.random.default_rng(2).random((40, 64)) * 3).astype(np.uint8)).save(
        mask_path
    )

    items = [
        {
            "scene": scene,
            "scene_idx": 0,
            "subdir": subdir,
            "frame_idx": 0,
            "mask_idx": 0,
            "render_path": str(render_dir / "00000.png"),
            "mask_path": str(mask_path),
            "gt_relpath": "images_4/frame_00000.png",
        }
    ]
    meta = {
        "scenes": [scene],
        "num_scenes": 1,
        "test_frames_total": 1,
        "valid_pairs": 1,
        "excluded_pairs": 0,
        "per_scene": {
            scene: {"test_frames": 1, "valid_pairs": 1, "excluded_frames": []}
        },
    }
    out_root = tmp_path / "difix_eval"
    fake_model = _FakeEncoder()
    common = dict(
        model=fake_model,
        encoder=_FakeEncoder(),
        flow=_FakeFlow(),
        lpips_model=_FakeLPIPS(),
        canvas_hw=(32, 64),
        encoder_layers=[1],
        encoder_input_size=32,
        n_steps=2,
        batch_size=2,
        device=torch.device("cpu"),
        autocast_dtype=torch.float32,
        rank=0,
        world_size=1,
        output_root=out_root,
        dl3dv_dir=str(dl3dv_dir),
        items_and_meta=(items, meta),
        verbose=False,
    )
    res10 = evaluate_difix_distributed(step=10, save_predictions=True, **common)
    assert res10["valid_pairs"] == 1
    assert res10["psnr"] is not None and res10["ssim"] is not None
    step10 = out_root / "step_00000010"
    base = step10 / scene / "frames" / "batch_0000"
    assert (base / "pred" / "00000.png").is_file()
    assert (base / "rendered" / "00000.png").is_file()
    assert (step10 / "metrics.json").is_file()
    assert (step10 / "items.json").is_file()
    with Image.open(base / "pred" / "00000.png") as im:
        assert im.size == (64, 40)
    with Image.open(base / "rendered" / "00000.png") as im:
        assert im.size == (64, 40)
    assert res10["delta_vs_previous"] is None
    res20 = evaluate_difix_distributed(step=20, save_predictions=False, **common)
    assert res20["delta_vs_previous"]["previous_step"] == 10
    assert not (out_root / "step_00000020" / scene).exists()
    lines = (out_root / "history.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[-1])["step"] == 20


def test_train_difix_hook_contract_and_final_step_save(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import train
    from pixelfixer import eval_difix

    class _Args:
        def __init__(self, config):
            self.config = config
            self.manifest = None
            self.output_dir = str(tmp_path)
            self.test_lq_dir = None
            self.test_gt_dir = None
            self.pretrained = None
            self.dinov2_repository = None
            self.dinov2_checkpoint = None
            self.max_steps = None
            self.checkpoint_steps = None
            self.eval_steps = None
            self.global_batch_size = None
            self.num_workers = None
            self.resolution = None
            self.tb_step_offset = None

    cfg_a = train.load_config(
        _Args("configs/drive/pixfixer_s_dl3dv_stage1a_416x240_1x8ppu.yaml")
    )
    assert cfg_a.data_source == "dl3dv_h5_stream"
    assert cfg_a.gt5_eval == {"enabled": False}
    assert cfg_a.difix_eval["enabled"] is True
    assert cfg_a.max_steps == 5000

    captured = {}

    def _fake_eval(*args, **kwargs):
        captured.update(kwargs)
        return {
            "step": kwargs["step"],
            "psnr": 20.0,
            "ssim": 0.6,
            "lpips": 0.4,
            "scene_mean": {"psnr": 20.0, "ssim": 0.6, "lpips": 0.4},
            "delta_vs_previous": {"previous_step": 0, "psnr": 0.1, "ssim": 0.01, "lpips": -0.01},
        }

    monkeypatch.setattr(eval_difix, "evaluate_difix_distributed", _fake_eval)
    scalars = []

    class _TB:
        def add_scalar(self, tag, value, step):
            scalars.append((tag, value, step))

        def flush(self):
            pass

    class _Accel:
        device = torch.device("cpu")
        process_index = 0
        num_processes = 1
        is_main_process = True

    cfg_a.output_dir = str(tmp_path)
    cfg_a.report_to = None
    accel = _Accel()
    model = _FakeEncoder()
    encoder = _FakeEncoder()
    flow = _FakeFlow()
    tb = _TB()
    assert (
        train.evaluate_difix_benchmark(
            cfg_a, accel, model, encoder, flow, step=4999, tb_writer=tb, tb_step=5003
        )
        is None
    )
    res = train.evaluate_difix_benchmark(
        cfg_a, accel, model, encoder, flow, step=5000, tb_writer=tb, tb_step=5004
    )
    assert res is not None
    assert captured["step"] == 5000
    assert captured["save_predictions"] is True
    assert captured["n_steps"] == 10
    assert captured["batch_size"] == 8
    assert captured["canvas_hw"] == (240, 416)
    assert captured["output_root"] == tmp_path / "difix_eval"
    assert any(tag == "val_difix/psnr" and step == 5004 for tag, _, step in scalars)
    assert any(tag == "val_difix/delta_lpips" for tag, _, _ in scalars)


def test_eval_difix_official_import_revision_and_cli_help():
    from pixelfixer import eval_difix_official as official_mod

    assert official_mod.DIFIX_REVISION == "753543c2b39090c54517b8ed59f7f7c72fffbd6d"
    if OFFICIAL_TREE.is_dir():
        assert official_mod._verify_official_revision(OFFICIAL_TREE) == official_mod.DIFIX_REVISION
    with pytest.raises(SystemExit) as exc:
        official_mod.main(["--help"])
    assert exc.value.code == 0
    if importlib.util.find_spec("torch_fidelity") is None:
        with pytest.raises(ImportError, match="torch_fidelity"):
            official_mod._check_dependencies()
