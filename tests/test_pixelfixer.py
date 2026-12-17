"""Unit and integration tests for PixelFixer (SparseRecon + PixRestore-S 832x480 letterbox)."""

from __future__ import annotations

import os
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from pixelfixer.geometry import (
    compute_letterbox_rect,
    letterbox_pair,
    short_edge_crop_pair,
    unletterbox_rgb,
)
from pixelfixer.eval_gt5 import paired_psnr_ssim
from pixelfixer.oss_cache import NodeLocalOSSCache
from pixelfixer.splits import (
    DEFAULT_GT25_PATH,
    DEFAULT_GT5_PATH,
    DEFAULT_INDEX_PATH,
    assert_no_test_leakage,
    load_frozen_partition,
)
from pixrestore import LightningDiT_PixelDiffusion, PixelDiffusion
from pixrestore.vision import preprocess_dinov2


def test_frozen_partition_integrity_and_zero_leakage():
    part = load_frozen_partition(DEFAULT_INDEX_PATH, DEFAULT_GT25_PATH, DEFAULT_GT5_PATH)
    assert len(part.records) == 1000
    assert len(part.train) == 957
    assert len(part.dev) == 18
    assert len(part.test) == 25
    assert len(part.gt5) == 5
    assert set(part.gt5).issubset(set(part.test))
    assert set(part.train).isdisjoint(set(part.test))
    assert set(part.train).isdisjoint(set(part.dev))
    assert set(part.dev).isdisjoint(set(part.test))
    with pytest.raises(ValueError, match="leakage"):
        assert_no_test_leakage([part.gt5[0]], part.test)


def test_letterbox_geometry_cam0_and_cam3_exact_rects():
    assert compute_letterbox_rect((1080, 1920), (480, 832)) == (0, 6, 832, 468)
    assert compute_letterbox_rect((774, 968), (480, 832)) == (116, 0, 600, 480)

    # cam3 (774x968) with carmask (bottom 100 rows are ego=0)
    lq = np.full((774, 968, 3), 180, dtype=np.uint8)
    gt = np.full((774, 968, 3), 200, dtype=np.uint8)
    carmask = np.full((774, 968), 255, dtype=np.uint8)
    carmask[-100:, :] = 0

    sample = letterbox_pair(lq, gt, carmask=carmask, canvas_hw=(480, 832), flip_h=False)
    assert sample["lq"].shape == (3, 480, 832)
    assert sample["hq"].shape == (3, 480, 832)
    assert sample["invalid_mask"].shape == (1, 480, 832)
    assert sample["content_rect"].tolist() == [116, 0, 600, 480]

    # Left/right letterbox padding must be 0.0 in [-1, 1] and invalid_mask == 1.0
    assert torch.all(sample["lq"][:, :, :116] == 0.0)
    assert torch.all(sample["lq"][:, :, 716:] == 0.0)
    assert torch.all(sample["invalid_mask"][:, :, :116] == 1.0)
    assert torch.all(sample["invalid_mask"][:, :, 716:] == 1.0)

    # Top of valid content is valid (0.0); bottom ego carmask region is invalid (1.0)
    assert torch.all(sample["invalid_mask"][0, 10, 116:716] == 0.0)
    assert torch.all(sample["invalid_mask"][0, -10:, 116:716] == 1.0)

    # Unletterbox recovers exact valid content shape
    canvas_u8 = (
        sample["hq"].add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    )
    recovered = unletterbox_rgb(canvas_u8, sample["content_rect"].tolist())
    assert recovered.shape == (480, 600, 3)


def test_direct_resize_pair_and_carmask():
    from pixelfixer.geometry import resize_pair

    lq = np.full((774, 968, 3), 150, dtype=np.uint8)
    gt = np.full((774, 968, 3), 180, dtype=np.uint8)
    carmask = np.full((774, 968), 255, dtype=np.uint8)
    carmask[-100:, :] = 0
    sample = resize_pair(lq, gt, carmask=carmask, canvas_hw=(480, 832))
    assert sample["lq"].shape == (3, 480, 832)
    assert sample["content_rect"].tolist() == [0, 0, 832, 480]
    assert torch.all(sample["invalid_mask"][0, 10, :] == 0.0)
    assert torch.all(sample["invalid_mask"][0, -10:, :] == 1.0)


def test_option_b_short_edge_crop_pair():
    lq = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    gt = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    sample = short_edge_crop_pair(lq, gt, crop_size=512, rng=random.Random(0))
    assert sample["lq"].shape == (3, 512, 512)
    assert sample["content_rect"].tolist() == [0, 0, 512, 512]


def test_rectangular_dit_and_content_crop_dinov2_backward():
    # Lightweight rectangular DiT (120x208 -> 15x26 patches with patch_size=8)
    model = LightningDiT_PixelDiffusion(
        input_size=(120, 208),
        patch_size=8,
        in_channels=6,
        out_channels=3,
        hidden_size=96,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        z_dims=48,
        encdim_ratio=2,
        use_qknorm=True,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        adain_single=True,
        num_fused_layers=2,
        pca_dim=64,
        use_bottleneck_patch_embed=True,
        use_dino_layer_router=True,
        use_lq_degradation_token=True,
    )
    x = torch.randn(2, 6, 120, 208, requires_grad=True)
    t = torch.tensor([0.3, 0.7])
    z_lq = [torch.randn(2, 16, 48), torch.randn(2, 16, 48)]
    z_hq = [torch.randn(2, 16, 48), torch.randn(2, 16, 48)]
    out, _ = model(x, t, z=z_lq, z_hq=z_hq)
    assert out.shape == (2, 3, 120, 208)
    assert model.last_dino_layer_router_loss is not None

    # Differentiable content-crop preprocessing must NOT propagate gradients into padding!
    rects = torch.tensor([[0, 8, 208, 104], [28, 0, 152, 120]], dtype=torch.int64)
    img = torch.randn(2, 3, 120, 208, requires_grad=True)
    dino_in = preprocess_dinov2(img, size=56, content_rects=rects)
    assert dino_in.shape == (2, 3, 56, 56)
    dino_in.sum().backward()
    # Sample 0 top/bottom 8px padding must have strictly zero grad
    assert torch.all(img.grad[0, :, :8, :] == 0.0)
    assert torch.all(img.grad[0, :, 112:, :] == 0.0)
    # Sample 1 left/right 28px padding must have strictly zero grad
    assert torch.all(img.grad[1, :, :, :28] == 0.0)
    assert torch.all(img.grad[1, :, :, 180:] == 0.0)


def test_invalid_mask_blocks_padding_loss_gradient():
    from pixrestore.flow import _masked_mean_square, _valid_loss_mask

    pred = torch.randn(1, 3, 40, 80, requires_grad=True)
    target = torch.zeros(1, 3, 40, 80)
    invalid = torch.zeros(1, 1, 40, 80)
    invalid[:, :, :, :16] = 1.0  # masked border
    valid = _valid_loss_mask(invalid, target)
    loss = _masked_mean_square(pred - target, valid)
    loss.backward()
    assert torch.all(pred.grad[:, :, :, :16] == 0.0)
    assert pred.grad[:, :, :, 16:].abs().sum().item() > 0.0


def test_paired_psnr_ssim_identity_and_noise():
    img = np.random.default_rng(0).integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    same = paired_psnr_ssim(img, img)
    assert same["exact_match"] is True
    assert same["psnr"] is None
    assert abs(same["ssim"] - 1.0) < 1e-6

    noisy = np.clip(img.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    diff = paired_psnr_ssim(noisy, img)
    assert diff["exact_match"] is False
    assert 25.0 < diff["psnr"] < 35.0
    assert 0.5 < diff["ssim"] < 1.0


def test_oss_cache_rejects_shared_storage():
    with pytest.raises(ValueError, match="shared storage"):
        NodeLocalOSSCache("/workspace/group_share/adc-sim/users/liz78/bad_cache")


def test_pi_rope_half_to_full_res_strict_load():
    m_half = LightningDiT_PixelDiffusion(
        input_size=(240, 416),
        patch_size=8,
        in_channels=6,
        out_channels=3,
        hidden_size=96,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        z_dims=48,
        encdim_ratio=2,
        use_qknorm=True,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        adain_single=True,
        num_fused_layers=2,
        pca_dim=64,
        use_bottleneck_patch_embed=True,
        use_dino_layer_router=True,
        use_lq_degradation_token=True,
        rope_base_size=(240, 416),
    )
    m_full = LightningDiT_PixelDiffusion(
        input_size=(480, 832),
        patch_size=8,
        in_channels=6,
        out_channels=3,
        hidden_size=96,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        z_dims=48,
        encdim_ratio=2,
        use_qknorm=True,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        adain_single=True,
        num_fused_layers=2,
        pca_dim=64,
        use_bottleneck_patch_embed=True,
        use_dino_layer_router=True,
        use_lq_degradation_token=True,
        rope_base_size=(240, 416),
    )
    m_full.load_state_dict(m_half.state_dict(), strict=True)
    x = torch.randn(1, 6, 480, 832)
    t = torch.tensor([0.5])
    z = [torch.randn(1, 16, 48), torch.randn(1, 16, 48)]
    out, _ = m_full(x, t, z=z, z_hq=z)
    assert out.shape == (1, 3, 480, 832)
    out.square().mean().backward()


def test_cfg_scale_one_skips_redundant_double_pass_identically():
    from types import SimpleNamespace

    args = SimpleNamespace(
        aug_noise=False,
        use_aelq=True,
        use_venc=True,
        cond_strength_aelq_test=1.0,
        weak_cond_strength_aelq_list=[0.99, 1.0],
        cond_strength_venc=1.0,
        weak_cond_strength_venc=1.0,
        t_eps=0.05,
    )
    model = LightningDiT_PixelDiffusion(
        input_size=(64, 64),
        patch_size=8,
        in_channels=6,
        out_channels=3,
        hidden_size=48,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
        z_dims=24,
        encdim_ratio=2,
        use_rope=True,
        num_fused_layers=2,
        pca_dim=32,
        use_dino_layer_router=True,
        use_lq_degradation_token=True,
    ).eval()
    flow_fast = PixelDiffusion(cfg_ratio=0.1, cfg_scale=1.0, args=args)
    flow_fast.device = torch.device("cpu")
    flow_ref = PixelDiffusion(cfg_ratio=0.0, cfg_scale=1.0, args=args)
    flow_ref.device = torch.device("cpu")

    lq = torch.randn(2, 3, 64, 64)
    z = [torch.randn(2, 8, 24), torch.randn(2, 8, 24)]
    torch.manual_seed(123)
    out_fast = flow_fast.sample_multistep_fm(model, lq, venc_fea=z, n_steps=4)
    torch.manual_seed(123)
    out_ref = flow_ref.sample_multistep_fm(model, lq, venc_fea=z, n_steps=4)
    assert torch.allclose(out_fast, out_ref, atol=1e-6)


@pytest.mark.skipif(
    not Path(
        "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
        "unified_v1_s3700_20261211/metric-weights/lpips-alex-v0.1.pth"
    ).is_file(),
    reason="Offline LPIPS weights not available on this host",
)
def test_offline_alex_lpips_matches_drivefixer_official_gt5():
    import json
    import cv2
    from pixelfixer.metrics import OfflineAlexLPIPS, paired_psnr_ssim

    exec_doc = json.loads(
        Path(
            "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
            "local_gt5_s4500_s1200_20261211T061153Z/execution.json"
        ).read_text(encoding="utf-8")
    )
    lpips_fn = OfflineAlexLPIPS()
    pred_root = Path(
        "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
        "unified_v2_legacy_s4500_n50_reuse_20261211T030159Z/gt5-inference/pred"
    )
    gt_root = Path(
        "/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/"
        "unified_v2_legacy_s4500_n50_reuse_20261211T030159Z/gt5-inference/gt"
    )
    checked = 0
    for row in exec_doc["cpu_ppu_parity"]["samples"]:
        if row["lineage"] != "legacy":
            continue
        p_file = pred_root / row["scene"] / row["camera"] / f"{row['timestamp']}.png"
        g_file = gt_root / row["scene"] / row["camera"] / f"{row['timestamp']}.png"
        if not (p_file.is_file() and g_file.is_file()):
            continue
        pred = cv2.cvtColor(cv2.imread(str(p_file), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(cv2.imread(str(g_file), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        lp = lpips_fn.score_uint8_batch([pred], [gt], torch.device("cpu"))[0]
        ps = paired_psnr_ssim(pred, gt)
        assert abs(lp - row["lpips_cpu"]) < 1e-6, f"LPIPS mismatch: {lp} vs {row['lpips_cpu']}"
        assert abs(ps["psnr"] - row["psnr"]) < 1e-6
        assert abs(ps["ssim"] - row["ssim"]) < 1e-6
        checked += 1
    assert checked >= 4


def _ddp_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from types import SimpleNamespace

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch._dynamo.config.disable = True
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        model = LightningDiT_PixelDiffusion(
            input_size=(64, 96),
            patch_size=8,
            in_channels=6,
            out_channels=3,
            hidden_size=48,
            depth=2,
            num_heads=4,
            mlp_ratio=2.0,
            z_dims=24,
            encdim_ratio=2,
            use_rope=True,
            num_fused_layers=2,
            pca_dim=32,
            use_dino_layer_router=True,
            use_lq_degradation_token=True,
            rope_base_size=(64, 96),
        )
        ddp_model = DDP(model, find_unused_parameters=False)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        args = SimpleNamespace(
            use_time_shift=False,
            time_shift_base_dimension=4096,
            cond_strength_aelq_list=[5.0, 1.0],
            weak_cond_strength_aelq_list=[0.99, 1.0],
            cond_strength_venc=1.0,
            weak_cond_strength_venc=1.0,
            aug_noise=False,
            use_aelq=True,
            use_venc=True,
            t_eps=0.05,
            use_dino_layer_router=True,
            same_condition_layer_weights=False,
            dino_layer_router_loss_weight=0.5,
            use_hierar_loss=False,
            fixed_train_t=None,
        )
        flow = PixelDiffusion(cfg_ratio=0.1, cfg_scale=1.0, args=args)
        flow.device = torch.device("cpu")

        torch.manual_seed(10 + rank)
        lq = torch.randn(2, 3, 64, 96)
        hq = torch.randn(2, 3, 64, 96)
        z_lq = [torch.randn(2, 8, 24), torch.randn(2, 8, 24)]
        z_hq = [torch.randn(2, 8, 24), torch.randn(2, 8, 24)]
        loss, backward_loss, _ = flow.loss_fm(ddp_model, lq, hq, z_lq, z_hq=z_hq)
        backward_loss.backward()
        opt.step()
        opt.zero_grad()
        result_queue.put((rank, float(loss.item())))
    finally:
        dist.destroy_process_group()


def test_two_process_gloo_ddp_step_no_unused_params():
    import socket
    import torch.multiprocessing as mp

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
        assert p.exitcode == 0, f"DDP worker exited with {p.exitcode}"
    results = [q.get() for _ in range(2)]
    assert len(results) == 2
    assert all(np.isfinite(val) for _, val in results)


@pytest.mark.skipif(
    not Path("/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig").is_file(),
    reason="OSS config not available on this host",
)
def test_oss_dataset_single_real_sample_fetch(tmp_path):
    from pixelfixer.datasets import SparseReconOSSDataset

    os.environ["OSS_CONFIG_SOURCE"] = "/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig"
    ds = SparseReconOSSDataset(
        split="train",
        resolution=(480, 832),
        oss_cache_dir=tmp_path / "oss_cache",
        cache_gib=2.0,
        reserve_gib=1.0,
        use_carmask=True,
    )
    cache = ds._make_cache()
    sample = ds.fetch_single_sample(
        cache, ds.scenes[0], level="p04", camera="cam3", frame_idx=5, rng=random.Random(42)
    )
    assert sample["lq"].shape == (3, 480, 832)
    assert sample["hq"].shape == (3, 480, 832)
    assert sample["invalid_mask"].shape == (1, 480, 832)
    assert sample["content_rect"].tolist() == [116, 0, 600, 480]
    assert sample["scene_id"] not in set(ds.partition.test)


def test_tensorboard_xflow_logs_writer(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import train as train_mod

    monkeypatch.delenv("BIFROST_JOB_NAME", raising=False)
    cfg = SimpleNamespace(tensorboard_enabled=True, tensorboard_subdir=None)
    writer = train_mod.build_tensorboard_writer(cfg, tmp_path, is_main_process=True)
    assert writer is not None
    writer.add_scalar("train/loss", 1.234, 1)
    panel = np.zeros((32, 96, 3), dtype=np.uint8)
    writer.add_image("val_gt5_vis/demo", panel, 1, dataformats="HWC")
    writer.flush()
    writer.close()
    events = list((tmp_path / "xflow_logs").glob("events.out.tfevents.*"))
    assert len(events) >= 1


@pytest.mark.skipif(
    not Path("/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig").is_file(),
    reason="OSS config not available on this host",
)
def test_node_oss_stream_live_batches(tmp_path):
    from types import SimpleNamespace
    from pixelfixer.oss_stream import NodeOSSDataLoader

    os.environ["OSS_CONFIG_SOURCE"] = "/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig"
    fake_acc = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=0,
        num_processes=1,
        local_process_index=0,
    )
    loader = NodeOSSDataLoader(
        accelerator=fake_acc,
        local_batch_size=8,
        resolution=(240, 416),
        preprocess_mode="resize",
        pool_size=64,
        min_ready_pairs=32,
        num_worker_procs=4,
        threads_per_proc=2,
        allow_reuse=True,
        meta_cache_dir=tmp_path / "meta",
        max_steps=6,
    )
    batches = list(loader)
    assert len(batches) == 6
    for b in batches:
        assert b["lq"].shape == (8, 3, 240, 416)
        assert b["hq"].shape == (8, 3, 240, 416)
        assert b["invalid_mask"].shape == (8, 1, 240, 416)
        assert float(b["lq"].min()) >= -1.01 and float(b["lq"].max()) <= 1.01
    assert loader.last_stats["completed_pairs"] >= 32
    assert loader.stream is None


def test_lr_scheduler_exact_step_progression():
    from types import SimpleNamespace
    import train as train_mod

    param = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([param], lr=1.0e-4)
    cfg = SimpleNamespace(
        lr_scheduler="constant_with_warmup",
        warmup_steps=500,
        max_steps=75000,
        min_lr_ratio=1.0,
    )
    sched = train_mod.build_lr_scheduler(opt, cfg)
    lrs = []
    for _ in range(600):
        opt.step()
        sched.step()
        lrs.append(float(sched.get_last_lr()[0]))
    assert abs(lrs[0] - (1.0e-4 / 500.0)) < 1e-10
    assert abs(lrs[249] - (1.0e-4 * 250.0 / 500.0)) < 1e-10
    assert abs(lrs[499] - 1.0e-4) < 1e-10
    assert abs(lrs[599] - 1.0e-4) < 1e-10

    # Cosine with floor must reach min_lr_ratio only at max_steps, not max_steps / 8
    opt2 = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4))], lr=1.5e-4)
    cfg2 = SimpleNamespace(
        lr_scheduler="cosine",
        warmup_steps=10,
        max_steps=100,
        min_lr_ratio=0.1,
    )
    sched2 = train_mod.build_lr_scheduler(opt2, cfg2)
    for _ in range(55):
        opt2.step()
        sched2.step()
    assert abs(float(sched2.get_last_lr()[0]) - 1.5e-4 * 0.55) < 1e-6
