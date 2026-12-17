#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${LIBRARY_PATH:-}"
source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null
export PPU_HOME="${PPU_HOME:-/usr/local/PPU_SDK}"
export XFORMERS_DISABLED=1
export PATH="/opt/ac2/bin:$PATH"
export PYTHONPATH="."
export PYTHONUNBUFFERED=1

cd /workspace/liz78@xiaopeng.com/project/pixelfixer

rm -rf outputs/pixfixer_s_overfit_resize_3k outputs/pixfixer_s_overfit_resize_3k_gan
mkdir -p outputs/pixfixer_s_overfit_resize_3k

echo "=== [1/4] Native-resolution raw p02 baseline ==="
python3 - <<'PY'
import json, pathlib, cv2
from pixelfixer.eval_gt5 import paired_psnr_ssim

rows = [json.loads(l) for l in pathlib.Path("data/overfit_mini/mini4_val.jsonl").open()]
psnrs, ssims = [], []
for i, r in enumerate(rows):
    lq = cv2.cvtColor(cv2.imread(r["lq"]), cv2.COLOR_BGR2RGB)
    gt = cv2.cvtColor(cv2.imread(r["gt"]), cv2.COLOR_BGR2RGB)
    m = paired_psnr_ssim(lq, gt)
    psnrs.append(m["psnr"]); ssims.append(m["ssim"])
    print(f"  [{i}] {r['camera']} {gt.shape[1]}x{gt.shape[0]} raw_PSNR={m['psnr']:.4f} dB raw_SSIM={m['ssim']:.4f}")
print(f"  NATIVE MEAN RAW: PSNR={sum(psnrs)/len(psnrs):.4f} dB | SSIM={sum(ssims)/len(ssims):.4f}")
PY

echo "=== [2/4] Stage 1 Flow Matching: 3000 steps (832x480 direct resize, from scratch) ==="
python3 train.py --config configs/drive/pixfixer_s_overfit_resize_3k.yaml

echo "=== [3/4] Export Stage 1 step 3000 (1-step & 4-step & 10-step native-res panels) ==="
python3 - <<'PY'
import json, pathlib, time, cv2, numpy as np, torch
from safetensors.torch import load_file
from pixrestore import LightningDiT_PixelDiffusion, PixelDiffusion
from pixrestore.vision import load_dinov2, extract_layers
from pixelfixer.geometry import resize_image
from pixelfixer.eval_gt5 import paired_psnr_ssim, _load_merged_config

cfg = _load_merged_config("configs/drive/pixfixer_s_overfit_resize_3k.yaml")
device = torch.device("cuda")
model = LightningDiT_PixelDiffusion(
    input_size=(480, 832), patch_size=8, in_channels=6, out_channels=3,
    hidden_size=384, depth=12, num_heads=6, mlp_ratio=4, z_dims=384, encdim_ratio=3,
    use_qknorm=True, use_swiglu=True, use_rope=True, use_rmsnorm=True, adain_single=True,
    num_fused_layers=6, pca_dim=768, use_bottleneck_patch_embed=True,
    use_dino_layer_router=True, use_lq_degradation_token=True,
).to(device).eval()
model.load_state_dict(load_file("outputs/pixfixer_s_overfit_resize_3k/checkpoints/checkpoint-00003000/ema_model.safetensors"))
enc = load_dinov2("dinov2s", device, repository=cfg.dinov2_repository, checkpoint=cfg.dinov2_checkpoint)
flow = PixelDiffusion(
    flow_ratio=cfg.flow_ratio, time_dist=cfg.time_distribution, alpha=cfg.alpha,
    z_start="noise", cfg_ratio=cfg.cfg_ratio, cfg_scale=1.0, image_size=(480, 832), channels=3,
    interp_type="lin", uncond_type="zero", norm_p=cfg.adaptive_loss_power, accelerator=None, args=cfg,
)
flow.device = device
rows = [json.loads(l) for l in pathlib.Path("data/overfit_mini/mini4_val.jsonl").open()]

for n_steps in (1, 4, 10):
    out_dir = pathlib.Path(f"outputs/pixfixer_s_overfit_resize_3k/eval_step3000_{n_steps}step")
    out_dir.mkdir(parents=True, exist_ok=True)
    psnrs, ssims, lats = [], [], []
    torch.manual_seed(42)
    for i, r in enumerate(rows):
        lq = cv2.cvtColor(cv2.imread(r["lq"]), cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(cv2.imread(r["gt"]), cv2.COLOR_BGR2RGB)
        lq_c, _, _ = resize_image(lq, (480, 832))
        lq_t = lq_c.unsqueeze(0).to(device)
        if i == 0:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f = extract_layers(enc, lq_t, cfg.encoder_layers, cfg.encoder_input_size)
                _ = flow.sample_multistep_fm(model, lq_t, venc_fea=f, n_steps=n_steps)
            torch.cuda.synchronize()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f = extract_layers(enc, lq_t, cfg.encoder_layers, cfg.encoder_input_size)
            restored = flow.sample_multistep_fm(model, lq_t, venc_fea=f, n_steps=n_steps)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        pred_832 = restored[0].float().add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        pred_native = cv2.resize(pred_832, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        m = paired_psnr_ssim(pred_native, gt)
        psnrs.append(m["psnr"]); ssims.append(m["ssim"])
        panel = np.concatenate([lq, pred_native, gt], axis=1)
        cv2.imwrite(str(out_dir / f"r0_{i:03d}_{r['camera']}_{n_steps}step.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    print(f"Stage1 step3000 ({n_steps}-step native): PSNR={sum(psnrs)/len(psnrs):.4f} dB | SSIM={sum(ssims)/len(ssims):.4f} | latency={sum(lats)/len(lats):.1f} ms")
PY

echo "=== [4/4] Stage 2 DINO-GAN: 500 steps (1-step distillation) ==="
python3 train.py \
  --config configs/drive/pixfixer_s_overfit_resize_gan.yaml \
  --pretrained outputs/pixfixer_s_overfit_resize_3k/checkpoints/checkpoint-00003000

echo "=== ALL DONE ==="
