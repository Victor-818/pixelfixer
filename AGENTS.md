# 远程开发

当前工作区已直接位于远程主机 `ppu-daily`（主机名 `liz78-run-daily`）上，无需再执行 `ssh ppu-daily`，可直接在当前目录查看代码、修改文件和运行测试。

- 项目根目录：`/workspace/liz78@xiaopeng.com/project/pixelfixer`（工作区 `/root/workspace/liz78@xiaopeng.com/project/pixelfixer` 与其指向同一目录）
- 当前目录是 git 仓库（`main` 分支跟踪 `origin/main`，远端为 `https://github.com/Victor-818/pixelfixer.git`，已推送初始提交）。
- 跑 PPU/CUDA 代码前需：`source /usr/local/PPU_SDK/envsetup.sh cuda && export PPU_HOME=/usr/local/PPU_SDK XFORMERS_DISABLED=1`；Python 为 `/opt/ac2/bin/python3`，Fuyao CLI 为 `/opt/ac2/bin/fuyao`。

## 开发约束

- 未经用户明确授权，不得取消、重启、提交 Fuyao 训练任务，不得覆盖已有不可变 release 目录（`.fuyao-train/releases/*`）。
- 禁止修改同级 `/workspace/liz78@xiaopeng.com/project/drivefixer` 及其运行中的任务；仅只读复用其冻结数据划分、离线权重与 GT5 基准资产。
- 严禁打印或落盘 `.ossutilconfig` 或 `~/.fuyao/.session` 中的任何密钥。
- 严格遵守零数据泄漏门禁：冻结测试集 `gt25_test.txt`（含 `gt5_test.txt`）与 dev 场景绝不允许进入训练集。

## 当前项目进度（2026-12-16，**训练已暂停 / 待续训**）

- **当前状态**：用户指示暂时取消训练任务，最新任务 `54617165` 已于 2026-12-16 14:54:33 `JOB_CANCELLED`（无运行中的 pixelfixer 任务）。所有进度与权重保留在共享存储，随时可按第 5 节「续训入口」恢复。

### 1. 模型与任务定义
- 目标：将 `csslc/PixRestore`（无 VAE 像素空间 Flow Matching DiT + 冻结 DINOv2 多层特征 + Adaptive Layer Router + 层次余弦监督 + 可选 Stage 2 DINO-GAN）迁移至单视角 3DGS 渲染修复任务（对标 DIFIX / ArtiFixer / DriveFixer V2）。
- 模型规格：**`PixRestore-S`（从头训练，仅 DINOv2-S 冻结官权）**
  - DiT：`LightningDiT-S`（`hidden_size=384, depth=12, num_heads=6, patch_size=8, bottleneck_dim=768`），共 **31.65M** 参数（31.62M 可训练）+ 冻结 `DINOv2-S` **22.06M** = **53.71M**。
  - 几何与分辨率：支持 `resize`（默认，无黑边、100% token 利用率）、`letterbox`、`crop`；启用 ego `carmask` 零梯度屏蔽（`0 -> invalid_mask=1.0`）。
  - 渐进分辨率迁移：已实现 **PI-RoPE**（`pixrestore/models/pixel_dit.py` 中 `rope_base_size`），支持 `416×240` → `832×480` 严格 `strict=True` 无损迁移。
  - Stage 1 推理默认 **10 步**（`cfg_scale=1.0` 单路免冗余 double-pass），Stage 1 不做单步评测，暂不启用 Stage 2 DINO-GAN。

### 2. 数据协议、冻结资产与基线
- 冻结划分（已复制并校验 SHA256 至 `assets/`）：
  - `assets/sparserecon-index.json`（SHA256 `3381c118...`，1,000 场景：957 train / 18 dev / 25 test）
  - `assets/gt25_test.txt`（SHA256 `a4420d3a...`）、`assets/gt5_test.txt`（SHA256 `71feb3a9...`）
- OSS 凭证（只读引用）：`/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig`
- 离线权重（只读）：
  - DINOv2-S：`/workspace/group_share/adc-sim/users/liz78/checkpoints/dinov2/{dinov2,dinov2_vits14_pretrain.pth}`
  - Offline AlexNet-LPIPS v0.1：`/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/unified_v1_s3700_20261211/metric-weights/{alexnet-owt-7be5be79.pth,lpips-alex-v0.1.pth}`
- 冻结无损 GT5（5 场景 × 7 相机 × 121 帧 = **4,235 对**，只读源，训练节点启动时一次拷贝至 `/tmp/pixelfixer_gt5_cache`）：
  - Render (`p04`)：`/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/gt5_render_baseline_20261211T063734Z/render`
  - GT：`/workspace/group_share/adc-sim/users/liz78/drivefixer_runs/evaluation/unified_v2_legacy_s4500_n50_reuse_20261211T030159Z/gt5-inference/gt`
- GT5 对标基线（4,235 对，等权 `frame -> camera -> scene` 聚合）：
  - Raw `p04`：`PSNR 17.060 dB | SSIM 0.5879 | LPIPS 0.5879`
  - DriveFixer V2 legacy s4500：`PSNR 17.019 dB | SSIM 0.5381 | LPIPS 0.3843`

### 3. 高吞吐数据管线与 TensorBoard 监控
- **共享内存流式加载（`pixelfixer/oss_stream.py`，`data_source: sparserecon_oss_stream`）**：
  - 借鉴 `simworld/tools/oss_dataloader/decoded_stream.py` + `nvfixer/src/utils/oss_dataloader.py`：仅 `local_rank=0` 启动 `NodeDecodedOSSStream`（16 `spawn` 进程 × 2 线程 = 32 条线程独立 keep-alive `oss2.Bucket`），纯内存 `cv2.imdecode + resize` 写 `/dev/shm` `uint8` `np.memmap`（零临时 PNG 写盘、零 `rglob` 扫描、静态 `carmask` 常驻内存缓存）。
  - Fresh 优先 FIFO + 滚动蓄水池（Phase 1A 16,384 对 / ~10.7 GiB；Phase 1B 8,192 对 / ~21.4 GiB），每卡后台预取线程 + 独立 CUDA `copy_stream` 异步 H2D 与 GPU 端归一化/翻转 + 隔离 CPU Gloo 节点同步组，稳态 `data_ms ≈ 0ms`。
- **TensorBoard（`xflow_logs`）**：
  - 主进程写入 `/workspace/liz78@xiaopeng.com/{BIFROST_JOB_NAME}/xflow_logs`（本地回退 `{output_dir}/xflow_logs`）；Phase 1A 步数 `1..25000`，Phase 1B 偏移 `+25000`（`25001..100000`）。
  - 每步记录 `train/{loss,router_loss,hierar_loss,lr,ema_decay,grad_norm}`、`perf/{data_ms,step_ms,samples_per_sec,peak_mem_gib}`、`data/{batch_fresh_ratio,cum_fresh_ratio,oss_pairs_per_sec,ready_fresh,pool_filled}`。
  - 每 1,000 步全量 4,235 帧分布式 GT5 评测记录 `val_gt5/{psnr,ssim,lpips,delta_*}`、`val_gt5_scene/*` 及 10 张带标注的 `LQ | Pred | GT` 对比图（`val_gt5_vis/*`）。

### 4. 已完成验证与实验
- 单测：`pytest tests/test_pixelfixer.py -v` **16/16 通过**（含零泄漏、几何/carmask、PI-RoPE 迁移、OfflineAlexLPIPS `<1e-6` 对齐、2 进程 Gloo DDP 无未使用参数、实时 `/dev/shm` OSS 流、TensorBoard `xflow_logs`、以及多卡 LR 步进不被 `accelerate` 8× 加速验证）。
- 上游回归：`verify_standard.sh` & `verify_gan.sh` 通过。
- 单卡 PPU 过拟合验证（4 帧 `p02` 困难帧，`832×480` 直接 resize，3,000 步）：Raw `16.28 dB / 0.6806` → Stage 1 10-step **`33.83 dB / 0.9383`**（视觉清晰、无 8×8 patch 伪影）。
- 10 步真实 GPU + `sparserecon_oss_stream` + GT5 + TensorBoard 冒烟：`data=0ms`、`step=264ms`、`train/loss` 完整落盘 10 步、退出后 `/dev/shm` 零残留。

### 5. 正式 1×8 A100 Stage 1 训练计划与 Fuyao 任务记录
- 配置文件：
  - Phase 1A（`416×240`，`global_bs=256`，`lr 3e-4 -> 1e-4` cosine，`25,000` 步）：`configs/drive/pixfixer_s_stage1a_416x240_1x8a100.yaml`
  - Phase 1B（`832×480` + PI-RoPE，`global_bs=128`，`lr=1.0e-4 constant_with_warmup`、`warmup=500`、`ema_decay=0.9995`，`75,000` 步）：`configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml`
  - 打包与提交入口：`scripts/fuyao_prepare.py`（支持完整 1A→1B 或 `--only-stage1b --pretrained <ckpt>`；A100 镜像 `infra-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/data-infra/fuyao:liz78-261124-0404`，启动自动校验不可变 release SHA256 并从 Nexus PyPI 补齐缺失纯 Python 依赖含 `oss2/timm/tensorboard`）。
- 任务记录：
  - `54545823`（`bifrost-2026121523260500-liz78`）：`JOB_CANCELLED`（2026-12-16 01:17:36；因旧 `oss_cache.py::_maybe_evict()` 每文件 `rglob("*")` 导致 $O(N^2)$ 卡在第 1 步）。
  - `54566264`（`bifrost-2026121601175901-liz78`）：`JOB_CANCELLED`（2026-12-16 09:46:55，稳跑 8h+，`gpu_util 91.04%`，`data_ms=0.1ms`；完成 Phase 1A 25k 步 `PSNR 17.897 / SSIM 0.5735 / LPIPS 0.4561`，衔接 Phase 1B 跑到 20k 步，**Step 5k 最佳 GT5：`PSNR 18.056 dB (+1.037 vs V2) | SSIM 0.5699 (+0.0318 vs V2) | LPIPS 0.3617 (-0.0226 vs V2)`**，全指标反超 DriveFixer V2；因发现 `accelerator.prepare(scheduler)` 导致 LR 8× 快进在 9,375 步提前锁死在 `1.5e-5`，取消后改用修复版续训）。
    - 已保留权重：`/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/pixfixer-s-stage1-20261215T171757Z/{phase1a_416x240,phase1b_832x480}/best_gt5_ema.safetensors` 及 `milestones/`。
  - **`54617165`**（`bifrost-2026121609472001-liz78`，最新，仅跑 Phase 1B `832×480`）：**`JOB_CANCELLED`（2026-12-16 14:54:33，用户指示暂时取消；2026-12-16 09:49:28 启动，稳跑 5h05m，`gpu_util 94.57%`，`data_ms=0.1ms`，步数到 `23280/75000`）**
    - Label：`pixfixer-s-stage1b-20261216T014717Z`
    - 起点权重：`/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/pixfixer-s-stage1-20261215T171757Z/phase1b_832x480/best_gt5_ema.safetensors`（上一任务 1B Step 5k，`PSNR 18.056 / SSIM 0.5699 / LPIPS 0.3617`）；本任务 step counter 从 0 重新计（`tensorboard_step_offset=0`）
    - 学习率：修复 `scheduler` 8× Bug，按原版 PixRestore 配方使用 **`1.0e-4` 恒定（`warmup=500`, `ema_decay=0.9995`）**
    - 最佳 GT5（run 内 **step 23000**，4,235 对，10 步采样）：**`PSNR 18.0654 dB | SSIM 0.5665 | LPIPS 0.3574`**
      - delta vs Raw `p04`：`+1.0052 dB / -0.0214 / -0.2305`
      - delta vs DriveFixer V2 legacy s4500：**`+1.0465 dB / +0.0284 / -0.0269`**（三项仍全面反超 V2）
      - 本 run 23 次全量 GT5 评测趋势：`step 1k 18.013 → 10k 17.958 → 15k 18.009 → 20k 18.050 → 23k 18.065`（PSNR 缓升，LPIPS 由 `0.3620 → 0.3574` 单调改善）
    - 已保留产物（输出目录：`/workspace/group_share/adc-sim/users/liz78/pixelfixer_runs/pixfixer-s-stage1b-20261216T014717Z/phase1b_832x480`）：
      - `best_gt5_ema.safetensors` + `best_gt5.json` = run 内 step 23000 最佳 EMA 权重
      - `milestones/ema_step_{00005,00010,00015,00020}000.safetensors`
      - **完整可续训 checkpoint**：`checkpoints/checkpoint-{00010000,00015000,00020000}/`（含 `model.safetensors`、`ema_model.safetensors`、`optimizer.bin`、`random_states_*.pkl`，`max_checkpoints_to_keep=3`）
      - `metrics.jsonl`（step 0..23280 训练指标）、`gt5_history.jsonl`（23 次全量 GT5）、`gt5_samples/`、`config.json`
    - 不可变快照：`/workspace/liz78@xiaopeng.com/project/pixelfixer/.fuyao-train/releases/pixfixer-s-stage1b-20261216T014717Z/source`（`source_sha256: 4a0110f9...`；**不可覆盖，续训直接复用**）
    - TensorBoard：`/workspace/liz78@xiaopeng.com/bifrost-2026121609472001-liz78/xflow_logs`
    - Web：https://fuyao-v3.xiaopeng.link/#/jobs/debug?run=fuyao_b1_prod2-54617165
    - 原提交命令（`deploy_cmd`，可用于重启）：`fuyao deploy -y --ignore-artifact-size --project=adc-sim --experiment=sim3dgs-sim --site=fuyao_b1_prod2 --queue=adc-sim --volume=adc-sim --priority=normal --gpu-type=A100 --nodes=1 --gpus-per-node=8 --docker-image=infra-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/data-infra/fuyao:liz78-261124-0404 --disable-fault-tolerance --sdk=false --label=pixfixer-s-stage1b-20261216T014717Z env OSS_CONFIG_SOURCE=/workspace/liz78@xiaopeng.com/project/drivefixer/.ossutilconfig PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash /workspace/liz78@xiaopeng.com/project/pixelfixer/.fuyao-train/releases/pixfixer-s-stage1b-20261216T014717Z/source/node_entry.sh`

### 6. 下次续训入口（2026-12-16 暂停时备忘）
- **首选：直接重新提交上面 `deploy_cmd`**（同一不可变 release / 同一 `output_dir`；`config.json` 中 `resume: latest` 会自动从 `checkpoints/checkpoint-00020000` 恢复模型+优化器+step 续跑到 `max_steps: 75000`；无需重新打包，切勿覆盖已有 release 目录）。
  - 注意：`train.py` 以 `--pretrained .../best_gt5_ema.safetensors` 作为初始化；若 `resume=latest` 命中 checkpoint，会优先续训（从 run 内 step 20000 继续，20k→23k 那 3k 步训练进度需重跑，但权重可用 `best_gt5_ema.safetensors`（step 23000）作为更好起点，二选一由续训时决定）。
- **若想换新 tag 重新提交**：`scripts/fuyao_prepare.py --only-stage1b --pretrained <ckpt> --tag <新tag> --output-root <旧 output_dir>`（保持 `--output-root` 指向旧目录才能命中 `resume: latest`），`--stage-release` + `--submit` 才会真正提交。
- 取消前状态摘要：训练健康（`loss≈1.00-1.02`、`router≈1.79`、`lr=1e-4` 恒定、`step_ms≈680ms`、`peak_mem 30.9 GiB`、`oss 163 pairs/s`、`fresh 100%`），剩余 52k 步预计约 10h（按 680ms/step + 每小时 75s GT5 评测）。
- 暂停期间无任何 pixelfixer 任务占用 A100；同一账号下 `drivefixer` 相关任务（`54661422` 等）仍在运行，禁止触碰。
