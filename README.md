# PixFixer

面向单视角 3DGS（3D Gaussian Splatting）渲染修复的像素空间 Flow Matching Diffusion Transformer。
项目基于 [PixRestore](https://github.com/csslc/PixRestore) 的无 VAE 像素 DiT 框架迁移而来，针对稀疏视角 3DGS 渲染中的伪影、缺失与模糊进行修复。

## 主要特性

- **无 VAE 像素空间 Flow Matching DiT**：直接在 RGB 像素空间学习条件流，避免潜空间自编码器的有损压缩。
- **PixFixer-S 轻量模型**（总计约 53.71M 参数）：
  - `LightningDiT-S`：`hidden_size=384, depth=12, num_heads=6, patch_size=8, bottleneck_dim=768`，约 31.65M 参数；
  - 冻结 `DINOv2-S` 多层特征编码器：约 22.06M 参数，输入尺寸 448。
- **Adaptive Layer Router + 层次监督**：对 DINOv2 多层特征做自适应加权融合，并启用层次余弦监督；支持 LQ degradation token。
- **几何与掩码处理**：支持 `resize`、`letterbox`、`crop` 三种几何模式；支持 ego 相机 `carmask` 零梯度屏蔽（`0 -> invalid_mask=1.0`）。
- **渐进分辨率迁移（PI-RoPE）**：`pixrestore/models/pixel_dit.py` 中的 `rope_base_size` 支持 `416×240` → `832×480` 的严格无损迁移（`strict=True`）。
- **Stage 1 多步推理**：默认 10 步采样、`cfg_scale=1.0`（单路基线，无冗余 double-pass）；暂不启用 Stage 2 DINO-GAN。
- **高吞吐数据管线**：`pixelfixer/oss_stream.py` 提供基于共享内存（`/dev/shm`）的 OSS 流式解码与滚动蓄水池、每卡后台预取与独立 CUDA `copy_stream` 异步 H2D、隔离的 Gloo 节点同步组。
- **训练监控与评测**：TensorBoard 记录训练/吞吐/数据指标，周期性执行全量 GT5 分布式评测并输出 `LQ | Pred | GT` 对比图。

## 目录结构

```text
.
├── train.py                      # 训练入口（DDP / 多分辨率 / 续训 / EMA / TensorBoard）
├── inference.py                  # 单图 / 文件夹 / JSON(JSONL) 推理入口
├── pixrestore/                   # 模型与训练核心（DiT、DINOv2 编码器、Flow Matching、Router 等）
├── pixelfixer/                   # 3DGS 任务适配层
│   ├── datasets.py               # 数据集与协议
│   ├── geometry.py               # resize / letterbox / crop 与 carmask 处理
│   ├── splits.py                 # 冻结数据划分与零泄漏校验
│   ├── metrics.py                # PSNR / SSIM / 离线 AlexNet-LPIPS
│   ├── eval_gt5.py               # GT5 全量分布式评测
│   ├── oss_cache.py              # OSS 数据缓存
│   ├── oss_stream.py             # 共享内存流式 OSS 解码与异步预取
│   └── nas_manifest.py           # NAS 清单生成
├── configs/                      # 基础配置与各阶段训练配置
│   └── drive/                    # PixFixer-S 1×8 A100 Stage 1A/1B 等配置
├── assets/                       # 冻结数据划分（index / gt25_test / gt5_test）
├── scripts/                      # 训练、校验与集群打包/提交脚本
├── tests/test_pixelfixer.py      # 单元测试
└── tools/                        # 辅助工具与评测脚本
```

## 环境依赖

- Python 3.10+，PyTorch（DDP / bf16），`accelerate`，`timm`，`safetensors`，`einops`，`opencv-python`，`tensorboard`，`pytest` 等，详见 `requirements.txt`。
- 离线 DINOv2-S 权重：
  - `--dinov2-repository /path/to/dinov2`（本地 DINOv2 仓库）
  - `--dinov2-checkpoint /path/to/dinov2_vits14_pretrain.pth`
- 离线 AlexNet-LPIPS 权重（用于评测）：`alexnet-owt-7be5be79.pth` 与 `lpips-alex-v0.1.pth`。

```bash
pip install -r requirements.txt
```

> 在 PPU/CUDA 集群上运行前，请按实际环境加载 SDK（例如 `source /usr/local/PPU_SDK/envsetup.sh cuda && export PPU_HOME=/usr/local/PPU_SDK XFORMERS_DISABLED=1`）。

## 数据协议

- 冻结划分资产位于 `assets/`：
  - `sparserecon-index.json`：1,000 个场景（957 train / 18 dev / 25 test）；
  - `gt25_test.txt`、`gt5_test.txt`：冻结测试场景列表。
- 训练时严格保证 `gt25_test.txt`（含 `gt5_test.txt`）与 dev 场景不进入训练集。
- 数据路径、OSS 凭证与离线权重路径均通过配置文件或命令行参数提供；请将 `configs/drive/*.yaml` 中的集群路径替换为你的本地/共享存储路径。

## 训练

项目采用两阶段渐进分辨率训练（Stage 1，1×8 A100）：

| 阶段 | 分辨率 | Global BS | 学习率策略 | 步数 | 配置 |
| --- | --- | --- | --- | --- | --- |
| Phase 1A | `416×240` | 256 | `3e-4 -> 1e-4` cosine | 25,000 | `configs/drive/pixfixer_s_stage1a_416x240_1x8a100.yaml` |
| Phase 1B | `832×480`（PI-RoPE 无损迁移） | 128 | `1.0e-4` constant，warmup 500，EMA 0.9995 | 75,000 | `configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml` |

通用训练入口：

```bash
# 从零开始 Phase 1A
NUM_PROCESSES=8 CONFIG=configs/drive/pixfixer_s_stage1a_416x240_1x8a100.yaml \
  bash scripts/train.sh

# 从 Phase 1A 权重续训/迁移到 Phase 1B
NUM_PROCESSES=8 CONFIG=configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml \
  bash scripts/train.sh --pretrained /path/to/phase1a_best_gt5_ema.safetensors
```

其他常用参数：`train.py --config ... --output-dir ... --max-steps ... --global-batch-size ... --resolution 480 832 --pretrained ...`。配置中 `resume: latest` 会在 `output_dir/checkpoints/` 自动恢复最近 checkpoint（模型、EMA、优化器、随机状态与步数）。

## 推理

```bash
CUDA_VISIBLE_DEVICES=0 \
python inference.py \
  --config configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml \
  -c /path/to/best_gt5_ema.safetensors \
  -i /path/to/image_or_folder \
  -o outputs/restored \
  --infer-steps 10 \
  --cfg-scale 1.0 \
  --seed 0 \
  --dinov2-repository /path/to/dinov2 \
  --dinov2-checkpoint /path/to/dinov2_vits14_pretrain.pth
```

`-i/--input` 支持单张图片、图片文件夹，或 JSON/JSONL 列表；高分辨率图像可追加 `--tile-size 512 --tile-overlap 128` 开启带高斯融合的平铺推理。

## 评测

在冻结的 GT5 基准（5 场景 × 7 相机 × 121 帧 = 4,235 对）上执行全量评测：

```bash
python pixelfixer/eval_gt5.py \
  --config configs/drive/pixfixer_s_stage1b_832x480_1x8a100.yaml \
  --checkpoint /path/to/best_gt5_ema.safetensors \
  --output-dir outputs/gt5_eval \
  --render-root /path/to/gt5/render \
  --gt-root /path/to/gt5/gt \
  --infer-steps 10 \
  --batch-size 16
```

GT5 基准结果（4,235 对，等权 `frame -> camera -> scene` 聚合，10 步采样）：

| 方法 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | --- | --- |
| Raw `p04` 渲染 | 17.060 | 0.5879 | 0.5879 |
| DriveFixer V2 legacy s4500 | 17.019 | 0.5381 | 0.3843 |
| **PixFixer-S（Stage 1, step 23000 EMA）** | **18.065** | **0.5665** | **0.3574** |

相对 DriveFixer V2：`+1.0465 dB PSNR`、`+0.0284 SSIM`、`-0.0269 LPIPS`。
单卡 PPU 过拟合验证（4 帧 `p02` 困难帧，`832×480` 直接 resize，3,000 步）：Raw `16.28 dB / 0.6806` → Stage 1 10-step `33.83 dB / 0.9383`。

## 测试

```bash
# 3DGS 任务适配层单元测试（零泄漏、几何/carmask、PI-RoPE 迁移、离线 LPIPS 对齐、DDP、OSS 流、TensorBoard 等）
pytest tests/test_pixelfixer.py -v

# 上游 PixRestore 自包含 CPU 回归
bash scripts/verify_standard.sh
bash scripts/verify_gan.sh
```

## 致谢与引用

本项目基于以下开源工作：

- [PixRestore](https://github.com/csslc/PixRestore)：Unified Image Restoration via Pixel Diffusion Transformer（AAAI 2027）
- [LightningDiT](https://github.com/hustvl/lightningdit)、[JiT](https://github.com/LTH14/JiT)、[VOSR](https://github.com/cswry/VOSR)
- [DINOv2](https://github.com/facebookresearch/dinov2)

如果使用本仓库的模型或代码，也请引用原 PixRestore 论文：

```bibtex
@inproceedings{sun2027pixrestore,
  title={PixRestore: Unified Image Restoration via Pixel Diffusion Transformer},
  author={Sun, Lingchen and Wu, Rongyuan and Kong, Xiangtao and Zhao, Jixin and Yi, Qiaosi and Sun, Yujing and Liu, Shuaizheng and Zhang, Zhengqiang and Zhang, Lei},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

## License

本项目遵循上游 PixRestore 的 [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) 许可协议。
