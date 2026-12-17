# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import requests
import sys
import copy
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from einops import rearrange, repeat
import time
import torch.nn.functional as F

import sys


from cosmos_predict2.models.utils import init_weights_on_device, load_state_dict
from cosmos_predict2.tokenizers.tokenizer import ResidualBlock, CausalConv3d
from cosmos_predict2.configs.base.config_text2image import (
    get_cosmos_predict2_text2image_pipeline,
)

from cosmos_predict2.conditioner import DataType
from cosmos_predict2.pipelines.text2image import Text2ImagePipeline


from imaginaire.lazy_config import LazyDict, instantiate

# Initial-checkpoint selection: reuse the identical official Cosmos-Predict2
# Text2Image base; only the raw DiT/tokenizer assets and the model-size config
# change. Defaults keep the historical 0.6B fast-tokenizer behavior unchanged.
import multiprocessing as _mp
_IS_MAIN_PROCESS = _mp.current_process().name == "MainProcess"

_MODEL_SIZE = os.environ.get("SIMWORLD_COSMOS_MODEL_SIZE", "0.6B")
_FAST_TOKENIZER = _MODEL_SIZE == "0.6B" and os.environ.get(
    "SIMWORLD_COSMOS_FAST_TOKENIZER", "1"
) != "0"
config = get_cosmos_predict2_text2image_pipeline(
    model_size=_MODEL_SIZE, fast_tokenizer=_FAST_TOKENIZER
)
if _IS_MAIN_PROCESS:
    print(f"[TOKENIZER] Cosmos Predict2 Text2Image base model_size={_MODEL_SIZE} "
          f"fast_tokenizer={_FAST_TOKENIZER}")

### MiniTrainDIT
_TOKENIZER_DIR_NAS = "/workspace/group_share/adc-sim/users/wangyd13/Fixer/base"
if os.environ.get("USE_HIL_FIXER", "").lower() == "true":
    config.dit_path = '/home/xadmin/ws/install/nvfixer_ckpt/model_fast_tokenizer.pt'
    config.tokenizer["vae_pth"] = '/home/xadmin/ws/install/nvfixer_ckpt/tokenizer_fast.pth'
else:
    config.dit_path = os.environ.get(
        "SIMWORLD_TOKENIZER_MODEL", os.path.join(_TOKENIZER_DIR_NAS, "model_fast_tokenizer.pt")
    )
    config.tokenizer["vae_pth"] = os.environ.get(
        "SIMWORLD_TOKENIZER_VAE", os.path.join(_TOKENIZER_DIR_NAS, "tokenizer_fast.pth")
    )
if _IS_MAIN_PROCESS:
    print(f"[TOKENIZER] Configured dit_path: {config.dit_path}")
    print(f"[TOKENIZER] Configured vae_pth: {config.tokenizer['vae_pth']}")
config.guardrail_config.enabled=False

if __package__:
    from .model import make_1step_sched_base as make_1step_sched
else:
    from model import make_1step_sched_base as make_1step_sched


def _strip_module_prefix(state_dict):
    if state_dict is None:
        return None
    stripped = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            stripped[key[7:]] = value
        else:
            stripped[key] = value
    return stripped


def _load_state_dict_skip_shape_mismatch(module, state_dict, label: str = "module"):
    """Load weights, skipping tensors whose shapes differ (e.g. expanded chan_concat x_embedder)."""
    current = module.state_dict()
    filtered = {}
    skipped = []
    non_tensor = []
    for key, value in state_dict.items():
        if key not in current:
            continue
        cur = current[key]
        if not torch.is_tensor(value) or not torch.is_tensor(cur):
            non_tensor.append(key)
            continue
        if cur.shape != value.shape:
            skipped.append((key, tuple(value.shape), tuple(cur.shape)))
            continue
        filtered[key] = value
    incompatible = module.load_state_dict(filtered, strict=False)
    if non_tensor:
        preview = ", ".join(non_tensor[:3])
        print(f"[load_state_dict] {label}: skipped {len(non_tensor)} non-tensor key(s): {preview}")
    if skipped:
        preview = ", ".join(f"{k} ckpt{shp}->model{cur}" for k, shp, cur in skipped[:3])
        print(f"[load_state_dict] {label}: skipped {len(skipped)} shape-mismatch key(s): {preview}")
    return incompatible


def load_ckpt_from_state_dict(
    net_pix2pix,
    optimizer,
    pretrained_path,
    lr_scheduler=None,
    load_optimizer=True
):
    sd = torch.load(pretrained_path, map_location="cpu")

    _load_state_dict_skip_shape_mismatch(net_pix2pix.unet, sd["state_dict_unet"], "unet(resume)")
    if getattr(net_pix2pix, "teacher_mode", False):
        net_pix2pix._migrate_student_xembedder(sd["state_dict_unet"])
    if getattr(net_pix2pix, "use_car_mask_channel", False):
        net_pix2pix._migrate_mask_xembedder(sd["state_dict_unet"])
    net_pix2pix.vae.load_state_dict(sd["state_dict_vae"], strict=False)
    if hasattr(net_pix2pix, 'ref_token_adapter') and sd.get("state_dict_ref_token_adapter") is not None:
        net_pix2pix.ref_token_adapter.load_state_dict(sd["state_dict_ref_token_adapter"], strict=False)
    if sd.get("state_dict_ref_detail_adapter") is not None:
        net_pix2pix.ref_detail_adapter.load_state_dict(sd["state_dict_ref_detail_adapter"], strict=False)

    if load_optimizer and optimizer is not None and sd.get("optimizer") is not None:
        try:
            optimizer.load_state_dict(sd["optimizer"])
        except (ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] optimizer state load failed ({exc}); continuing with fresh optimizer state")
    if lr_scheduler is not None and sd.get("lr_scheduler_state") is not None:
        try:
            lr_scheduler.load_state_dict(sd["lr_scheduler_state"])
        except (ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] lr_scheduler state load failed ({exc}); continuing with fresh scheduler state")
    
    print()
    print('!!!! loading, load pretrained weight from', pretrained_path)
    print()
    resume_info = {
        "epoch": sd.get("epoch"),
        "global_step": sd.get("global_step"),
        "lr_scheduler_state": sd.get("lr_scheduler_state"),
    }
    return net_pix2pix, optimizer, resume_info


def save_ckpt(
    net_pix2pix,
    optimizer,
    outf,
    train_full_unet=False,
    freeze_vae=False,
    epoch=None,
    global_step=None,
    lr_scheduler=None,
):
    sd = {}

    sd["state_dict_unet"] = net_pix2pix.unet.state_dict()
    sd["state_dict_vae"] = net_pix2pix.vae.state_dict()
    if hasattr(net_pix2pix, "ref_token_adapter"):
        sd["state_dict_ref_token_adapter"] = net_pix2pix.ref_token_adapter.state_dict()
    sd["state_dict_ref_detail_adapter"] = net_pix2pix.ref_detail_adapter.state_dict()

    sd["optimizer"] = optimizer.state_dict() if optimizer is not None else None
    sd["epoch"] = epoch
    sd["global_step"] = global_step
    sd["lr_scheduler_state"] = lr_scheduler.state_dict() if lr_scheduler is not None else None
    
    torch.save(sd, outf)


def _get_module_param_dtype(module, fallback_dtype):
    try:
        return next(module.parameters()).dtype
    except StopIteration:
        return fallback_dtype
    except TypeError:
        return fallback_dtype


def _vae_normalize_latent(vae, latent: torch.Tensor) -> torch.Tensor:
    """Normalize VAE latent; clone mean/std buffers for dual-forward + DDP backward."""
    num_frames = latent.shape[2]
    latent_mean = vae.latent_mean.to(latent.dtype).clone()
    latent_std = vae.latent_std.to(latent.dtype).clone()
    return (latent - latent_mean[:, :, :num_frames]) / latent_std[:, :, :num_frames]


def _vae_denormalize_latent(vae, latent: torch.Tensor) -> torch.Tensor:
    num_frames = latent.shape[2]
    latent_mean = vae.latent_mean.to(latent.dtype).clone()
    latent_std = vae.latent_std.to(latent.dtype).clone()
    return latent * latent_std[:, :, :num_frames] + latent_mean[:, :, :num_frames]

CACHE_T = 2


class ReferenceDetailAdapter(nn.Module):
    def __init__(self, latent_channels=16, hidden_channels=32, num_scales=3):
        super().__init__()
        self.num_scales = max(int(num_scales), 1)
        self.stem = nn.Sequential(
            nn.Conv2d(latent_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(),
        )
        self.scale_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_channels),
                nn.SiLU(),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.GroupNorm(8, hidden_channels),
                nn.SiLU(),
            )
            for _ in range(self.num_scales)
        ])
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(self.num_scales)])
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=1e-5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for module in self.fuse:
            if isinstance(module, nn.Conv2d):
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, ref_latent, output_hw):
        if ref_latent is None:
            return None
        target_h, target_w = output_hw
        feat = self.stem(ref_latent[:, :, 0].float())
        detail = None
        cur = feat
        for idx, (block, gate) in enumerate(zip(self.scale_blocks, self.gates)):
            cur = block(cur)
            cur_up = F.interpolate(cur, size=(target_h, target_w), mode="bilinear", align_corners=False)
            cur_up = cur_up * torch.tanh(gate).view(1, 1, 1, 1)
            detail = cur_up if detail is None else detail + cur_up
            if idx != self.num_scales - 1:
                cur = F.avg_pool2d(cur, kernel_size=2, stride=2, ceil_mode=True)
        if detail is None:
            return None
        return self.fuse(detail)


class ReferenceTokenAdapter(nn.Module):
    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 256,
        token_dim: int = 1024,
        token_count: int = 32,
        tokenizer_type: str = "avgpool",
    ):
        super().__init__()
        self.token_count = int(token_count)
        self.tokenizer_type = tokenizer_type

        if tokenizer_type == "stride4_no_pool":
            # token_count is ignored; actual token count = (H/4) * (W/4)
            # For 576×1024 latent [72×128]: 72/4 × 128/4 = 18×32 = 576 tokens.
            self.grid_h, self.grid_w = None, None
        else:
            self.grid_h, self.grid_w = self._factorize_token_grid(self.token_count)

        self.proj_in = nn.Sequential(
            nn.Conv2d(latent_channels, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )

        if tokenizer_type in ("strided_conv", "stride4_no_pool"):
            # Two stride-2 Conv2d layers to reduce spatial dims by 4×.
            # For 576×1024 input latent [72×128]: 72→18, 128→32 after this block.
            self.stride_down = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU(),
            )
        else:
            self.stride_down = None

        self.token_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, token_dim),
        )

    @staticmethod
    def _factorize_token_grid(token_count):
        grid_h = int(np.floor(np.sqrt(token_count)))
        while grid_h > 1 and token_count % grid_h != 0:
            grid_h -= 1
        grid_w = max(token_count // grid_h, 1)
        return grid_h, grid_w

    def forward(self, latent):
        latent_2d = latent.squeeze(2)
        features = self.proj_in(latent_2d)
        if self.stride_down is not None:
            features = self.stride_down(features)
        if self.tokenizer_type == "stride4_no_pool":
            # Flatten spatial dims directly: [B, C, H/4, W/4] → [B, H/4*W/4, C]
            tokens = rearrange(features, "b c h w -> b (h w) c")
        else:
            pooled = F.adaptive_avg_pool2d(features, (self.grid_h, self.grid_w))
            tokens = rearrange(pooled, "b c h w -> b (h w) c")
        return self.token_mlp(tokens)

    def joint_encoder_parameters(self):
        params = list(self.proj_in.parameters())
        if self.stride_down is not None:
            params += list(self.stride_down.parameters())
        return params


def my_vae_encoder_fwd(self, x, feat_cache=None, feat_idx=[0]):
    if feat_cache is not None:
        idx = feat_idx[0]
        cache_x = x[:, :, -CACHE_T:, :, :].clone()
        if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
        x = self.conv1(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
    else:
        x = self.conv1(x)

    l_blocks = []
    # downsamples
    for layer in self.downsamples:
        if feat_cache is not None:
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)
            
        l_blocks.append(x) 

    # middle
    for layer in self.middle:
        if isinstance(layer, ResidualBlock) and feat_cache is not None:
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)

    # head
    for layer in self.head:
        if isinstance(layer, CausalConv3d) and feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = layer(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = layer(x)
            
    self.current_down_blocks = l_blocks
    return x


def my_vae_decoder_fwd(self, x, feat_cache=None, feat_idx=[0]):
    # conv1
    if feat_cache is not None:
        idx = feat_idx[0]
        cache_x = x[:, :, -CACHE_T:, :, :].clone()
        if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
        x = self.conv1(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
    else:
        x = self.conv1(x)

        
    # middle
    for layer in self.middle:
        if isinstance(layer, ResidualBlock) and feat_cache is not None:
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)

    for dec_idx, layer in enumerate(self.upsamples):
        if feat_cache is not None:
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)
            

    # head
    for layer in self.head:
        if isinstance(layer, CausalConv3d) and feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = layer(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = layer(x)
    return x


import time


class _StandardTokenizerFacade(nn.Module):
    """nn.Module facade over the standard (non-fast) Cosmos tokenizer wrapper.

    TokenizerInterface/VAE are not nn.Module, but the training harness calls
    .parameters()/.train()/.requires_grad_()/.state_dict()/.to() on the VAE and
    freezes or promotes .encoder/.decoder. Encode/decode continue to run
    through self.model (the VAE wrapper) exactly as the original else-branch.
    """

    def __init__(self, interface):
        super().__init__()
        self.interface = interface
        self.model = interface.model       # VAE wrapper: .model(VAE_), .context, .scale, .is_amp, mean/std
        self.vae_ = interface.model.model  # registered nn.Module: encoder/conv1/conv2/decoder

    @property
    def encoder(self):
        return self.vae_.encoder

    @property
    def decoder(self):
        return self.vae_.decoder

    def promote_decode_fp32(self):
        """Promote only the decode chain (conv2 + decoder) to fp32, mirroring the
        fast-tokenizer's decoder-only promotion; the encode chain stays bf16."""
        self.vae_.conv2.float()
        self.vae_.decoder.float()
        return self

    def enable_single_frame_conv2d(self):
        """For T=1 empty-cache calls, compute CausalConv3d via its last-frame 2D slice."""
        import types
        from cosmos_predict2.tokenizers.tokenizer import Decoder3d, Encoder3d
        for m in self.vae_.modules():
            if isinstance(m, CausalConv3d) and not hasattr(m, '_orig_causal_forward'):
                orig = m.forward
                m._orig_causal_forward = orig
                def fast_forward(self, x, cache_x=None, _orig=orig):
                    if cache_x is None and x.ndim == 5 and x.shape[2] == 1 and self.stride[0] == 1 and self.dilation[0] == 1:
                        pad = self._padding[:4]
                        x2 = F.pad(x.squeeze(2), pad) if any(pad) else x.squeeze(2)
                        return F.conv2d(x2, self.weight[:, :, -1], self.bias, stride=self.stride[1:],
                                        padding=0, dilation=self.dilation[1:], groups=self.groups).unsqueeze(2)
                    return _orig(x, cache_x)
                m.forward = types.MethodType(fast_forward, m)
            if isinstance(m, (Encoder3d, Decoder3d, ResidualBlock)) and not hasattr(m, '_orig_block_forward'):
                orig_b = m.forward
                m._orig_block_forward = orig_b
                def fast_block(self, x, feat_cache=None, feat_idx=[0], _orig=orig_b):
                    if feat_cache is not None and x.ndim == 5 and x.shape[2] == 1 and all(v in (None, 'Rep') for v in feat_cache):
                        return _orig(x, None, feat_idx)
                    return _orig(x, feat_cache, feat_idx)
                m.forward = types.MethodType(fast_block, m)
        return self


class Pix2Pix_Turbo(torch.nn.Module):
    
    def __init__(self, experiment_name = None, s3_checkpoint_dir = None, pretrained_path = None,
                 ckpt_folder="checkpoints", lora_rank_unet=8, lora_rank_vae=4, hf_path = None,
                 unet_in_channels=4, freeze_vae_encoder=False, 
                 freeze_vae=False, train_full_unet=True, timestep=999, 
                 use_sched = False, vae_skip_connection = False, batch_size = 1,
                 use_reference_image = True, use_ref_cross_attn = False,
                 use_ref_detail_adapter = True, ref_token_count = 64,
                 ref_tokenizer_type = "avgpool",
                 ref_inject_mode = "chan_concat",
                 use_car_mask_channel = False,
                 teacher_mode = False, teacher_cond_scale = None,
                 teacher_sigma_max = 80.0, teacher_num_sampling_steps = 30, teacher_use_ema = False):
        super().__init__()
        
        self.experiment_name = experiment_name
        self.s3_checkpoint_dir = s3_checkpoint_dir
        self.batch_size = batch_size

        
        self.timesteps = torch.tensor([timestep], device="cuda")#.half()#.long()
        self.timesteps = torch.cat([self.timesteps] * batch_size, 0)
        
        self.timesteps_int =  timestep
        
        self.train_full_unet = train_full_unet
        self.freeze_vae = freeze_vae
        self.freeze_vae_encoder = freeze_vae_encoder
        self.vae_skip_connection = vae_skip_connection
        self.use_reference_image = use_reference_image
        self.use_ref_cross_attn = use_ref_cross_attn
        self.use_ref_detail_adapter = use_ref_detail_adapter
        self.ref_token_count = ref_token_count
        self.ref_tokenizer_type = ref_tokenizer_type
        self.ref_inject_mode = ref_inject_mode
        # car-body mask 作为额外 1 路输入通道（inpainting/harmonization 用）。
        # 仅 student(chan_concat) 路径支持；teacher 布局不同，暂不支持。
        self.use_car_mask_channel = bool(use_car_mask_channel)
        self.teacher_mode = teacher_mode
        self.teacher_num_sampling_steps = int(teacher_num_sampling_steps)
        self.teacher_sigma_max = float(teacher_sigma_max)
        self._teacher_cond_scale_cfg = teacher_cond_scale
        self.teacher_cond_scale = 1.0
        
        self.use_sched = use_sched
        if self.use_sched:
            self.sched = None #make_1step_sched()
         

        self.initialize_cosmos_model()
        
        if self.use_ref_cross_attn:
            self.ref_token_adapter = ReferenceTokenAdapter(
                token_count=self.ref_token_count,
                tokenizer_type=self.ref_tokenizer_type,
            )
            self.ref_token_adapter.to("cuda")
        
        self.ref_detail_adapter = ReferenceDetailAdapter()
        self.ref_detail_adapter.to("cuda")
        self.set_train()

        ckpt_sd = None
        if pretrained_path is not None:
            print('loading from', pretrained_path)
            # Internal training checkpoints include optimizer and NumPy RNG state.
            ckpt_sd = torch.load(pretrained_path, map_location="cpu", weights_only=False)

        if self.teacher_mode:
            self._install_chan_concat_teacher()
        elif self.ref_inject_mode == "chan_concat":
            self._install_chan_concat()
        else:
            print(f"[WARNING] ref_inject_mode '{self.ref_inject_mode}' not supported.")

        if self.use_car_mask_channel:
            if self.teacher_mode:
                raise NotImplementedError(
                    "use_car_mask_channel 目前仅支持 student(chan_concat) 路径，teacher_mode 暂不支持。"
                )
            self._install_mask_concat()

        if ckpt_sd is not None:
            _load_state_dict_skip_shape_mismatch(self.unet, ckpt_sd["state_dict_unet"], "unet")
            self.vae.load_state_dict(ckpt_sd["state_dict_vae"], strict=False)
            if hasattr(self, 'ref_token_adapter') and ckpt_sd.get("state_dict_ref_token_adapter") is not None:
                self.ref_token_adapter.load_state_dict(ckpt_sd["state_dict_ref_token_adapter"], strict=False)
            if ckpt_sd.get("state_dict_ref_detail_adapter") is not None:
                self.ref_detail_adapter.load_state_dict(ckpt_sd["state_dict_ref_detail_adapter"], strict=False)
            if self.teacher_mode:
                self._migrate_student_xembedder(ckpt_sd["state_dict_unet"])
                if teacher_use_ema and ckpt_sd.get("state_dict_unet_ema") is not None:
                    self.unet.dit.load_state_dict(ckpt_sd["state_dict_unet_ema"], strict=True)
                    print("[teacher] Loaded state_dict_unet_ema into unet.dit")
            if self.use_car_mask_channel:
                self._migrate_mask_xembedder(ckpt_sd["state_dict_unet"])

        if self.teacher_mode:
            self._init_teacher_cond_scale()

        # print number of trainable parameters
        print("="*50)
        print(f"Number of trainable parameters in UNet: {sum(p.numel() for p in self.unet.parameters() if p.requires_grad) / 1e6:.2f}M")
        print(f"Number of trainable parameters in VAE: {sum(p.numel() for p in self.vae.parameters() if p.requires_grad) / 1e6:.2f}M")
        print("="*50)

    def _get_dit(self):
        """Return the MiniTrainDIT module inside the pipeline wrapper."""
        return self.unet.dit

    def _install_chan_concat(self):
        dit = self._get_dit()
        linear = dit.x_embedder.proj[1]  # nn.Linear(old_dim, D, bias=False)
        old_weight = linear.weight.data  # [D, old_dim]
        old_dim = old_weight.shape[1]
        D = old_weight.shape[0]

        # Compute ref contribution: spatial_patch_size^2 * latent_channels (no extra padding mask for ref)
        spatial_patch_size = dit.x_embedder.spatial_patch_size
        ref_raw_dim = 16 * (spatial_patch_size ** 2)   # e.g. 16 * 4 = 64 for patch_size=2
        new_dim = old_dim + ref_raw_dim
        new_linear = nn.Linear(new_dim, D, bias=False, device=old_weight.device, dtype=old_weight.dtype)
        new_linear.weight.data[:, :old_dim] = old_weight
        new_linear.weight.data[:, old_dim:] = 0.0   # zero-init ref channels
        dit.x_embedder.proj[1] = new_linear
        dit.x_embedder.dim = new_dim

    # ─────────────────────── car-body mask 额外输入通道 (student) ───────────────────────
    def _mask_patch_dim(self):
        """每通道 patchify 后的原始维度 = spatial_patch_size^2 * temporal_patch_size（通常 4）。"""
        dit = self._get_dit()
        sps = dit.x_embedder.spatial_patch_size
        tps = getattr(dit.x_embedder, "temporal_patch_size", 1)
        return sps * sps * tps

    def _install_mask_concat(self):
        """把 x_embedder 输入扩展 1 个 car-mask 通道（+patch 维）。

        运行时通道顺序（DiT.prepare_embedded_sequence 会把 padding 追加到最后）：
            [source(16) | ref(16) | car_mask(1) | padding(1)]
        patchify(c-major) 后维度布局：
            [source 0:64 | ref 64:128 | car_mask 128:132 | padding 132:136]
        car_mask 段 zero-init → 初始输出与未加 mask 时逐像素一致。
        """
        dit = self._get_dit()
        linear = dit.x_embedder.proj[1]
        old_w = linear.weight.data          # [D, old_dim]（student chan_concat 后为 132）
        old_dim = old_w.shape[1]
        D = old_w.shape[0]
        patch = self._mask_patch_dim()
        new_dim = old_dim + patch
        new_linear = nn.Linear(new_dim, D, bias=False, device=old_w.device, dtype=old_w.dtype)
        new_linear.weight.data.zero_()
        # 运行时布局：padding 恒为最后 patch 维；在其前插入 car_mask 段（zero-init）。
        new_linear.weight.data[:, : old_dim - patch] = old_w[:, : old_dim - patch]   # source|ref
        new_linear.weight.data[:, old_dim - patch: old_dim] = 0.0                     # car_mask
        new_linear.weight.data[:, old_dim:] = old_w[:, old_dim - patch:]              # padding 后移
        dit.x_embedder.proj[1] = new_linear
        dit.x_embedder.dim = new_dim
        print(f"[car_mask] x_embedder expanded {old_dim} -> {new_dim} (source|ref|car_mask|padding)", flush=True)

    def _migrate_mask_xembedder(self, unet_sd):
        """把 ckpt 的 132 维 x_embedder 权重迁移进当前 136 维（插入 car_mask 段=0，padding 后移）。

        ckpt 运行时布局：[source 0:64 | ref 64:128 | padding 128:132]。
        若 ckpt 已是 136（从带 mask 的 ckpt 续训）则直接 copy。
        """
        key = self._find_xembed_weight_key(unet_sd)
        if key is None:
            print("[car_mask] x_embedder weight key not found in ckpt; skip migration", flush=True)
            return
        src = unet_sd[key]
        if not torch.is_tensor(src):
            return
        w = self._get_dit().x_embedder.proj[1].weight.data   # [D, new_dim]
        patch = self._mask_patch_dim()
        if src.shape[1] == w.shape[1]:
            w.copy_(src.to(w.dtype))
            print(f"[car_mask] x_embedder straight-loaded ({src.shape[1]}-dim)", flush=True)
            return
        old_dim = src.shape[1]
        if old_dim + patch != w.shape[1]:
            raise ValueError(
                f"Unexpected x_embedder ckpt shape {tuple(src.shape)} vs model {tuple(w.shape)} "
                f"(expected model = ckpt + {patch})"
            )
        s = src.to(w.dtype)
        w[:, : old_dim - patch] = s[:, : old_dim - patch]     # source|ref 原样
        w[:, old_dim - patch: old_dim] = 0.0                  # car_mask zero-init
        w[:, old_dim:] = s[:, old_dim - patch:]               # padding 后移
        print(f"[car_mask] x_embedder migrated {old_dim} -> {w.shape[1]} (car_mask zero-init)", flush=True)

    def _car_mask_channel(self, car_mask, like):
        """构造与 ref_latent 对齐的 car-mask 通道 [B,1,T,Hl,Wl]（1=车身/待生成区）。

        like: ref_latent [B,C,T,Hl,Wl]，用于取目标 latent 分辨率/dtype/device。
        car_mask 缺失时返回全 0（等价于不加 mask 贡献）。
        """
        B, _, T, Hl, Wl = like.shape
        if car_mask is None:
            return torch.zeros(B, 1, T, Hl, Wl, device=like.device, dtype=like.dtype)
        m = car_mask if torch.is_tensor(car_mask) else torch.as_tensor(car_mask)
        m = m.to(device=like.device, dtype=torch.float32)
        while m.dim() < 4:
            m = m.unsqueeze(0)                 # [H,W]->[1,H,W]->[1,1,H,W]
        if m.shape[1] != 1:
            m = m[:, :1]
        if m.max() > 1.5:                       # 兼容 uint8 (>127 视为车身)
            m = (m > 127).float()
        if tuple(m.shape[-2:]) != (Hl, Wl):
            m = torch.nn.functional.interpolate(m, size=(Hl, Wl), mode="nearest")
        m = m.unsqueeze(2)                      # [B,1,1,Hl,Wl]
        if T != 1:
            m = m.expand(B, 1, T, Hl, Wl)
        return m.to(dtype=like.dtype)

    # ─────────────────────────── teacher (multi-step RF generator) ───────────────────────────
    def _teacher_patch_dim(self):
        dit = self._get_dit()
        sps = dit.x_embedder.spatial_patch_size
        tps = getattr(dit.x_embedder, "temporal_patch_size", 1)
        return sps * sps * tps

    def _install_chan_concat_teacher(self):
        """Teacher input: target + source + optional ref + padding (no-ref: 132 dims).

        Reference-enabled layout: [noisy_target(16) | source(16) | ref(16) | padding(1)] = 49ch.

        After PatchEmbed Rearrange 'b c (t r) (h m) (w n) -> b t h w (c r m n)' (c-major, patch=2x2
        -> 4 dims/channel), the 196-dim weight layout is:
          0:64    noisy target latent (the RF state being denoised; skip-connection source)
          64:128  source (GS render) condition latent
          128:192 warped reference condition latent
          192:196 padding mask (appended by DiT.prepare_embedded_sequence)
        Base x_embedder is Linear(68, D) for [main(16)|padding(1)] = [main(64)|padding(4)].
        """
        dit = self._get_dit()
        linear = dit.x_embedder.proj[1]
        old_weight = linear.weight.data          # [D, 68] = [main(64) | padding(4)]
        D = old_weight.shape[0]
        patch = self._teacher_patch_dim()        # 4
        main_dim = 16 * patch                    # 64
        pad_dim = 1 * patch                      # 4
        condition_count = 2 if self.use_reference_image else 1
        new_dim = main_dim * (1 + condition_count) + pad_dim  # ref:196, no-ref:132
        new_linear = nn.Linear(new_dim, D, bias=False, device=old_weight.device, dtype=old_weight.dtype)
        new_linear.weight.data.zero_()
        # warm-start target & source slots from base main encoder; padding slot from base padding
        new_linear.weight.data[:, 0:main_dim] = old_weight[:, 0:main_dim]
        new_linear.weight.data[:, main_dim:2 * main_dim] = old_weight[:, 0:main_dim]
        new_linear.weight.data[:, -pad_dim:] = old_weight[:, main_dim:main_dim + pad_dim]
        dit.x_embedder.proj[1] = new_linear
        dit.x_embedder.dim = new_dim
        print(f"[teacher] x_embedder expanded {old_weight.shape[1]} -> {new_dim} (target|source|ref|padding)")

    @staticmethod
    def _find_xembed_weight_key(unet_sd):
        if unet_sd is None:
            return None
        for k in unet_sd.keys():
            if k.endswith("x_embedder.proj.1.weight"):
                return k
        return None

    def _migrate_student_xembedder(self, unet_sd):
        """Migrate student inputs into teacher layout: no-ref 68->132, ref 132->196.
        Matching teacher weights are loaded unchanged.

        Student 132-dim layout (its DiT input was [source(16)|ref(16)|padding(1)]):
          0:64    source encoding
          64:128  ref encoding (contiguous, channel order preserved)
          128:132 padding (multiplied all-zero padding -> near-unused)
        Teacher 196-dim layout: [target(0:64)|source(64:128)|ref(128:192)|padding(192:196)]
        """
        key = self._find_xembed_weight_key(unet_sd)
        if key is None:
            print("[teacher] x_embedder weight key not found in ckpt; skip migration")
            return
        student_w = unet_sd[key]
        if not torch.is_tensor(student_w):
            return
        w = self._get_dit().x_embedder.proj[1].weight.data
        patch = self._teacher_patch_dim()
        main_dim = 16 * patch
        student_dim = (2 if self.use_reference_image else 1) * main_dim + patch
        if student_w.shape[1] == w.shape[1]:
            w.copy_(student_w.to(w.dtype))       # resuming a teacher ckpt -> straight load
            print(f"[teacher] x_embedder straight-loaded ({student_w.shape[1]}-dim)")
            return
        if student_w.shape[1] != student_dim:
            raise ValueError(f"Unexpected teacher initialization x_embedder shape {tuple(student_w.shape)}; expected student {student_dim} or teacher {w.shape[1]}")
        s = student_w.to(w.dtype)
        w[:, 0:main_dim] = s[:, 0:main_dim]                            # target <- source/main (warm start)
        w[:, main_dim:2 * main_dim] = s[:, 0:main_dim]                 # source <- source/main (exact)
        if self.use_reference_image:
            w[:, 2 * main_dim:3 * main_dim] = s[:, main_dim:2 * main_dim]
        w[:, -patch:] = s[:, -patch:]  # preserve padding for either layout
        print(f"[teacher] x_embedder migrated {student_w.shape[1]} -> {w.shape[1]} "
              f"(target<-src, source<-src, ref<-ref)")

    def _init_teacher_cond_scale(self):
        """Fixed scale for clean condition latents (source/ref), matching what the student
        x_embedder saw: c_in at the student's fixed sigma (timestep/1000). Sigma-invariant so the
        condition encoding does not drift across the sampling trajectory."""
        if self._teacher_cond_scale_cfg is not None:
            self.teacher_cond_scale = float(self._teacher_cond_scale_cfg)
        else:
            sigma_ref = float(self.timesteps_int) / 1000.0
            try:
                with torch.no_grad():
                    s = torch.full((1, 1, 1, 1, 1), sigma_ref, device="cuda", dtype=torch.float32)
                    _, _, c_in, _ = self.unet.scaling(sigma=s)
                    self.teacher_cond_scale = float(c_in.reshape(-1)[0].item())
            except Exception as exc:
                print(f"[teacher][WARN] cond_scale auto-compute failed ({exc}); fallback 1.0")
                self.teacher_cond_scale = 1.0
        print(f"[teacher] cond_scale={self.teacher_cond_scale:.4f} (sigma_ref={self.timesteps_int/1000.0})")

    def sample_batch_image(self):
        #h, w = 384, 640
        #h, w = 768, 1360
        h, w = 544, 960
        
        batch_size = self.batch_size
        data_batch = {
            "dataset_name": "image_data",
            "images": torch.zeros(batch_size, 3, h, w).cuda(),
            # Use bfloat16 for all float tensors that get passed to the DiT,
            # to avoid float32/bfloat16 dtype mismatch in MiniTrainDIT
            "t5_text_embeddings": torch.zeros(batch_size, 512, 1024, dtype=torch.bfloat16).cuda(),
            "fps": torch.ones((batch_size,)).cuda() * 24,
            "padding_mask": torch.zeros(batch_size, 1, h, w, dtype=torch.bfloat16).cuda(),
        }
        return data_batch


    def initialize_cosmos_model(self):
        global config, _MODEL_SIZE, _FAST_TOKENIZER
        runtime_ms = os.environ.get("SIMWORLD_COSMOS_MODEL_SIZE", _MODEL_SIZE)
        runtime_ft = runtime_ms == "0.6B" and os.environ.get("SIMWORLD_COSMOS_FAST_TOKENIZER", "1") != "0"
        if (runtime_ms, runtime_ft) != (_MODEL_SIZE, _FAST_TOKENIZER):
            _MODEL_SIZE, _FAST_TOKENIZER = runtime_ms, runtime_ft
            config = get_cosmos_predict2_text2image_pipeline(
                model_size=_MODEL_SIZE, fast_tokenizer=_FAST_TOKENIZER
            )
            config.guardrail_config.enabled = False
            config.dit_path = os.environ.get(
                "SIMWORLD_TOKENIZER_MODEL", os.path.join(_TOKENIZER_DIR_NAS, "model_fast_tokenizer.pt")
            )
            config.tokenizer["vae_pth"] = os.environ.get(
                "SIMWORLD_TOKENIZER_VAE", os.path.join(_TOKENIZER_DIR_NAS, "tokenizer_fast.pth")
            )
        else:
            if "SIMWORLD_TOKENIZER_MODEL" in os.environ:
                config.dit_path = os.environ["SIMWORLD_TOKENIZER_MODEL"]
            if "SIMWORLD_TOKENIZER_VAE" in os.environ:
                config.tokenizer["vae_pth"] = os.environ["SIMWORLD_TOKENIZER_VAE"]

        model = Text2ImagePipeline.from_config(
            config,
            dit_path=config.dit_path,
            use_text_encoder = False
        )
        
        
        ##### conditioning
        conditioner = model.conditioner
        data_batch = self.sample_batch_image()
        is_image_batch = True
        
        condition, uncondition = conditioner.get_condition_uncondition(data_batch)
        del condition
        
        uncondition = uncondition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
        self.condition = uncondition

        self.unet = model#.net # MiniTrainDIT
        vae = model.tokenizer #model.tokenizer <projects.cosmos.diffusion.v2.tokenizers.wan2pt1.Wan2pt1VAEInterface object at 0x155401d12c20>
        if not isinstance(vae, nn.Module):
            # Standard (non-fast) Cosmos tokenizer: wrap for the harness APIs.
            vae = _StandardTokenizerFacade(vae)

        self.sigma_data = model.sigma_data  
        self.vae = vae
              

        print('=' * 50)
        print('SUCCESS in initializing Cosmos Model')
        print(f"Number of parameters in UNet: {sum(p.numel() for p in self.unet.parameters() ) / 1e6:.2f}M")
        print(f"Number of parameters in VAE: {sum(p.numel() for p in self.vae.parameters()) / 1e6:.2f}M")
        print('=' * 50)

        self.unet.to("cuda")
        self.vae.to("cuda")
        
    def vae_encode(self, state: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and state.shape[0] > 4:
            return torch.cat(
                [self.vae_encode(state[i : i + 4]) for i in range(0, state.shape[0], 4)],
                dim=0,
            )
        in_dtype = state.dtype
        if hasattr(self.vae, "encoder") and hasattr(self.vae, "normalize_latent"):
            encoder_dtype = _get_module_param_dtype(
                self.vae.encoder,
                getattr(self.vae, "latent_mean", state).dtype,
            )
            if not self.vae.squeeze_for_image:
                assert state.shape[2] == 1, f"Expect the number of frames {state.shape[2]} to be 1"
            encoder_input = state.to(encoder_dtype)
            if self.vae.squeeze_for_image and not getattr(self.vae, "_use_skip_adapter", False):
                encoder_input = encoder_input.squeeze(2)
            latent = self.vae.encoder(encoder_input)
            if isinstance(latent, tuple):
                latent = latent[0]
            if self.vae.squeeze_for_image and not getattr(self.vae, "_use_skip_adapter", False):
                latent = latent.unsqueeze(2)
            if self.vae.apply_mean_std:
                latent = _vae_normalize_latent(self.vae, latent)
        else:
            vae_wrapper = self.vae.model
            vae_model = vae_wrapper.model
            with vae_wrapper.context:
                if not vae_wrapper.is_amp:
                    # Cast to the encoder's actual dtype so a decode-chain fp32
                    # promotion never breaks the bf16 encode path.
                    state = state.to(_get_module_param_dtype(vae_model.encoder, vae_wrapper.dtype))
                latent = vae_model.encode(state, vae_wrapper.scale)
            num_frames = latent.shape[2]
            if num_frames == 1:
                latent = (latent - vae_wrapper.img_mean.type_as(latent)) / vae_wrapper.img_std.type_as(latent)
            else:
                latent = (
                    latent - vae_wrapper.video_mean[:, :, :num_frames].type_as(latent)
                ) / vae_wrapper.video_std[:, :, :num_frames].type_as(latent)
        latent = latent.to(in_dtype)
        return latent * self.sigma_data        

    def vae_decode(self, latent: torch.Tensor) -> torch.Tensor:
        latent = latent / self.sigma_data
        in_dtype = latent.dtype
        if hasattr(self.vae, "decoder") and hasattr(self.vae, "denormalize_latent"):
            decoder_dtype = _get_module_param_dtype(
                self.vae.decoder,
                getattr(self.vae, "latent_mean", latent).dtype,
            )
            if self.vae.apply_mean_std:
                latent = _vae_denormalize_latent(self.vae, latent.to(decoder_dtype))
            else:
                latent = latent.to(decoder_dtype)
            if self.vae.squeeze_for_image and not getattr(self.vae, "_use_skip_adapter", False):
                latent = latent.squeeze(2)
            decoded = self.vae.decoder(latent)
            if self.vae.squeeze_for_image and not getattr(self.vae, "_use_skip_adapter", False):
                decoded = decoded.unsqueeze(2)
        else:
            vae_wrapper = self.vae.model
            vae_model = vae_wrapper.model
            num_frames = latent.shape[2]
            if num_frames == 1:
                latent = latent * vae_wrapper.img_std.type_as(latent) + vae_wrapper.img_mean.type_as(latent)
            else:
                latent = (
                    latent * vae_wrapper.video_std[:, :, :num_frames].type_as(latent)
                    + vae_wrapper.video_mean[:, :, :num_frames].type_as(latent)
                )
            with vae_wrapper.context:
                if not vae_wrapper.is_amp:
                    # Cast to the decoder's actual dtype: identical to the old
                    # wrapper-dtype cast while everything is bf16, and keeps the
                    # promoted fp32 decode chain consistent.
                    latent = latent.to(_get_module_param_dtype(vae_model.decoder, vae_wrapper.dtype))
                decoded = vae_model.decode(latent, vae_wrapper.scale)
        return decoded.to(in_dtype)
        
    def set_eval(self):
        self.unet.eval()
        self.vae.eval()
        if hasattr(self, 'ref_token_adapter'):
            self.ref_token_adapter.eval()
            self.ref_token_adapter.requires_grad_(False)
        self.ref_detail_adapter.eval()
        self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.ref_detail_adapter.requires_grad_(False)

    def _set_ref_token_adapter_grad_policy(self):
        if hasattr(self, 'ref_token_adapter'):
            if self.use_ref_cross_attn:
                self.ref_token_adapter.requires_grad_(True)
            else:
                self.ref_token_adapter.requires_grad_(False)

    def set_train(self):
        self.unet.train()
        
        if self.train_full_unet:
            self.unet.requires_grad_(True)
            #self.unet.net_ema.requires_grad_(False)
        else:
            raise ValueError('!! train partial Unet not implemented')
            
            
        self.vae.train()
        self.vae.requires_grad_(True)
        if hasattr(self, 'ref_token_adapter'):
            self.ref_token_adapter.train()
        self.ref_detail_adapter.train()
        self._set_ref_token_adapter_grad_policy()
        self.ref_detail_adapter.requires_grad_(self.use_ref_detail_adapter)
        
        for name, param in self.vae.named_parameters():
            if "time_conv" in name:
                param.requires_grad = False
                print("set ", name, "grad to be false")
                
            
        if self.freeze_vae:
            self.vae.requires_grad_(False)
            self.vae.eval()

        if self.freeze_vae_encoder:
            self.vae.encoder.eval()
            # self.vae.encoder.requires_grad_(False)
            for param in self.vae.encoder.parameters():
                param.requires_grad = False

    def _clone_condition(self, crossattn_emb=None):
        kwargs = self.condition.to_dict(skip_underscore=False)
        if crossattn_emb is not None:
            kwargs["crossattn_emb"] = crossattn_emb
        return type(self.condition)(**kwargs)

    def _expand_condition_tensor(self, value, batch_size, field_name):
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            return value
        if value.shape[0] == batch_size:
            return value
        if value.shape[0] == 1:
            return value.expand(batch_size, *value.shape[1:])
        raise ValueError(
            f"Condition field '{field_name}' has batch dimension {value.shape[0]}, "
            f"but current input batch size is {batch_size}"
        )

    def _build_condition_for_batch(self, batch_size, crossattn_emb=None):
        kwargs = self.condition.to_dict(skip_underscore=False)
        if crossattn_emb is not None:
            kwargs["crossattn_emb"] = crossattn_emb
        for key, value in list(kwargs.items()):
            kwargs[key] = self._expand_condition_tensor(value, batch_size, key)
        return type(self.condition)(**kwargs)

    def _sigma_for_batch(self, batch_size, dtype, device):
        return torch.full(
            (batch_size,),
            self.timesteps_int / 1000,
            device=device,
            dtype=dtype,
        )

    def _encode_reference_tokens(self, ref_latent):
        # Determine DiT parameter dtype robustly via an actual parameter
        dit_dtype = self._get_dit().blocks[0].self_attn.q_proj.weight.dtype
        ref_tokens = self.ref_token_adapter(ref_latent.float())
        return ref_tokens.to(device=ref_latent.device, dtype=dit_dtype)

    @staticmethod
    def _build_ref_keep_mask(ref_mask, target_hw, device, dtype):
        m = ref_mask if torch.is_tensor(ref_mask) else torch.as_tensor(ref_mask)
        m = m.float()
        while m.dim() < 4:
            m = m.unsqueeze(0)          # [H,W]->[1,H,W]->[1,1,H,W]
        if m.shape[1] != 1:
            m = m[:, :1]
        if m.max() > 1.5:               # 兼容 uint8 (>127 视为屏蔽)
            m = (m > 127).float()
        if m.shape[-2:] != tuple(target_hw):
            m = torch.nn.functional.interpolate(m, size=tuple(target_hw), mode="nearest")
        return (1.0 - m).to(device=device, dtype=dtype)  # [B,1,H,W]

    @classmethod
    def _apply_ref_mask_to_latent(cls, ref_latent, ref_mask):
        """把车身 mask 施加到 ref_latent, 屏蔽参考图(旧车型)车身区域.
        Args:
            ref_latent: [B, C, T, Hl, Wl] (5D) 或 [B, C, Hl, Wl] (4D).
            ref_mask:   0/1 mask, 1.0 = 车身(需屏蔽); 接受 [H,W]/[1,H,W]/[B,1,H,W].
                        分辨率任意, 内部按 nearest 下采样到 latent 分辨率.
        """
        if ref_mask is None:
            return ref_latent
        Hl, Wl = ref_latent.shape[-2], ref_latent.shape[-1]
        keep = cls._build_ref_keep_mask(ref_mask, (Hl, Wl), ref_latent.device, ref_latent.dtype)  # [B,1,Hl,Wl]
        if ref_latent.dim() == 5:
            keep = keep.unsqueeze(2)    # [B,1,1,Hl,Wl] 广播到 C,T
        return ref_latent * keep

    def _clear_decoder_reference_state(self):
        return None

    def _chan_concat_denoise(self, xt_32ch, xt_16ch_orig, sigma_B_T, condition):
        from einops import rearrange as _rearrange
        # Handle sigma that may be 1D [B] or 2D [B, T]
        sigma = sigma_B_T
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(1)  # [B] → [B, 1]
        sigma_B_1_T_1_1 = _rearrange(sigma, "b t -> b 1 t 1 1")
        c_skip, c_out, c_in, c_noise = self.unet.scaling(sigma=sigma_B_1_T_1_1)

        net_output = self.unet.dit(
            x_B_C_T_H_W=(xt_32ch * c_in).to(**self.unet.tensor_kwargs),
            timesteps_B_T=c_noise.squeeze(dim=[1, 3, 4]).to(**self.unet.tensor_kwargs),
            **condition.to_dict(),
        ).float()

        # Use original 16-ch input for skip connection
        x0_pred = c_skip * xt_16ch_orig.float() + c_out * net_output
        return x0_pred

    # ─────────────────────────── teacher denoise / train / sample ───────────────────────────
    def _teacher_get_scheduler(self):
        """Return a RectifiedFlowAB2Scheduler matching teacher_sigma_max (recreate if needed)."""
        from cosmos_predict2.schedulers.rectified_flow_scheduler import RectifiedFlowAB2Scheduler
        sched = getattr(self.unet, "scheduler", None)
        need_new = sched is None
        if not need_new:
            try:
                need_new = abs(float(sched.config.sigma_max) - float(self.teacher_sigma_max)) > 1e-6
            except Exception:
                need_new = True
        if need_new:
            sched = RectifiedFlowAB2Scheduler(sigma_min=0.002, sigma_max=float(self.teacher_sigma_max))
            self.unet.scheduler = sched
        return sched

    def teacher_denoise(self, z_t, sigma_B, cond_latents, condition):
        """Rectified-flow denoise for the teacher.

        z_t: [B,16,1,Hl,Wl] noisy TARGET latent (the RF state). cond_latents: [B,32,1,Hl,Wl] =
        cat([source, ref]). Only z_t is scaled by c_in(sigma); conditions use a fixed sigma-invariant
        cond_scale so the condition encoding does not drift across the trajectory. The skip connection
        uses z_t, making x0_pred a proper rectified-flow x0 estimate.
        """
        from einops import rearrange as _rearrange
        sigma = sigma_B
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(1)                       # [B] -> [B,1]
        sigma = sigma.to(torch.float32)
        sigma_B_1_T_1_1 = _rearrange(sigma, "b t -> b 1 t 1 1")
        c_skip, c_out, c_in, c_noise = self.unet.scaling(sigma=sigma_B_1_T_1_1)
        z_t = z_t.to(torch.float32)
        cond = cond_latents.to(torch.float32)
        x_in = torch.cat([z_t * c_in, cond * self.teacher_cond_scale], dim=1)   # [B,48,1,Hl,Wl]
        # DiT 在 bf16 autocast 下前向：与训练（accelerate mixed_precision=bf16）及生产推理一致。
        # condition 携带 bf16 张量（crossattn_emb / padding_mask），而 promote 后的 DiT 权重是 fp32，
        # 采样路径无 accelerator autocast，必须显式 autocast 否则 cross-attn k_proj 处 bf16×fp32 冲突。
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            net_output = self.unet.dit(
                x_B_C_T_H_W=x_in.to(**self.unet.tensor_kwargs),
                timesteps_B_T=c_noise.squeeze(dim=[1, 3, 4]).to(**self.unet.tensor_kwargs),
                **condition.to_dict(),
            ).float()
        x0_pred = c_skip * z_t + c_out * net_output
        return x0_pred

    def _teacher_encode_conditions(self, x_src, ref, ref_mask):
        """Encode source (+ masked ref) -> [B,32,1,Hl,Wl] condition latent (no grad)."""
        with torch.no_grad():
            src_latent = self.vae_encode(x_src[:, :, None, :, :])
            if not self.use_reference_image:
                if ref is not None or ref_mask is not None:
                    raise ValueError("No-ref teacher does not accept reference inputs")
                return src_latent
            if self.use_reference_image and ref is not None:
                ref_latent = self.vae_encode(ref[:, :, None, :, :])
                if ref_mask is not None:
                    ref_latent = self._apply_ref_mask_to_latent(ref_latent, ref_mask)
            else:
                ref_latent = torch.zeros_like(src_latent)
            return torch.cat([src_latent, ref_latent], dim=1)

    def teacher_forward(self, x_tgt, x_src, ref=None, ref_mask=None):
        """Teacher rectified-flow training step: noise the TARGET latent at a random sigma, predict
        x0, and apply the native per-sigma EDM/RF loss weights. Latent-space objective (no decode)."""
        B = x_tgt.shape[0]
        with torch.no_grad():
            z_0 = self.vae_encode(x_tgt[:, :, None, :, :]).to(torch.float32)
        cond_latents = self._teacher_encode_conditions(x_src, ref, ref_mask)
        sched = self._teacher_get_scheduler()
        sigma_B = sched.sample_sigma(B).to(device=z_0.device, dtype=torch.float32)
        eps = torch.randn(z_0.shape, device=z_0.device, dtype=torch.float32)
        z_t = z_0 + eps * sigma_B.view(B, 1, 1, 1, 1)
        condition = self._build_condition_for_batch(B)
        x0_pred = self.teacher_denoise(z_t, sigma_B, cond_latents, condition)
        sd = float(self.sigma_data)
        weights = (sigma_B ** 2 + sd ** 2) / (sigma_B * sd) ** 2               # [B]
        mse_per = ((z_0 - x0_pred) ** 2).mean(dim=(1, 2, 3, 4))                # [B]
        loss = (mse_per * weights).mean()
        return {
            "loss": loss,
            "prediction": x0_pred,
            "loss_mse": mse_per.mean().detach(),
            "sigma_mean": sigma_B.mean().detach(),
            "sigma_max": sigma_B.max().detach(),
        }

    @torch.no_grad()
    def teacher_sample(self, x_src, ref=None, ref_mask=None, num_steps=None, seed=None,
                       sigma_max=None, init_mode="noise", final_denoise=True):
        """RF sampling; source initialization is an explicit SDEdit inference option.

        Defaults preserve the original training/evaluation trajectory, including
        the final clean estimate. sigma_max is never silently changed by steps.
        """
        import math
        from cosmos_predict2.schedulers.rectified_flow_scheduler import RectifiedFlowAB2Scheduler
        nsteps = self.teacher_num_sampling_steps if num_steps is None else num_steps
        if isinstance(nsteps, bool) or int(nsteps) != nsteps or nsteps < 1:
            raise ValueError("num_steps must be a positive integer")
        nsteps = int(nsteps)
        raw_smax = self.teacher_sigma_max if sigma_max is None else sigma_max
        if isinstance(raw_smax, bool) or not isinstance(raw_smax, (int, float)):
            raise ValueError("sigma_max must be numeric")
        smax = float(raw_smax)
        if not math.isfinite(smax) or smax <= 0.002:
            raise ValueError("sigma_max must be finite and greater than 0.002")
        if init_mode not in ("noise", "source"):
            raise ValueError("init_mode must be noise or source")
        if not isinstance(final_denoise, bool):
            raise TypeError("final_denoise must be boolean")
        B, device = x_src.shape[0], x_src.device
        cond_latents = self._teacher_encode_conditions(x_src, ref, ref_mask).to(torch.float32)
        condition = self._build_condition_for_batch(B)
        # Inference-only schedule cache. Training's sample_sigma scheduler is untouched.
        sched_key = (nsteps, smax, str(device))
        if getattr(self, "_cached_infer_sched_key", None) != sched_key:
            sched = RectifiedFlowAB2Scheduler(sigma_min=0.002, sigma_max=smax)
            sched.set_timesteps(nsteps, device=device)
            self._cached_infer_sched = sched
            self._cached_infer_sched_key = sched_key
        sched = self._cached_infer_sched
        _, _, _, Hl, Wl = cond_latents.shape
        gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None
        eps = torch.randn((B, 16, 1, Hl, Wl), device=device, dtype=torch.float32, generator=gen)
        z = eps * smax
        if init_mode == "source":
            z = z + cond_latents[:, :16]
        x0_prev = None
        for i in range(len(sched.timesteps)):
            sigma_t = sched.sigmas[i].to(device=device, dtype=torch.float32)
            x0_pred = self.teacher_denoise(z, sigma_t.repeat(B), cond_latents, condition)
            z, x0_prev = sched.step(x0_pred=x0_pred, i=i, sample=z, x0_prev=x0_prev)
        if final_denoise:
            sigma_min = sched.sigmas[-1].to(device=device, dtype=torch.float32)
            z = self.teacher_denoise(z, sigma_min.repeat(B), cond_latents, condition)
        return self.vae_decode(z)[:, :, 0].clamp(-1, 1)
    def forward(self, x, timesteps=None, ref=None, ref_mask=None, car_mask=None, return_ref_recon=False, teacher_src=None):

        if self.teacher_mode:
            # Route through forward() so DDP.forward triggers gradient sync.
            # x = target image (x_tgt), teacher_src = source image (x_src).
            return self.teacher_forward(x, teacher_src, ref=ref, ref_mask=ref_mask)

        assert (timesteps is None) != (self.timesteps is None), "Either timesteps or self.timesteps should be provided"
        assert len(x.shape) == 4 
        if ref is not None:
            assert len(ref.shape) == 4, f"Expected ref to have shape [B, C, H, W], got {tuple(ref.shape)}"
            assert ref.shape[0] == x.shape[0], f"ref batch {ref.shape[0]} != input batch {x.shape[0]}"

        self._clear_decoder_reference_state()
        x = x[:, :, None, :, :]
        unet_input = self.vae_encode(x)
        reference_skip_acts = None
        unet_input_orig = None   # used for chan_concat skip connection
        batch_size = unet_input.shape[0]

        ref_condition = self._build_condition_for_batch(batch_size)

        if self.use_reference_image:
            ref_image = ref if ref is not None else x[:, :, 0]
            ref_latent = self.vae_encode(ref_image[:, :, None, :, :])

            if ref is not None and ref_mask is not None:
                ref_latent = self._apply_ref_mask_to_latent(ref_latent, ref_mask)

            # Store original 16-ch input for skip connection in denoise residual
            unet_input_orig = unet_input
            unet_input = torch.cat([unet_input, ref_latent], dim=1)
            if self.use_car_mask_channel:
                # 追加 1 路 car-mask 通道（形状 [B,1,1,Hl,Wl]）→ [B,33,1,Hl,Wl]
                unet_input = torch.cat(
                    [unet_input, self._car_mask_channel(car_mask, ref_latent)], dim=1
                )
            if self.use_ref_cross_attn:
                ref_tokens = self._encode_reference_tokens(ref_latent)
                ref_condition = self._build_condition_for_batch(batch_size, crossattn_emb=ref_tokens)
            if self.use_ref_detail_adapter:
                reference_skip_acts = ref_latent
        else:
            # no-ref 模式：skip connection 直接用源 latent（与官方 pretrained_fixer 68 维结构一致）
            unet_input_orig = unet_input
        
        sigma_B_T = self._sigma_for_batch(batch_size, unet_input.dtype, unet_input.device)
        
        model_pred = self._chan_concat_denoise(unet_input, unet_input_orig, sigma_B_T, ref_condition)

        output_image = self.vae_decode(model_pred)
        if self.use_ref_detail_adapter and reference_skip_acts is not None:
            detail_residual = self.ref_detail_adapter(reference_skip_acts, output_image.shape[-2:])
            if detail_residual is not None:
                if ref is not None and ref_mask is not None:
                    keep = self._build_ref_keep_mask(
                        ref_mask, detail_residual.shape[-2:],
                        detail_residual.device, detail_residual.dtype,
                    )  # [B,1,H,W]
                    detail_residual = detail_residual * keep
                output_image = output_image + detail_residual.unsqueeze(2).to(output_image.dtype)
        
        output_image = output_image[:, :, 0]
        self._clear_decoder_reference_state()

        return output_image

    def save_model(self, outf, optimizer):
        sd = {}
        
        sd["state_dict_unet"] = self.unet.state_dict()
        sd["state_dict_vae"] = self.vae.state_dict()
        if hasattr(self, 'ref_token_adapter'):
            sd["state_dict_ref_token_adapter"] = self.ref_token_adapter.state_dict()
        sd["state_dict_ref_detail_adapter"] = self.ref_detail_adapter.state_dict()
        
        sd["optimizer"] = optimizer.state_dict()
        
        torch.save(sd, outf)
