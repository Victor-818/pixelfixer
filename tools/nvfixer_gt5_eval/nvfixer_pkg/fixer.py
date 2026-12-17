import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as nnf

try:
    from .src.pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo
    from .src.config_train import load_infer_settings
except ImportError:
    from src.pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo
    from src.config_train import load_infer_settings


class NvFixerFixer:
    def __init__(self, cfg):
        self.config = cfg

        self.seed = self._cfg_get("seed", 42)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        raw_nvfixer_ckpt = self._cfg_get("nvfixer_ckpt", None)
        if not raw_nvfixer_ckpt:
            raise ValueError("NvFixerFixer requires cfg.nvfixer_ckpt")
        self.nvfixer_ckpt = str(raw_nvfixer_ckpt)
        self.weights_path = self._resolve_weights_path(raw_nvfixer_ckpt)

        infer_cfg = load_infer_settings(self.config, tag="NVFIXER")
        self.nvfixer_train_config = infer_cfg.get("nvfixer_train_config", {})
        # car_mask 通道（B1 harmonization）：从 ckpt 的 train_config.yaml 探测，
        # 决定 x_embedder 是否扩到 136 维以装载 v4（car_mask）权重。
        self.use_car_mask_channel = bool(self.nvfixer_train_config.get("use_car_mask_channel", False))
        print(f"[NVFIXER] use_car_mask_channel={self.use_car_mask_channel}")
        self.timestep = int(infer_cfg["timestep"])
        self.vae_skip_connection = bool(infer_cfg["vae_skip_connection"])
        self.use_reference_image = bool(self._cfg_get("use_reference_image", False))
        self.use_ref_cross_attn = bool(infer_cfg["use_ref_cross_attn"])
        self.use_ref_detail_adapter = bool(infer_cfg["use_ref_detail_adapter"])
        self.ref_token_count = int(infer_cfg["ref_token_count"])
        self.ref_inject_mode = str(infer_cfg.get("ref_inject_mode", "none"))
        self.ref_tokenizer_type = str(infer_cfg.get("ref_tokenizer_type", "avgpool"))
        self.vae_ref_skip = bool(infer_cfg.get("vae_ref_skip", False))
        # teacher（多步 RF 生成）推理：从 ckpt 的 train_config.yaml 自动探测；student 默认 False
        self.teacher_mode = bool(infer_cfg.get("teacher_mode", False))
        self.teacher_num_sampling_steps = int(infer_cfg.get("teacher_num_sampling_steps", 30))
        # 允许调用方通过 sample_steps 或 teacher_num_sampling_steps 显式覆盖采样步数（支持多步扩散设置）
        custom_steps = self._cfg_get("sample_steps", None)
        if custom_steps is None:
            custom_steps = self._cfg_get("teacher_num_sampling_steps", None)
        if custom_steps is not None and str(custom_steps).strip() != "":
            self.teacher_num_sampling_steps = max(1, int(custom_steps))

        model_size = infer_cfg.get("cosmos_model_size") or self._cfg_get("cosmos_model_size")
        if model_size == "2B":
            import os
            os.environ["SIMWORLD_COSMOS_MODEL_SIZE"] = "2B"
            os.environ["SIMWORLD_COSMOS_FAST_TOKENIZER"] = "0"
            base_2b_dit = Path("/cpfs/batch_inference_models/cosmos2/Cosmos-Predict2-2B-Text2Image/model.pt")
            base_2b_vae = Path("/cpfs/batch_inference_models/cosmos2/Cosmos-Predict2-2B-Text2Image/tokenizer/tokenizer.pth")
            if base_2b_dit.is_file():
                os.environ.setdefault("SIMWORLD_TOKENIZER_MODEL", str(base_2b_dit))
            if base_2b_vae.is_file():
                os.environ.setdefault("SIMWORLD_TOKENIZER_VAE", str(base_2b_vae))

        self.teacher_sigma_max = float(infer_cfg.get("teacher_sigma_max", 80.0))
        self.teacher_cond_scale = infer_cfg.get("teacher_cond_scale", None)
        self.compile_pipeline = bool(self._cfg_get("compile_pipeline", False))
        self.default_height = int(infer_cfg["image_height"])
        self.default_width = int(infer_cfg["image_width"])

        print(f"[NVFIXER] train_config={infer_cfg.get('train_config_path')}")
        print(
            f"[NVFIXER] timestep={self.timestep} "
            f"use_ref_cross_attn={self.use_ref_cross_attn} "
            f"use_ref_detail_adapter={self.use_ref_detail_adapter} "
            f"ref_inject_mode={self.ref_inject_mode} "
            f"ref_tokenizer_type={self.ref_tokenizer_type} "
            f"vae_ref_skip={self.vae_ref_skip} "
            f"image_size={self.default_height}x{self.default_width}"
        )
        print(f"[NVFIXER] nvfixer_ckpt={self.nvfixer_ckpt}")
        if self.teacher_mode:
            print(f"[NVFIXER] teacher_mode=True num_sampling_steps={self.teacher_num_sampling_steps} "
                  f"sigma_max={self.teacher_sigma_max} cond_scale={self.teacher_cond_scale}")
        print(f"[NVFIXER] Loading model from {self.weights_path} ...")
        model_kwargs = dict(
            pretrained_path=self.weights_path,
            timestep=self.timestep,
            vae_skip_connection=self.vae_skip_connection,
            batch_size=1,
        )
        # 这些开关必须始终显式传入：Pix2Pix_Turbo.__init__ 的默认值是
        # use_reference_image=True / use_ref_detail_adapter=True / ref_inject_mode=chan_concat，
        # no-ref ckpt 若走默认值会走 ref 分支（33ch->132维）或扩 x_embedder，与 68 维权重不匹配。
        model_kwargs.update(
            use_reference_image=self.use_reference_image,
            use_ref_cross_attn=self.use_ref_cross_attn,
            use_ref_detail_adapter=self.use_ref_detail_adapter,
            ref_token_count=self.ref_token_count,
            ref_tokenizer_type=self.ref_tokenizer_type,
            ref_inject_mode=self.ref_inject_mode,
            use_car_mask_channel=self.use_car_mask_channel,
        )
        # teacher_mode：x_embedder 扩到 196 维、推理走 teacher_sample 多步采样。
        # 必须显式传入，否则 196 维 teacher 权重装进 132 维 student 模型会形状不匹配。
        if self.teacher_mode:
            model_kwargs.update(
                teacher_mode=True,
                teacher_num_sampling_steps=self.teacher_num_sampling_steps,
                teacher_sigma_max=self.teacher_sigma_max,
                teacher_cond_scale=self.teacher_cond_scale,
                teacher_use_ema=bool(self._cfg_get("teacher_use_ema", False)),
            )
        model = Pix2Pix_Turbo(**model_kwargs).to(device=self.device, dtype=self.dtype)
        model.set_eval()

        compile_unsafe_modes = ("joint_self_attn", "chan_concat", "multiview_joint")
        if self.compile_pipeline and self.ref_inject_mode not in compile_unsafe_modes:
            try:
                model = torch.compile(model)
                print("[NVFIXER] torch.compile enabled")
            except Exception as e:
                print(f"[NVFIXER] torch.compile failed, fallback to eager: {e}")
        elif self.compile_pipeline and self.ref_inject_mode in compile_unsafe_modes:
            print(
                f"[NVFIXER] torch.compile disabled for ref_inject_mode={self.ref_inject_mode}", flush=True
            )

        self.model = model

    def _cfg_get(self, key, default=None):
        if isinstance(self.config, dict):
            return self.config.get(key, default)
        return getattr(self.config, key, default)

    @staticmethod
    def _resolve_weights_path(raw: str) -> str:
        p = Path(raw)
        if p.is_file():
            return str(p)
        for name in ("pretrained_fixer.pkl", "model.pkl"):
            candidate = p / name
            if candidate.is_file():
                return str(candidate)
        raise FileNotFoundError(
            f"[NVFIXER] nvfixer_ckpt should be a .pkl file or directory containing "
            f"pretrained_fixer.pkl or model.pkl, got: {raw}"
        )

    def fix_image_xpeng(
        self,
        input_image: torch.Tensor,
        ref_img: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        camera_name: Optional[str] = None,
        car_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _ = camera_name
        if input_image.dim() != 3:
            raise ValueError(f"Expected input_image [C,H,W], got {tuple(input_image.shape)}")
        if ref_img is not None and ref_img.dim() != 3:
            raise ValueError(f"Expected ref_img [C,H,W], got {tuple(ref_img.shape)}")

        input_device = input_image.device
        _, in_h, in_w = input_image.shape

        image_tensor = input_image.float().unsqueeze(0) / 255.0
        image_tensor = nnf.interpolate(
            image_tensor,
            size=(self.default_height, self.default_width),
            mode="bicubic",
            align_corners=False,
        )
        image_tensor = (image_tensor - 0.5) / 0.5
        image_tensor = image_tensor.to(device=self.device, dtype=self.dtype)

        ref_tensor = None
        if self.use_reference_image and ref_img is not None:
            ref_tensor = ref_img.float().unsqueeze(0) / 255.0
            ref_tensor = nnf.interpolate(
                ref_tensor,
                size=(self.default_height, self.default_width),
                mode="bicubic",
                align_corners=False,
            )
            ref_tensor = (ref_tensor - 0.5) / 0.5
            ref_tensor = ref_tensor.to(device=self.device, dtype=self.dtype)

        ref_mask_tensor = None
        if self.use_reference_image and ref_img is not None and ref_mask is not None:
            rm = ref_mask if torch.is_tensor(ref_mask) else torch.as_tensor(ref_mask)
            rm = rm.float()
            while rm.dim() < 4:
                rm = rm.unsqueeze(0)  # [H,W]->[1,H,W]->[1,1,H,W]
            if rm.shape[1] != 1:
                rm = rm[:, :1]
            if rm.max() > 1.5:
                rm = (rm > 127).float()
            rm = nnf.interpolate(
                rm,
                size=(self.default_height, self.default_width),
                mode="nearest",
            )
            ref_mask_tensor = rm.to(device=self.device, dtype=self.dtype)

        # car_mask 通道（1=车身/待生成区），与 ref_mask 同样 resize 到模型分辨率；
        # 仅在 use_car_mask_channel 模型下被 forward 消费，否则忽略。
        car_mask_tensor = None
        if car_mask is not None:
            cm = car_mask if torch.is_tensor(car_mask) else torch.as_tensor(car_mask)
            cm = cm.float()
            while cm.dim() < 4:
                cm = cm.unsqueeze(0)  # [H,W]->[1,H,W]->[1,1,H,W]
            if cm.shape[1] != 1:
                cm = cm[:, :1]
            if cm.max() > 1.5:
                cm = (cm > 127).float()
            cm = nnf.interpolate(
                cm,
                size=(self.default_height, self.default_width),
                mode="nearest",
            )
            car_mask_tensor = cm.to(device=self.device, dtype=torch.float32)

        with torch.inference_mode():
            with torch.autocast(
                device_type="cuda",
                dtype=self.dtype,
                enabled=(self.device.type == "cuda"),
            ):
                if self.teacher_mode:
                    # teacher：多步 RF 采样（@torch.no_grad），返回 [B,3,H,W] in [-1,1]
                    output = self.model.teacher_sample(
                        x_src=image_tensor, ref=ref_tensor, ref_mask=ref_mask_tensor,
                        num_steps=self.teacher_num_sampling_steps, seed=self.seed,
                    )[0]
                elif self.use_reference_image:
                    output = self.model(
                        image_tensor, ref=ref_tensor, ref_mask=ref_mask_tensor,
                        car_mask=car_mask_tensor,
                    )[0]
                else:
                    output = self.model(image_tensor)[0]

        output = output.float() * 0.5 + 0.5
        output = nnf.interpolate(
            output.unsqueeze(0),
            size=(in_h, in_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)
        output = (output.clamp(0, 1) * 255).to(torch.uint8)
        return output.to(input_device)

    def fix_image_batch_xpeng(
        self,
        batch_items: List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]],
        enable_infer_optimizations: bool = True,
        batch_infer_by_bucket: bool = False,
    ) -> Dict[str, torch.Tensor]:
        _ = enable_infer_optimizations
        _ = batch_infer_by_bucket
        outputs: Dict[str, torch.Tensor] = {}
        for cam_name, input_image, ref_img in batch_items:
            outputs[cam_name] = self.fix_image_xpeng(
                input_image=input_image,
                ref_img=ref_img,
                camera_name=cam_name,
            )
        return outputs
