from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

INFER_DEFAULTS: Dict[str, Any] = {
    "timestep": 250,
    "vae_skip_connection": False,
    "use_ref_cross_attn": False,
    "use_ref_detail_adapter": False,
    "ref_token_count": 32,
    "ref_inject_mode": "none",
    "ref_tokenizer_type": "avgpool",
    "vae_ref_skip": False,
    "image_height": 576,
    "image_width": 1024,
    "enable_dual_resolution_bucket": False,
    "bucket_16_9_height": 576,
    "bucket_16_9_width": 1024,
    "bucket_5_4_height": 768,
    "bucket_5_4_width": 960,
    # teacher（多步 RF 生成）推理开关；student ckpt 的 train_config 无此键 → 默认 False，向后兼容
    "teacher_mode": False,
    "teacher_num_sampling_steps": 30,
    "teacher_sigma_max": 80.0,
    "teacher_cond_scale": None,
    "cosmos_model_size": None,
    "cosmos_fast_tokenizer": None,
}


def _cfg_get(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def load_config(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    if yaml is None:
        raise ImportError("需要安装 PyYAML: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg if isinstance(cfg, dict) else {}


def load_train_config(path: str) -> Dict[str, Any]:
    return load_config(path)


def resolve_ckpt_dir(cfg) -> Optional[Path]:
    explicit = _cfg_get(cfg, "train_config", None)
    if explicit:
        p = Path(str(explicit))
        if p.is_file():
            return p.parent

    raw = _cfg_get(cfg, "nvfixer_ckpt", None)
    if not raw:
        return None

    ckpt = Path(str(raw))
    if ckpt.is_file():
        return ckpt.parent
    if ckpt.is_dir():
        return ckpt
    return None


def resolve_train_config_path(cfg) -> Optional[str]:
    explicit = _cfg_get(cfg, "train_config", None)
    if explicit:
        p = Path(str(explicit))
        if p.is_file():
            return str(p)

    ckpt_dir = resolve_ckpt_dir(cfg)
    if ckpt_dir is None:
        return None
    candidate = ckpt_dir / "train_config.yaml"
    if candidate.is_file():
        return str(candidate)
    return None


def _apply_render_fallbacks(cfg, settings: Dict[str, Any]) -> None:
    for key in INFER_DEFAULTS:
        val = _cfg_get(cfg, key, None)
        if val is not None:
            settings[key] = val

    timesteps = _cfg_get(cfg, "timesteps", None)
    if isinstance(timesteps, list) and timesteps:
        settings["timestep"] = int(timesteps[0])


def load_infer_settings(cfg, *, tag: str = "NVFIXER") -> Dict[str, Any]:
    settings = dict(INFER_DEFAULTS)
    _apply_render_fallbacks(cfg, settings)

    train_config_path = resolve_train_config_path(cfg)
    train_cfg: Dict[str, Any] = {}
    if train_config_path:
        train_cfg = load_config(train_config_path)
        print(f"[{tag}] Loaded train_config from {train_config_path}")
        for key in INFER_DEFAULTS:
            if key in train_cfg and train_cfg[key] is not None:
                settings[key] = train_cfg[key]
    else:
        print(
            f"[{tag}] train_config.yaml not found "
            f"(ckpt_dir={resolve_ckpt_dir(cfg)}), "
            "using render_config/defaults"
        )

    use_reference_image = bool(_cfg_get(cfg, "use_reference_image", False))
    if not use_reference_image:
        settings["use_ref_cross_attn"] = False
        settings["use_ref_detail_adapter"] = False

    settings["train_config_path"] = train_config_path
    settings["nvfixer_train_config"] = train_cfg
    return settings