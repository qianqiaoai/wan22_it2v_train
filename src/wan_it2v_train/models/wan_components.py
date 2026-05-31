from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from wan_it2v_train.utils import rank_zero_print


@dataclass
class WanComponents:
    model: torch.nn.Module
    vae: Any
    text_encoder: Any | None
    patch_size: tuple[int, int, int]
    vae_stride: tuple[int, int, int]
    text_len: int


def load_wan_components(cfg: dict[str, Any], device: torch.device, dtype: torch.dtype, need_text_encoder: bool) -> WanComponents:
    model_cfg = cfg["model"]

    from wan.configs.wan_ti2v_5B import ti2v_5B
    from wan.modules.model import WanModel
    from wan.modules.t5 import T5EncoderModel
    from wan.modules.vae2_2 import Wan2_2_VAE

    checkpoint_dir = str(model_cfg["checkpoint_dir"])
    rank_zero_print(f"Loading WanModel from {checkpoint_dir}")
    model = WanModel.from_pretrained(checkpoint_dir)
    model.train()

    # TI2V checkpoints can serve text-only and image-conditioned paths. The
    # trainer keeps the single WanModel and controls I2V behavior through clean
    # first-frame latents, matching WanTI2V.i2v inference.
    if str(model_cfg.get("model_type", "")).lower():
        model.model_type = str(model_cfg.get("model_type")).lower()

    _set_gradient_checkpointing(model, bool(model_cfg.get("gradient_checkpointing", False)))
    _set_trainable_modules(model, list(model_cfg.get("trainable_modules") or ["."]))
    model.to(device=device, dtype=dtype)

    vae_checkpoint = str(model_cfg.get("vae_checkpoint") or ti2v_5B.vae_checkpoint)
    vae_path = vae_checkpoint if os.path.isabs(vae_checkpoint) else os.path.join(checkpoint_dir, vae_checkpoint)
    rank_zero_print(f"Loading Wan2_2_VAE from {vae_path}")
    vae = Wan2_2_VAE(vae_pth=vae_path, device=device)
    vae.model.requires_grad_(False).eval()

    text_encoder = None
    if need_text_encoder:
        # Most current uniTIAV metadata already stores prompt embeddings. T5 is
        # loaded only for text/auto modes that actually need online encoding.
        t5_checkpoint = str(model_cfg.get("t5_checkpoint") or ti2v_5B.t5_checkpoint)
        t5_path = t5_checkpoint if os.path.isabs(t5_checkpoint) else os.path.join(checkpoint_dir, t5_checkpoint)
        tokenizer_path = str(model_cfg.get("t5_tokenizer") or ti2v_5B.t5_tokenizer)
        if not os.path.isabs(tokenizer_path) and os.path.exists(os.path.join(checkpoint_dir, tokenizer_path)):
            tokenizer_path = os.path.join(checkpoint_dir, tokenizer_path)
        rank_zero_print(f"Loading T5EncoderModel from {t5_path}")
        text_encoder = T5EncoderModel(
            text_len=int(cfg["data"].get("text_len", ti2v_5B.text_len)),
            dtype=dtype,
            device=device,
            checkpoint_path=t5_path,
            tokenizer_path=tokenizer_path,
        )
        text_encoder.model.requires_grad_(False).eval()

    return WanComponents(
        model=model,
        vae=vae,
        text_encoder=text_encoder,
        patch_size=tuple(model.patch_size),
        vae_stride=tuple(ti2v_5B.vae_stride),
        text_len=int(cfg["data"].get("text_len", ti2v_5B.text_len)),
    )


def _set_gradient_checkpointing(model: torch.nn.Module, enabled: bool) -> None:
    if not enabled:
        return
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    elif hasattr(model, "set_gradient_checkpointing"):
        model.set_gradient_checkpointing(True)
    else:
        setattr(model, "gradient_checkpointing", True)


def _set_trainable_modules(model: torch.nn.Module, trainable_modules: list[str]) -> None:
    all_modules = any(name in {".", "*", "all"} for name in trainable_modules)
    trainable_count = 0
    total_count = 0
    for name, param in model.named_parameters():
        total_count += param.numel()
        should_train = all_modules or any(token in name for token in trainable_modules)
        param.requires_grad = should_train
        if should_train:
            trainable_count += param.numel()
    rank_zero_print(f"Trainable parameters: {trainable_count:,} / {total_count:,}")
