from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_dtype(name: str | torch.dtype) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    normalized = str(name).lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def rank_zero_print(*values: Any, **kwargs: Any) -> None:
    if int(os.environ.get("RANK", "0")) == 0:
        print(*values, **kwargs)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "module"):
        return model.module
    return model


class WarmupConstantLR:
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int):
        self.optimizer = optimizer
        self.warmup_steps = max(0, int(warmup_steps))
        self.step_num = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        if self.warmup_steps > 0:
            for group in optimizer.param_groups:
                group["lr"] = 0.0

    def step(self) -> None:
        self.step_num += 1
        if self.warmup_steps <= 0:
            return
        scale = min(1.0, self.step_num / self.warmup_steps)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * scale

    def state_dict(self) -> dict[str, Any]:
        return {"step_num": self.step_num, "base_lrs": self.base_lrs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_num = int(state.get("step_num", 0))
        self.base_lrs = list(state.get("base_lrs", self.base_lrs))
        if self.warmup_steps > 0:
            scale = min(1.0, self.step_num / self.warmup_steps)
            for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = base_lr * scale
