# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from . import configs, distributed, modules
from .image2video import WanI2V
from .text2video import WanT2V
from .textimage2video import WanTI2V

try:
    from .speech2video import WanS2V
except ModuleNotFoundError as exc:
    if exc.name != "decord":
        raise
    WanS2V = None

try:
    from .animate import WanAnimate
except ModuleNotFoundError as exc:
    if exc.name != "peft":
        raise
    WanAnimate = None
