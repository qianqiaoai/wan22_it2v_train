from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

BucketKey = int | tuple[int, ...]  # frame bucket 用 int；frame_resolution bucket 用 tuple。


def load_metadata(paths: list[str]) -> list[dict[str, Any]]:
    """读取 JSONL/JSON metadata，并把其中的相对路径解析为绝对路径。
    这里选择一次性读入全部 metadata，因为 bucket 构建需要先知道每个样本
    的帧数、宽高等信息；真正的视频解码仍然延迟到 __getitem__。
    """
    rows: list[dict[str, Any]] = []
    for path_str in paths:
        path = Path(path_str)
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text())
            if not isinstance(data, list):
                raise ValueError(f"JSON metadata must be a list: {path}")
            for item in data:
                rows.append(_resolve_relative_paths(item, path.parent))
        else:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                rows.append(_resolve_relative_paths(item, path.parent))
    return rows


def _resolve_relative_paths(item: dict[str, Any], root: Path) -> dict[str, Any]:
    """把 metadata 中看起来像路径的相对路径解析到 metadata 文件所在目录。"""
    out = dict(item)
    for key, value in list(out.items()):
        if isinstance(value, str) and _looks_like_path(value) and not os.path.isabs(value):
            out[key] = str(root / value)
    return out


def _looks_like_path(value: str) -> bool:
    """粗略判断一个字符串是不是路径，避免把普通 prompt 文本误当路径。"""
    if not value or value.startswith("http://") or value.startswith("https://"):
        return False
    return "/" in value or "\\" in value or Path(value).suffix != ""


def pick_value(item: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    """按别名列表从 metadata 中取第一个非空字段。"""
    for key in keys:
        current: Any = item
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                current = None
                break
            current = current[part]
        if current not in (None, ""):
            return current
    return default


def _parse_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        if isinstance(value, str):
            value = value.strip().removesuffix("s")
        return float(value)
    except (TypeError, ValueError):
        return None


def infer_n_frames_from_duration(duration: Any, fps: Any) -> int | None:
    duration_value = _parse_float(duration)
    fps_value = _parse_float(fps)
    if duration_value is None or fps_value is None or duration_value <= 0 or fps_value <= 0:
        return None
    return max(1, int(round(duration_value * fps_value)))


def vae_aligned_frames(n_frames: int, temporal_stride: int = 4) -> int:
    """把视频帧数裁到 Wan2.2 VAE 兼容的 4n+1。

    Wan2.2 VAE 的时间压缩 stride 是 4；I2V/IT2V 又要求第 1 帧作为条件帧。
    因此这里选择向下裁剪而不是补帧，避免引入重复帧或 padding 帧参与训练。
    """
    n_frames = max(1, int(n_frames))
    if temporal_stride <= 1:
        return n_frames
    return 1 + ((n_frames - 1) // temporal_stride) * temporal_stride


class FrameBucketPolicy:
    """只按帧数分 bucket 的基础策略。"""

    def __init__(self, round_to: int = 1, temporal_stride: int = 4, align_frames_to_vae: bool = True):
        self.round_to = max(1, int(round_to))
        self.temporal_stride = max(1, int(temporal_stride))
        self.align_frames_to_vae = bool(align_frames_to_vae)

    def key(self, sample: dict[str, Any]) -> BucketKey:
        """返回样本所属 bucket 的 key。

        例如 n_frames=119、temporal_stride=4 时，会先对齐成 117。
        如果 round_to=8，则还会进一步向上取整到 120。
        """
        n_frames = int(sample.get("_n_frames") or 1)
        if self.align_frames_to_vae:
            n_frames = vae_aligned_frames(n_frames, self.temporal_stride)
        if self.round_to <= 1:
            return n_frames
        return int(math.ceil(n_frames / self.round_to) * self.round_to)


class FrameResolutionBucketPolicy(FrameBucketPolicy):
    """按帧数、宽高比、面积共同分 bucket。

    key 形如 (frame_key, aspect_key, area_key)。例如 512x512、97 帧：
    frame_key=97，aspect_key=100，area_key=1。
    """

    def __init__(
        self,
        round_to: int = 1,
        temporal_stride: int = 4,
        align_frames_to_vae: bool = True,
        aspect_ratio_precision: int = 2,
        area_bucket: int = 262144,
    ):
        super().__init__(round_to=round_to, temporal_stride=temporal_stride, align_frames_to_vae=align_frames_to_vae)
        self.aspect_scale = 10 ** max(0, int(aspect_ratio_precision))
        self.area_bucket = max(1, int(area_bucket))

    def key(self, sample: dict[str, Any]) -> BucketKey:
        frame_key = int(super().key(sample))
        width = int(sample.get("_width") or 0)
        height = int(sample.get("_height") or 0)
        if width <= 0 or height <= 0:
            return (frame_key, 0, 0)
        aspect_key = int(round((width / height) * self.aspect_scale))
        area_key = int(math.ceil((width * height) / self.area_bucket))
        return (frame_key, aspect_key, area_key)


def build_bucket_policy(cfg: dict[str, Any]) -> FrameBucketPolicy:
    """根据配置创建 bucket 策略对象。"""
    policy_type = str(cfg.get("type", "frame")).lower()
    kwargs = {
        "round_to": int(cfg.get("round_to", 1)),
        "temporal_stride": int(cfg.get("temporal_stride", 4)),
        "align_frames_to_vae": bool(cfg.get("align_frames_to_vae", True)),
    }
    if policy_type == "frame":
        return FrameBucketPolicy(**kwargs)
    if policy_type in {"frame_resolution", "frame_aspect", "resolution"}:
        return FrameResolutionBucketPolicy(
            **kwargs,
            aspect_ratio_precision=int(cfg.get("aspect_ratio_precision", 2)),
            area_bucket=int(cfg.get("area_bucket", 262144)),
        )
    raise ValueError(f"Unsupported bucket policy: {policy_type}")


class WanIT2VDataset(Dataset):
    """Wan2.2 IT2V 训练数据集。

    Dataset 负责三件事：
    1. 把 metadata 标准化成内部字段；
    2. 根据 metadata 预先建立 bucket；
    3. 在 __getitem__ 时按需加载视频、参考图、prompt embedding 和可选音频 embedding。

    单个样本返回：
    - video: [C, T, H, W]，float32，范围约 [-1, 1]
    - ref_img: [C, H, W]，默认取视频第一帧
    - prompt_emb: [text_len, 4096] 或 None
    - audio_emb: [T, 12, 768] 或 None，来自 vocals_emb_base_all
    - meta: 原始 metadata 加内部 "_*" 字段
    """

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.metadata_paths = list(cfg["metadata_paths"])
        self.video_root = str(cfg.get("video_root") or "")
        self.height = int(cfg.get("height", 704))
        self.width = int(cfg.get("width", 1280))
        self.max_num_frames = int(cfg.get("max_num_frames", 81))
        self.frame_stride = int(cfg.get("frame_stride", 1))
        self.text_len = int(cfg.get("text_len", 512))
        self.debug_no_media = bool(cfg.get("debug_no_media", False))
        self.load_audio = bool(cfg.get("load_audio", False))
        self.keys = cfg.get("metadata_keys", {})
        self.bucket_policy = build_bucket_policy(cfg.get("bucket_policy", {}))

        raw_items = load_metadata(self.metadata_paths)
        self.samples = [self._normalize_sample(item) for item in raw_items]
        self.buckets: dict[BucketKey, list[int]] = {}
        for idx, sample in enumerate(self.samples):
            # bucket 只依赖 metadata，不在初始化阶段解码视频。
            self.buckets.setdefault(self.bucket_policy.key(sample), []).append(idx)

    def _normalize_sample(self, item: dict[str, Any]) -> dict[str, Any]:
        """把不同数据集字段名统一成内部 "_*" 字段。

        如果未来 metadata 字段名变化，优先改 configs 里的 data.metadata_keys，
        不需要改 trainer。

        _n_frames 会先截断到 max_num_frames：bucket 应该反映训练实际会读取
        的最大帧数，而不是 metadata 里可能很长的原始视频总帧数。随后
        bucket policy 会再把帧数裁到 VAE 兼容的 4n+1。

        _width/_height 使用训练配置里的目标尺寸，而不是 metadata 宽高。
        当前 loader 会把所有视频中心裁剪并 resize 到 data.height/data.width；
        如果 metadata 里的 width/height 不真实，用它们建 bucket 反而会把
        实际同形状的样本拆散。
        """
        video_path = pick_value(item, self.keys.get("video", ["video", "file_path", "path"]))
        if self.video_root and video_path and not os.path.isabs(str(video_path)):
            video_path = os.path.join(self.video_root, str(video_path))
        text = pick_value(item, self.keys.get("text", ["text", "prompt", "caption"]), "")
        prompt_emb = pick_value(item, self.keys.get("prompt_emb", ["prompt_emb", "text_emb", "ovi_general_prompt_emb"]))
        audio_emb = pick_value(item, self.keys.get("audio_emb", ["vocals_emb_base_all", "audio_emb"]))
        image_path = pick_value(item, self.keys.get("image", ["image", "ref_image", "start_image"]))
        n_frames = pick_value(item, self.keys.get("n_frames", [
            "n_frames",
            "num_frames",
            "frames",
        ]))
        if n_frames is None:
            n_frames = infer_n_frames_from_duration(
                pick_value(item, self.keys.get("duration", ["duration", "durations"])),
                pick_value(item, self.keys.get("fps", ["fps", "org_fps"])),
            )
        if n_frames is None:
            n_frames = self.max_num_frames
        try:
            n_frames_int = min(int(n_frames), self.max_num_frames)
        except (TypeError, ValueError):
            n_frames_int = self.max_num_frames
        return {
            **item,
            "_video": str(video_path) if video_path is not None else "",
            "_text": str(text or ""),
            "_prompt_emb": str(prompt_emb) if prompt_emb is not None else "",
            "_audio_emb": str(audio_emb) if audio_emb is not None else "",
            "_image": str(image_path) if image_path is not None else "",
            "_n_frames": n_frames_int,
            "_width": self.width,
            "_height": self.height,
        }

    def __len__(self) -> int:
        return len(self.samples)

    def get_bucket_keys(self) -> list[BucketKey]:
        return sorted(self.buckets)

    def get_bucket_size(self, bucket_key: BucketKey) -> int:
        return len(self.buckets.get(bucket_key, []))

    def __getitem__(self, index: int | tuple[BucketKey, int]) -> dict[str, Any]:
        """加载一个训练样本。

        普通 DataLoader 会传 int；WanBucketSampler 会传 (bucket_key, local_idx)，
        这样可以先选 bucket，再在该 bucket 内选样本。

        例如 self.buckets[(97, 100, 1)] = [0, 12, 53, 88]，当 index 为
        ((97, 100, 1), 2) 时，最终会加载全局样本 self.samples[53]。
        """
        if isinstance(index, tuple) and len(index) == 2 and isinstance(index[1], int):
            bucket_key, local_idx = index
            sample_idx = self.buckets[bucket_key][local_idx]
        else:
            sample_idx = index
        sample = self.samples[sample_idx]
        video, ref_img = self._load_video_and_ref(sample)
        prompt_emb = self._load_prompt_emb(sample.get("_prompt_emb"))
        audio_emb = self._load_audio_emb(sample.get("_audio_emb"), video_frames=video.shape[1]) if self.load_audio else None
        return {
            "video": video,
            "ref_img": ref_img,
            "text": sample.get("_text", ""),
            "prompt_emb": prompt_emb,
            "audio_emb": audio_emb,
            "path": sample.get("_video", ""),
            "meta": sample,
        }

    def _load_video_and_ref(self, sample: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """加载视频和参考图；没有显式参考图时使用视频第一帧。"""
        if self.debug_no_media:
            frames = self._debug_video(sample)
            return frames, frames[:, 0]
        video_path = sample.get("_video")
        if not video_path or not os.path.exists(video_path):
            raise FileNotFoundError(f"Video path not found: {video_path}")
        frames = self._load_video_decord(video_path)
        ref_image = self._load_ref_image(sample, frames)
        return frames, ref_image

    def _debug_video(self, sample: dict[str, Any]) -> torch.Tensor:
        """生成零张量视频，用于不依赖真实媒体文件的快速管线测试。"""
        frames = int(sample.get("_n_frames") or self.max_num_frames)
        frames = max(1, 1 + ((min(frames, self.max_num_frames) - 1) // 4) * 4)
        return torch.zeros(3, frames, self.height, self.width, dtype=torch.float32)

    def _load_video_decord(self, video_path: str) -> torch.Tensor:
        """用 decord 读取视频，中心裁剪到目标宽高比，再 resize 到配置尺寸。"""
        from decord import VideoReader
        import torchvision.transforms.functional as TF

        reader = VideoReader(video_path)
        total = len(reader)
        end = min(total, self.max_num_frames * self.frame_stride)
        indices = np.arange(0, end, self.frame_stride)
        if len(indices) == 0:
            raise ValueError(f"No frames found in video: {video_path}")
        indices = indices[: self.max_num_frames]
        # 先在单样本阶段裁到 4n+1；batch collate 时还会再按 batch 内最短帧数裁一次。
        usable_len = vae_aligned_frames(len(indices), 4)
        indices = indices[:usable_len]
        # decord 输出 [T, H_raw, W_raw, 3]，随后转成 torchvision 常用的
        # [T, 3, H_raw, W_raw] 以做 crop/resize/normalize。
        frames_np = reader.get_batch(indices).asnumpy()
        frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous().float() / 255.0
        frames = self._resize_video(frames, TF.InterpolationMode.BICUBIC)
        # decord/torchvision 阶段是 [T, C, H, W]；Wan VAE 训练使用 [C, T, H, W]。
        return frames.permute(1, 0, 2, 3).contiguous()

    def _resize_video(self, frames: torch.Tensor, interpolation: Any) -> torch.Tensor:
        """保持目标宽高比的中心裁剪 + resize + normalize 到 [-1, 1]。"""
        import torchvision.transforms.functional as TF

        _, _, h, w = frames.shape
        target_ratio = self.width / self.height
        source_ratio = w / h
        if source_ratio > target_ratio:
            crop_h = h
            crop_w = int(h * target_ratio)
        else:
            crop_w = w
            crop_h = int(w / target_ratio)
        left = max(0, (w - crop_w) // 2)
        top = max(0, (h - crop_h) // 2)
        frames = TF.crop(frames, top, left, crop_h, crop_w)
        # 输入保持 [T, 3, H_crop, W_crop]；输出为 [T, 3, data.height, data.width]。
        frames = TF.resize(frames, [self.height, self.width], interpolation=interpolation, antialias=True)
        return TF.normalize(frames, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    def _load_ref_image(self, sample: dict[str, Any], frames: torch.Tensor) -> torch.Tensor:
        """读取显式参考图；没有 image/ref_image/start_image 字段时用视频第一帧。"""
        image_path = sample.get("_image")
        if not image_path:
            return frames[:, 0]
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Reference image not found: {image_path}")
        import torchvision.transforms.functional as TF

        image = Image.open(image_path).convert("RGB")
        tensor = TF.to_tensor(image).unsqueeze(0)
        tensor = self._resize_video(tensor, TF.InterpolationMode.BICUBIC)[0]
        return tensor

    def _load_prompt_emb(self, path: str | None) -> torch.Tensor | None:
        """读取 prompt embedding，并裁剪/补齐到 [text_len, hidden_dim]。

        当前 Wan2.2 T5 hidden_dim 是 4096。metadata 里没有 embedding 时：
        - debug_no_media=true 返回零 embedding；
        - 否则返回 None，由 trainer 根据 text.condition_source 决定是否报错或在线编码。
        """
        if not path:
            if self.debug_no_media:
                return torch.zeros(self.text_len, 4096, dtype=torch.float32)
            return None
        if not os.path.exists(path):
            if self.debug_no_media:
                return torch.zeros(self.text_len, 4096, dtype=torch.float32)
            raise FileNotFoundError(f"Prompt embedding not found: {path}")
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file

            data = load_file(path)
            emb = data.get("context")
            if emb is None:
                first_key = next(iter(data.keys()))
                emb = data[first_key]
        else:
            emb = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(emb, dict):
                if "context" in emb:
                    emb = emb["context"]
                elif "prompt_emb" in emb:
                    emb = emb["prompt_emb"]
                else:
                    emb = next(iter(emb.values()))
        emb = emb.float()
        if emb.shape[0] < self.text_len:
            pad = torch.zeros(self.text_len - emb.shape[0], emb.shape[1], dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=0)
        return emb[: self.text_len]

    def _load_audio_emb(self, path: str | None, video_frames: int) -> torch.Tensor | None:
        """读取逐视频帧的 wav2vec audio embedding，并对齐到视频帧数。

        TalkVid 的 vocals_emb_base_all 当前是 [T_audio, 12, 768]：
        T_audio 对应原始 25fps 视频帧，12 是 chinese-wav2vec2-base 的层数，
        768 是每层 hidden dim。这里先对齐到实际读取的视频帧数；后续 trainer/model
        再按 Wan VAE 的 4 帧压缩关系聚合成 latent-frame audio condition。
        """
        video_frames = max(1, int(video_frames))
        if not path:
            if self.debug_no_media:
                return torch.zeros(video_frames, 12, 768, dtype=torch.float32)
            return None
        if not os.path.exists(path):
            if self.debug_no_media:
                return torch.zeros(video_frames, 12, 768, dtype=torch.float32)
            raise FileNotFoundError(f"Audio embedding not found: {path}")

        emb = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(emb, dict):
            for key in ("audio_emb", "vocals_emb_base_all", "emb", "features"):
                if key in emb:
                    emb = emb[key]
                    break
            else:
                emb = next(value for value in emb.values() if torch.is_tensor(value))
        if not torch.is_tensor(emb):
            raise TypeError(f"Audio embedding must be a Tensor: {path}")

        emb = emb.float()
        if emb.dim() == 4 and emb.shape[0] == 1:
            emb = emb.squeeze(0)
        if emb.dim() != 3:
            raise ValueError(f"Audio embedding must have shape [T, layers, dim], got {tuple(emb.shape)}: {path}")
        if emb.shape[1] != 12 and emb.shape[0] == 12:
            emb = emb.transpose(0, 1).contiguous()
        if emb.shape[1] != 12:
            raise ValueError(f"Audio embedding layer dimension should be 12, got {tuple(emb.shape)}: {path}")
        if emb.shape[0] == 0:
            raise ValueError(f"Audio embedding is empty: {path}")

        if emb.shape[0] < video_frames:
            pad = emb[-1:].expand(video_frames - emb.shape[0], -1, -1)
            emb = torch.cat([emb, pad], dim=0)
        return emb[:video_frames].contiguous()


class WanBucketSampler(Sampler):
    """按 bucket 抽样的 Sampler。

    输出不是普通样本下标，而是 (bucket_key, bucket 内局部下标)。
    Dataset.__getitem__ 会把它映射回全局样本下标。

    多卡时 sync_across_ranks=true 会让所有 rank 在同一步选同一个 bucket，
    但每个 rank 抽不同样本，保证 FSDP/DDP 下张量形状一致。
    """

    def __init__(
        self,
        dataset: WanIT2VDataset,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        sync_across_ranks: bool = True,
        drop_small: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.sync_across_ranks = bool(sync_across_ranks)
        self.drop_small = bool(drop_small)
        self.epoch = 0
        self.bucket_keys: list[BucketKey] = [
            key for key in dataset.get_bucket_keys()
            if not drop_small or dataset.get_bucket_size(key) >= self.batch_size
        ]
        if not self.bucket_keys:
            raise ValueError("No valid buckets for sampler")
        sizes = np.array([dataset.get_bucket_size(key) for key in self.bucket_keys], dtype=np.float64)
        self.weights = sizes / sizes.sum()
        total_batches = max(1, int(math.ceil(len(dataset) / (self.batch_size * max(1, self.num_replicas)))))
        # 每个 rank 一个 epoch 需要跑的 batch 数。全局约等于
        # num_batches * batch_size * num_replicas 个样本。
        self.num_batches = total_batches

    def __iter__(self) -> Iterator[tuple[BucketKey, int]]:
        for step in range(self.num_batches):
            # 每个 step 先选 bucket，再从 bucket 内选 batch_size 个局部样本下标。
            # sync_across_ranks=true 时，所有 rank 同步选同一个 bucket，保证该
            # step 内各 GPU 的视频形状一致；rank 只参与样本随机种子，避免重复。
            if self.sync_across_ranks:
                bucket_rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + step)
            else:
                bucket_rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + self.rank * 1009 + step)
            bucket_key = self.bucket_keys[int(bucket_rng.choice(len(self.bucket_keys), p=self.weights))]
            bucket_size = self.dataset.get_bucket_size(bucket_key)
            sample_rng = np.random.default_rng(self.seed + self.epoch * 17_171 + self.rank * 100_003 + step)
            # 小 bucket 不够组成完整 batch 时使用有放回采样；如果不想重复样本，
            # 可在配置中设置 drop_small=true 直接丢弃小 bucket。
            replace = bucket_size < self.batch_size
            local_indices = sample_rng.choice(bucket_size, size=self.batch_size, replace=replace)
            for local_idx in local_indices:
                yield (bucket_key, int(local_idx))

    def __len__(self) -> int:
        return self.num_batches * self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def collate_it2v(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """把样本列表整理成 trainer 需要的 batch。

    注意这里不 stack 成一个大 Tensor，而是保留 list[Tensor]。Wan VAE/WanModel
    原生接受 list，这样后续扩展到可变分辨率 bucket 时改动更小。
    """
    min_frames = vae_aligned_frames(min(item["video"].shape[1] for item in batch), 4)
    # batch 内帧数按最短样本裁齐，避免同一 batch 内 VAE 时间位置不一致。
    # video: list[[3, T_video, H, W]]，ref_img: list[[3, H, W]]。
    # prompt_emb: list[[text_len, 4096]] 或 None。
    # audio_emb: list[[T_video, 12, 768]] 或 None；如果启用，也按 batch 内最短视频帧数裁齐。
    out: dict[str, Any] = {
        "video": [item["video"][:, :min_frames].contiguous() for item in batch],
        "ref_img": [item["ref_img"].contiguous() for item in batch],
        "text": [item.get("text", "") for item in batch],
        "path": [item.get("path", "") for item in batch],
        "meta": [item.get("meta", {}) for item in batch],
    }
    if any(item.get("prompt_emb") is not None for item in batch):
        out["prompt_emb"] = [item.get("prompt_emb") for item in batch]
    else:
        out["prompt_emb"] = None
    audio_items = [item.get("audio_emb") for item in batch]
    if any(item is not None for item in audio_items):
        if not all(item is not None for item in audio_items):
            raise ValueError("Only part of the batch has audio_emb; check data.load_audio and metadata_keys.audio_emb")
        out["audio_emb"] = [item[:min_frames].contiguous() for item in audio_items]
    else:
        out["audio_emb"] = None
    return out
