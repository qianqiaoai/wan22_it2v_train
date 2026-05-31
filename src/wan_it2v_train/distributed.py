from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(backend: str = "nccl") -> DistInfo:
    world_size = int(__import__("os").environ.get("WORLD_SIZE", "1"))
    local_rank = int(__import__("os").environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    rank = dist.get_rank() if dist.is_initialized() else 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return DistInfo(rank=rank, world_size=world_size, local_rank=local_rank, device=device)


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def maybe_shard_model(model: torch.nn.Module, cfg: dict, dist_info: DistInfo, dtype: torch.dtype) -> torch.nn.Module:
    dist_cfg = cfg.get("distributed", {})
    if not dist_cfg.get("fsdp", False) or dist_info.world_size <= 1:
        return model

    from torch.distributed.fsdp import ShardingStrategy
    from wan.distributed.fsdp import shard_model

    strategy_name = str(dist_cfg.get("fsdp_sharding_strategy", "full_shard")).lower()
    strategy_map = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "hybrid_shard": ShardingStrategy.HYBRID_SHARD,
    }
    if strategy_name not in strategy_map:
        raise ValueError(f"Unsupported FSDP sharding strategy: {strategy_name}")

    return shard_model(
        model=model,
        device_id=dist_info.device,
        param_dtype=dtype,
        buffer_dtype=dtype,
        sharding_strategy=strategy_map[strategy_name],
        sync_module_states=bool(dist_cfg.get("sync_module_states", True)),
    )
