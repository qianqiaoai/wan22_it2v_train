from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader

from wan_it2v_train.config import load_config
from wan_it2v_train.data import WanBucketSampler, WanIT2VDataset, collate_it2v
from wan_it2v_train.distributed import DistInfo, barrier, cleanup_distributed, init_distributed
from wan_it2v_train.models import load_wan_components
from wan_it2v_train.trainers import WanIT2VTrainer
from wan_it2v_train.utils import rank_zero_print, seed_everything, torch_dtype


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Wan2.2 TI2V/IT2V 5B")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--set", action="append", default=[], help="Override config, e.g. training.max_steps=10")
    return parser.parse_args()


def maybe_wait_for_debugger(cfg: dict, dist_info: DistInfo) -> None:
    if not bool(cfg.get("debug", False)):
        return

    if dist_info.local_rank == 0:
        try:
            import debugpy

            host = str(cfg.get("debug_host", "localhost"))
            port = int(cfg.get("debug_port", 10638))
            debugpy.listen((host, port))
            rank_zero_print(f"Waiting for debugger attach on {host}:{port}")
            debugpy.wait_for_client()
        except Exception as exc:
            rank_zero_print(f"Debugger not available: {exc}")

    # In distributed debug runs, keep non-debug ranks from running ahead while
    # rank 0 is waiting for VS Code to attach.
    barrier()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(int(cfg.get("training", {}).get("seed", 42)))
    dist_info = init_distributed(str(cfg.get("distributed", {}).get("backend", "nccl")))
    maybe_wait_for_debugger(cfg, dist_info)
    dtype = torch_dtype(cfg.get("model", {}).get("dtype", "bf16"))

    try:
        dataset = WanIT2VDataset(cfg["data"])
        bucket_cfg = cfg["data"].get("bucket_policy", {})
        sampler = WanBucketSampler(
            dataset=dataset,
            batch_size=int(cfg["training"].get("batch_size", 1)),
            num_replicas=dist_info.world_size,
            rank=dist_info.rank,
            seed=int(cfg["training"].get("seed", 42)),
            sync_across_ranks=bool(bucket_cfg.get("sync_across_ranks", True)),
            drop_small=bool(bucket_cfg.get("drop_small", False)),
        )
        dataloader = DataLoader(
            dataset,
            batch_size=int(cfg["training"].get("batch_size", 1)),
            sampler=sampler,
            num_workers=int(cfg["data"].get("dataloader_num_workers", 0)),
            collate_fn=collate_it2v,
            pin_memory=bool(cfg["data"].get("pin_memory", False)),
            persistent_workers=bool(cfg["data"].get("dataloader_num_workers", 0)) > 0,
        )

        text_source = str(cfg.get("text", {}).get("condition_source", "auto")).lower()
        need_text_encoder = text_source in {"auto", "text"}
        components = load_wan_components(cfg, dist_info.device, dtype, need_text_encoder=need_text_encoder)
        trainer = WanIT2VTrainer(cfg, components, dist_info, dtype)

        if dist_info.is_main:
            os.makedirs(str(cfg["training"]["output_dir"]), exist_ok=True)
            rank_zero_print(f"Dataset samples: {len(dataset)}; buckets: {[(k, dataset.get_bucket_size(k)) for k in dataset.get_bucket_keys()]}")
            rank_zero_print(f"World size: {dist_info.world_size}; batch per rank: {cfg['training'].get('batch_size', 1)}")

        trainer.train(dataloader)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
