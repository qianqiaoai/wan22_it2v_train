from __future__ import annotations

import json

from torch.utils.data import DataLoader

from wan_it2v_train.config import load_config
from wan_it2v_train.data import WanBucketSampler, WanIT2VDataset, collate_it2v
from wan_it2v_train.trainers.trainer import velocity_loss_per_sample


def test_config_overrides_keep_scalar_types(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("training:\n  max_steps: 0\n  save_final: true\n  output_dir: old\n")

    cfg = load_config(
        config_path,
        [
            "training.max_steps=1",
            "training.save_final=false",
            "training.output_dir=/tmp/wan22_it2v_train_smoke",
        ],
    )

    assert cfg["training"]["max_steps"] == 1
    assert cfg["training"]["save_final"] is False
    assert cfg["training"]["output_dir"] == "/tmp/wan22_it2v_train_smoke"


def test_debug_dataset_and_bucket(tmp_path):
    meta_path = tmp_path / "metadata.jsonl"
    rows = [
        {"video": "/tmp/missing_a.mp4", "text": "a", "n_frames": 9},
        {"video": "/tmp/missing_b.mp4", "text": "b", "n_frames": 13},
    ]
    meta_path.write_text("\n".join(json.dumps(row) for row in rows))
    cfg = {
        "metadata_paths": [str(meta_path)],
        "height": 32,
        "width": 32,
        "max_num_frames": 13,
        "text_len": 8,
        "debug_no_media": True,
        "bucket_policy": {"type": "frame", "round_to": 4},
    }

    dataset = WanIT2VDataset(cfg)
    sampler = WanBucketSampler(dataset, batch_size=1, num_replicas=1, rank=0)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, collate_fn=collate_it2v)
    batch = next(iter(loader))

    assert len(dataset) == 2
    assert batch["video"][0].shape[0] == 3
    assert batch["video"][0].shape[-2:] == (32, 32)
    assert batch["prompt_emb"][0].shape == (8, 4096)


def test_frame_resolution_bucket_uses_metadata_size(tmp_path):
    meta_path = tmp_path / "metadata.jsonl"
    rows = [
        {"video": "/tmp/a.mp4", "ovi_general_prompt_emb": "/tmp/a.safetensors", "n_frames": 97, "width": 512, "height": 512},
        {"video": "/tmp/b.mp4", "ovi_general_prompt_emb": "/tmp/b.safetensors", "n_frames": 97, "width": 1280, "height": 720},
    ]
    meta_path.write_text("\n".join(json.dumps(row) for row in rows))
    cfg = {
        "metadata_paths": [str(meta_path)],
        "height": 32,
        "width": 32,
        "max_num_frames": 500,
        "text_len": 8,
        "debug_no_media": True,
        "bucket_policy": {
            "type": "frame_resolution",
            "round_to": 1,
            "temporal_stride": 4,
            "align_frames_to_vae": True,
            "aspect_ratio_precision": 2,
            "area_bucket": 262144,
        },
    }

    dataset = WanIT2VDataset(cfg)

    keys = dataset.get_bucket_keys()
    assert len(keys) == 2
    assert all(key[0] == 97 for key in keys)


def test_i2v_velocity_loss_masks_clean_first_latent_frame():
    import torch

    pred = torch.zeros(1, 1, 2, 1, 1)
    target = torch.tensor([[[[[10.0]], [[2.0]]]]])

    i2v_loss = velocity_loss_per_sample(pred, target, first_frame_is_clean=True)
    t2v_loss = velocity_loss_per_sample(pred, target, first_frame_is_clean=False)

    assert i2v_loss.item() == 4.0
    assert t2v_loss.item() == 52.0


def test_i2v_noise_uses_ref_latent_as_first_frame_condition():
    import torch

    from wan_it2v_train.flow_match import FlowMatchScheduler, add_noise_to_latents

    torch.manual_seed(0)
    scheduler = FlowMatchScheduler(num_inference_steps=4, num_train_timesteps=4)
    target_latent = torch.zeros(2, 2, 1, 1)
    ref_latent = torch.full((2, 1, 1, 1), 7.0)

    noisy, _, _ = add_noise_to_latents(
        latents=[target_latent],
        scheduler=scheduler,
        device=torch.device("cpu"),
        dtype=torch.float32,
        first_frame_is_clean=True,
        condition_latents=[ref_latent],
    )

    assert torch.equal(noisy[0][:, :1], ref_latent)
