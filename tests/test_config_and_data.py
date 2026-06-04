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


def test_dataset_loads_audio_embedding(tmp_path):
    import torch

    meta_path = tmp_path / "metadata.jsonl"
    audio_path = tmp_path / "audio.pt"
    torch.save(torch.randn(10, 12, 768), audio_path)
    rows = [
        {"video": "/tmp/missing_a.mp4", "text": "a", "n_frames": 9, "vocals_emb_base_all": str(audio_path)},
    ]
    meta_path.write_text("\n".join(json.dumps(row) for row in rows))
    cfg = {
        "metadata_paths": [str(meta_path)],
        "height": 32,
        "width": 32,
        "max_num_frames": 9,
        "text_len": 8,
        "debug_no_media": True,
        "load_audio": True,
        "metadata_keys": {"audio_emb": ["vocals_emb_base_all"]},
        "bucket_policy": {"type": "frame", "round_to": 1},
    }

    dataset = WanIT2VDataset(cfg)
    batch = collate_it2v([dataset[0]])

    assert batch["audio_emb"][0].shape == (9, 12, 768)


def test_frame_resolution_bucket_uses_training_target_size(tmp_path):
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
    assert keys == [(97, 100, 1)]
    assert all(sample["_width"] == 32 and sample["_height"] == 32 for sample in dataset.samples)


def test_dataset_ignores_nested_total_frames_and_uses_duration(tmp_path):
    meta_path = tmp_path / "metadata.jsonl"
    rows = [
        {"video_path": "/tmp/a.mp4", "caption": "a", "caption_emb": "/tmp/a.pt", "duration": 5.0, "fps": 25, "person_count": {"total_frames": 127}, "width": 1920, "height": 1080},
        {"video_path": "/tmp/b.mp4", "caption": "b", "caption_emb": "/tmp/b.pt", "duration": 5.0, "fps": 25, "detect_nobody": {"total_frames": 129}, "width": 1920, "height": 1080},
    ]
    meta_path.write_text("\n".join(json.dumps(row) for row in rows))
    cfg = {
        "metadata_paths": [str(meta_path)],
        "height": 32,
        "width": 32,
        "max_num_frames": 500,
        "text_len": 8,
        "debug_no_media": True,
        "metadata_keys": {
            "video": ["video_path"],
            "text": ["caption"],
            "prompt_emb": ["caption_emb"],
        },
        "bucket_policy": {"type": "frame", "round_to": 1, "temporal_stride": 4},
    }

    dataset = WanIT2VDataset(cfg)

    assert [sample["_n_frames"] for sample in dataset.samples] == [125, 125]
    assert sorted(dataset.get_bucket_keys()) == [125]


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


def test_small_wan_model_audio_conditioning_forward_cuda():
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required because Wan attention asserts cuda inputs")

    from wan.modules.model import WanModel

    model = WanModel(
        model_type="ti2v",
        patch_size=(1, 2, 2),
        text_len=4,
        in_dim=4,
        dim=16,
        ffn_dim=32,
        freq_dim=8,
        text_dim=8,
        out_dim=4,
        num_heads=2,
        num_layers=1,
    ).to(device="cuda", dtype=torch.bfloat16)
    model.enable_audio_conditioning(
        audio_window=5,
        vae_scale=4,
        audio_layers=2,
        audio_dim=4,
        intermediate_dim=8,
        context_tokens=3,
        zero_init_audio_output=True,
    )

    x = [torch.randn(4, 2, 4, 4, device="cuda", dtype=torch.bfloat16)]
    t = torch.full((1, 8), 500.0, device="cuda", dtype=torch.bfloat16)
    context = [torch.randn(4, 8, device="cuda", dtype=torch.bfloat16)]
    audio_emb = [torch.randn(5, 2, 4, device="cuda", dtype=torch.bfloat16)]
    audio_context = model._prepare_audio_context(
        audio_emb,
        torch.tensor([[2, 2, 2]], device="cuda"),
        mask_clean_first_audio=True,
    )

    assert torch.count_nonzero(audio_context[:, 0]).item() == 0
    assert torch.count_nonzero(audio_context[:, 1]).item() > 0

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(
            x,
            t=t,
            context=context,
            seq_len=8,
            audio_emb=audio_emb,
            mask_clean_first_audio=True,
        )

    assert out[0].shape == (4, 2, 4, 4)
