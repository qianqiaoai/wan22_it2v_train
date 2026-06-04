from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from wan_it2v_train.distributed import DistInfo, barrier, maybe_shard_model
from wan_it2v_train.flow_match import FlowMatchScheduler, add_noise_to_latents
from wan_it2v_train.models import WanComponents
from wan_it2v_train.utils import WarmupConstantLR, rank_zero_print, unwrap_model


def velocity_loss_per_sample(
    pred_tensor: torch.Tensor,
    target_tensor: torch.Tensor,
    first_frame_is_clean: bool,
) -> torch.Tensor:
    # pred_tensor/target_tensor: [B, 48, F_latent, H/16, W/16].
    loss_terms = F.mse_loss(pred_tensor, target_tensor, reduction="none")
    if not first_frame_is_clean:
        return loss_terms.flatten(1).mean(dim=1)

    # The first latent frame is clean visual context in WanTI2V.i2v and is reset
    # after every sampling step, so it should not supervise denoising velocity.
    # loss_mask: [B, 1, F_latent, 1, 1], broadcast to the full latent tensor.
    loss_mask = torch.ones(
        pred_tensor.shape[0],
        1,
        pred_tensor.shape[2],
        1,
        1,
        device=pred_tensor.device,
        dtype=pred_tensor.dtype,
    )
    loss_mask[:, :, 0] = 0
    denom = loss_mask.expand_as(loss_terms).flatten(1).sum(dim=1).clamp_min(1.0)
    return (loss_terms * loss_mask).flatten(1).sum(dim=1) / denom


class WanIT2VTrainer:
    def __init__(self, cfg: dict[str, Any], components: WanComponents, dist_info: DistInfo, dtype: torch.dtype):
        self.cfg = cfg
        self.components = components
        self.dist = dist_info
        self.device = dist_info.device
        self.dtype = dtype
        self.training_cfg = cfg["training"]
        self.mode = str(self.training_cfg.get("mode", "i2v")).lower()

        sched_cfg = cfg.get("scheduler", {})
        self.scheduler = FlowMatchScheduler(
            num_inference_steps=int(sched_cfg.get("num_train_timesteps", 1000)),
            num_train_timesteps=int(sched_cfg.get("num_train_timesteps", 1000)),
            shift=float(sched_cfg.get("shift", 5.0)),
            sigma_min=float(sched_cfg.get("sigma_min", 0.0)),
            extra_one_step=bool(sched_cfg.get("extra_one_step", True)),
            loss_weight=str(sched_cfg.get("loss_weight", "bsmntw")),
        )

        self.model = maybe_shard_model(components.model, cfg, dist_info, dtype)
        self.optimizer = self._build_optimizer()
        self.lr_scheduler = WarmupConstantLR(self.optimizer, int(self.training_cfg.get("warmup_steps", 0)))
        self.global_step = 0
        self.start_epoch = 0
        self.writer = None
        self.swanlab = None
        self.swanlab_run = None
        self.swanlab_print_to_console = False
        if self.dist.is_main:
            tb_dir = os.path.join(str(self.training_cfg["output_dir"]), "tensorboard")
            os.makedirs(tb_dir, exist_ok=True)
            self.writer = SummaryWriter(tb_dir)
            self._init_swanlab()

        resume_checkpoint = str(self.training_cfg.get("resume_checkpoint") or "")
        if resume_checkpoint:
            self.load_checkpoint(resume_checkpoint, load_model_only=bool(self.training_cfg.get("load_model_only", False)))

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No trainable parameters found")
        return torch.optim.AdamW(
            params,
            lr=float(self.training_cfg["learning_rate"]),
            betas=(float(self.training_cfg.get("adam_beta1", 0.9)), float(self.training_cfg.get("adam_beta2", 0.999))),
            eps=float(self.training_cfg.get("adam_epsilon", 1e-8)),
            weight_decay=float(self.training_cfg.get("weight_decay", 0.0)),
        )

    def _init_swanlab(self) -> None:
        swan_cfg = self.cfg.get("swanlab", {})
        if not isinstance(swan_cfg, dict) or not bool(swan_cfg.get("enabled", False)):
            return

        try:
            import swanlab
        except Exception as exc:
            raise RuntimeError(
                "swanlab.enabled=true but swanlab is not installed. "
                "Install it with `python -m pip install swanlab` or set swanlab.enabled=false."
            ) from exc

        logdir = str(swan_cfg.get("logdir") or os.path.join(str(self.training_cfg["output_dir"]), "swanlab"))
        os.makedirs(logdir, exist_ok=True)
        self.swanlab_print_to_console = bool(swan_cfg.get("print_to_console", False))

        init_kwargs: dict[str, Any] = {
            "project": str(swan_cfg.get("project") or "wan22-it2v-train"),
            "logdir": logdir,
            "mode": str(swan_cfg.get("mode") or "cloud"),
        }
        if bool(swan_cfg.get("log_config", True)):
            init_kwargs["config"] = self.cfg
        for key in ("workspace", "experiment_name", "description"):
            value = swan_cfg.get(key)
            if value:
                init_kwargs[key] = str(value)
        run_id = swan_cfg.get("id") or swan_cfg.get("run_id")
        if run_id:
            init_kwargs["id"] = str(run_id)
        resume = swan_cfg.get("resume")
        if resume not in (None, ""):
            init_kwargs["resume"] = resume
        tags = swan_cfg.get("tags")
        if tags:
            init_kwargs["tags"] = [str(tag) for tag in tags] if isinstance(tags, list) else [str(tags)]

        self.swanlab = swanlab
        self.swanlab_run = swanlab.init(**init_kwargs)
        rank_zero_print(
            f"SwanLab logging enabled: project={init_kwargs['project']} "
            f"mode={init_kwargs['mode']} logdir={logdir}"
        )

    def train(self, dataloader: DataLoader) -> None:
        os.makedirs(str(self.training_cfg["output_dir"]), exist_ok=True)
        max_epochs = int(self.training_cfg.get("max_epochs", 1))
        max_steps = int(self.training_cfg.get("max_steps", 0))
        save_steps = int(self.training_cfg.get("save_steps", 1000))
        save_final = bool(self.training_cfg.get("save_final", True))
        save_epoch_end = bool(self.training_cfg.get("save_epoch_end", True))
        log_steps = int(self.training_cfg.get("log_steps", 10))
        accum_steps = int(self.training_cfg.get("accumulate_grad_batches", 1))
        max_grad_norm = float(self.training_cfg.get("max_grad_norm", 1.0))

        try:
            for epoch in range(self.start_epoch, max_epochs):
                if hasattr(dataloader.sampler, "set_epoch"):
                    dataloader.sampler.set_epoch(epoch)
                progress = tqdm(dataloader, disable=not self.dist.is_main, dynamic_ncols=True)
                self.model.train()
                step_timer = time.perf_counter()
                for step, batch in enumerate(progress):
                    loss, logs = self.training_step(batch)
                    (loss / accum_steps).backward()

                    if (step + 1) % accum_steps == 0:
                        grad_norm = self._clip_grad_norm(max_grad_norm)
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        self.global_step += 1
                        step_end = time.perf_counter()
                        logs["grad_norm"] = grad_norm
                        logs["step_time"] = step_end - step_timer
                        step_timer = step_end

                        if self.dist.is_main and self.global_step % log_steps == 0:
                            lr = self.optimizer.param_groups[0]["lr"]
                            progress.set_description(
                                f"epoch={epoch} step={self.global_step} loss={logs['loss']:.4f} "
                                f"grad={logs['grad_norm']:.2f} time={logs['step_time']:.2f}s lr={lr:.2e}"
                            )
                            if self.writer is not None:
                                self.writer.add_scalar("loss/total", logs["loss"], self.global_step)
                                self.writer.add_scalar("loss/video", logs["loss_video"], self.global_step)
                                self.writer.add_scalar("grad_norm", logs["grad_norm"], self.global_step)
                                self.writer.add_scalar("step_time", logs["step_time"], self.global_step)
                                self.writer.add_scalar("lr", lr, self.global_step)
                                self.writer.flush()
                            self._log_train_metrics(logs=logs, lr=float(lr), epoch=epoch)

                        if save_steps > 0 and self.global_step % save_steps == 0:
                            self.save_checkpoint(f"step-{self.global_step:08d}", epoch)

                        if max_steps > 0 and self.global_step >= max_steps:
                            # Full 5B checkpoints are large. Keep normal training
                            # checkpointing on by default, but allow smoke tests to
                            # verify forward/backward without writing tens of GB.
                            if save_final:
                                self.save_checkpoint(f"step-{self.global_step:08d}", epoch)
                            return

                if save_epoch_end:
                    self.save_checkpoint(f"epoch-{epoch:04d}", epoch)
        finally:
            self.close()

    def _log_train_metrics(self, logs: dict[str, float], lr: float, epoch: int) -> None:
        if self.swanlab is None:
            return
        self.swanlab.log(
            {
                "train/loss": logs["loss"],
                "train/loss_video": logs["loss_video"],
                "train/grad_norm": logs["grad_norm"],
                "train/step_time": logs["step_time"],
                "train/lr": lr,
                "train/epoch": epoch,
                "train/global_step": self.global_step,
            },
            step=self.global_step,
            print_to_console=self.swanlab_print_to_console,
        )

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.swanlab is not None:
            try:
                self.swanlab.finish()
            except Exception as exc:
                rank_zero_print(f"SwanLab finish failed: {exc}")
            finally:
                self.swanlab = None
                self.swanlab_run = None

    def training_step(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        first_frame_is_clean = self.mode in {"i2v", "it2v", "mixed_ti2v"}
        if self.mode == "mixed_ti2v":
            first_frame_is_clean = bool(torch.rand(()) < 0.5)

        with torch.no_grad():
            # VAE and text conditioning are frozen. We prepare noisy latents and
            # flow-matching targets outside grad so the optimizer only tracks
            # WanModel parameters.
            #
            # batch["video"] keeps a Python list instead of [B, ...] tensor:
            # each item is [3, T_video, H, W], e.g. [3, 5, 704, 1280].
            videos = [item.to(self.device, dtype=self.dtype) for item in batch["video"]]
            # VAE encodes RGB video to Wan TI2V latent space:
            # [3, T_video, H, W] -> [48, F_latent, H/16, W/16].
            # With T_video=5 and 704x1280, this is [48, 2, 44, 80].  这里也是list，wanvae可以直接处理list，返回也是list
            latents = self.components.vae.encode(videos)
            if latents is None:
                raise RuntimeError("VAE encode returned None")
            latents = [latent.to(self.device, dtype=self.dtype) for latent in latents]
            condition_latents = None
            if first_frame_is_clean:
                # Official WanTI2V.i2v encodes the reference image separately
                # and places it at latent time position 0. Dataset defaults
                # ref_img to video[:, 0], but explicit ref_image metadata can
                # provide a different image.
                ref_videos = [item.to(self.device, dtype=self.dtype).unsqueeze(1) for item in batch["ref_img"]]
                condition_latents = self.components.vae.encode(ref_videos)
                if condition_latents is None:
                    raise RuntimeError("VAE encode returned None for ref_img")
                # ref_img: [3, H, W] -> [3, 1, H, W] -> [48, 1, H/16, W/16].
                condition_latents = [latent.to(self.device, dtype=self.dtype) for latent in condition_latents]
            # noisy_latents and targets have the same shape as latents.
            # timesteps is [B]. In I2V/IT2V the first latent frame in
            # noisy_latents uses ref_img as clean visual conditioning. 这里后面改流式需要改，然后替换第一帧
            noisy_latents, targets, timesteps = add_noise_to_latents(
                latents=latents,
                scheduler=self.scheduler,
                device=self.device,
                dtype=self.dtype,
                first_frame_is_clean=first_frame_is_clean,
                condition_latents=condition_latents,
            )
            # contexts is list[[text_len, 4096]], then WanModel projects it to
            # [B, text_len, dim]. TI2V 5B uses text_len=512 and dim=3072.
            contexts = self._get_text_context(batch)
            # audio_embs is list[[T_video, 12, 768]]. WanModel will build
            # [B, F_latent, audio_context_tokens, dim] audio context internally.
            audio_embs = self._get_audio_context(batch)
            mask_clean_first_audio = self._mask_clean_first_audio(first_frame_is_clean)
            # seq_len is the max number of transformer video tokens after the
            # WanModel patch embedding. With patch_size=(1,2,2):
            # seq_len = F_latent * (H_latent/2) * (W_latent/2).
            # For [48, 2, 44, 80], seq_len = 2 * 22 * 40 = 1760.
            seq_len = self._max_seq_len(latents)
            # timestep_matrix is [B, seq_len]. The first latent frame tokens are
            # zero in I2V/IT2V; other tokens use the sampled diffusion timestep.
            timestep_matrix = self._build_timestep_matrix(  # [48, 2, 44, 80] WanModel patch size 是 (1, 2, 2)，所以 token grid 是：2*(44/2)*(80/2)=1760，前 1 * 22 * 40 = 880 个 token: 0，后 1 * 22 * 40 = 880 个 token: timestep
                latents=latents,
                timesteps=timesteps,
                seq_len=seq_len,
                first_frame_is_clean=first_frame_is_clean,
            )
        # 自动混合精度
        autocast_ctx = (
            torch.autocast(device_type=self.device.type, dtype=self.dtype)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with autocast_ctx:
            # WanModel input/output is list[[48, F_latent, H/16, W/16]].
            pred = self.model(
                noisy_latents,
                t=timestep_matrix,
                context=contexts,
                seq_len=seq_len,
                audio_emb=audio_embs,
                mask_clean_first_audio=mask_clean_first_audio,
            )

        pred_tensor = torch.stack([item.float() for item in pred])
        target_tensor = torch.stack([item.float() for item in targets])
        per_sample = velocity_loss_per_sample(pred_tensor, target_tensor, first_frame_is_clean)
        weights = self.scheduler.training_weight(timesteps).to(device=per_sample.device, dtype=per_sample.dtype)
        loss = (per_sample * weights).mean()

        logs = {"loss": float(loss.detach().cpu()), "loss_video": float(per_sample.mean().detach().cpu())}
        return loss, logs

    def _get_text_context(self, batch: dict[str, Any]) -> list[torch.Tensor]:
        source = str(self.cfg.get("text", {}).get("condition_source", "auto")).lower()
        prompt_emb = batch.get("prompt_emb")
        if source in {"auto", "embedding"} and prompt_emb is not None and all(x is not None for x in prompt_emb):
            return [x.to(self.device, dtype=self.dtype) for x in prompt_emb]
        if source == "embedding":
            raise ValueError("text.condition_source=embedding but batch has no prompt_emb")
        if self.components.text_encoder is None:
            raise ValueError("Text encoder was not loaded; set text.condition_source=embedding or provide prompt_emb")
        with torch.no_grad():
            return [x.to(self.device, dtype=self.dtype) for x in self.components.text_encoder(batch["text"], self.device)]

    def _get_audio_context(self, batch: dict[str, Any]) -> list[torch.Tensor] | None:
        audio_cfg = self.cfg.get("audio", {})
        if not isinstance(audio_cfg, dict) or not bool(audio_cfg.get("enabled", False)):
            return None

        audio_emb = batch.get("audio_emb")
        if audio_emb is None or not all(item is not None for item in audio_emb):
            raise ValueError("audio.enabled=true but batch has no audio_emb; check data.load_audio and metadata_keys.audio_emb")

        audio_embs = [item.to(self.device, dtype=self.dtype) for item in audio_emb]
        drop_prob = float(audio_cfg.get("drop_prob", 0.0))
        if drop_prob > 0 and torch.rand((), device=self.device) < drop_prob:
            audio_embs = [torch.zeros_like(item) for item in audio_embs]
        return audio_embs

    def _mask_clean_first_audio(self, first_frame_is_clean: bool) -> bool:
        audio_cfg = self.cfg.get("audio", {})
        if not isinstance(audio_cfg, dict) or not bool(audio_cfg.get("enabled", False)):
            return False
        return bool(first_frame_is_clean) and bool(audio_cfg.get("mask_clean_first_frame", True))

    def _max_seq_len(self, latents: list[torch.Tensor]) -> int:
        patch_t, patch_h, patch_w = self.components.patch_size
        del patch_t
        seq_len = max(latent.shape[1] * latent.shape[2] * latent.shape[3] // (patch_h * patch_w) for latent in latents)
        return int(seq_len)

    def _build_timestep_matrix(
        self,
        latents: list[torch.Tensor],
        timesteps: torch.Tensor,
        seq_len: int,
        first_frame_is_clean: bool,
    ) -> torch.Tensor:
        # WanTI2V.i2v masks the first latent frame as clean context. The model
        # receives per-token timesteps, so the first frame's tokens are zeroed
        # while the remaining video tokens use the sampled diffusion timestep.
        patch_h, patch_w = self.components.patch_size[1], self.components.patch_size[2]
        rows = []
        for latent, timestep in zip(latents, timesteps):
            _, frames, height, width = latent.shape
            grid = torch.ones(frames, height // patch_h, width // patch_w, device=self.device, dtype=self.dtype)
            if first_frame_is_clean:
                grid[0] = 0
            row = (grid * timestep.to(self.dtype)).flatten()
            if row.numel() < seq_len:
                row = torch.cat([row, row.new_full((seq_len - row.numel(),), timestep.to(self.dtype))])
            rows.append(row[:seq_len])
        return torch.stack(rows, dim=0)

    def _clip_grad_norm(self, max_grad_norm: float) -> float:
        clip_value = max_grad_norm if max_grad_norm > 0 else math.inf
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            if isinstance(self.model, FSDP):
                total_norm = self.model.clip_grad_norm_(clip_value)
                return self._grad_norm_to_float(total_norm)
        except Exception:
            pass
        params = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if not params:
            return 0.0
        total_norm = torch.nn.utils.clip_grad_norm_(params, clip_value)
        return self._grad_norm_to_float(total_norm)

    @staticmethod
    def _grad_norm_to_float(total_norm: torch.Tensor | float) -> float:
        if torch.is_tensor(total_norm):
            return float(total_norm.detach().float().cpu())
        return float(total_norm)

    def save_checkpoint(self, identifier: str, epoch: int) -> None:
        barrier()
        output_dir = os.path.join(str(self.training_cfg["output_dir"]), "checkpoints")
        if self.dist.is_main:
            os.makedirs(output_dir, exist_ok=True)
        barrier()
        path = os.path.join(output_dir, f"model-{identifier}.pth")

        model_state = self._model_state_dict_for_save()
        checkpoint = {
            "model": model_state,
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "epoch": epoch,
            "global_step": self.global_step,
            "config": self.cfg,
        }
        if self.dist.is_main:
            torch.save(checkpoint, path)
            rank_zero_print(f"Saved checkpoint: {path}")
        barrier()

    def _model_state_dict_for_save(self) -> dict[str, torch.Tensor] | None:
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType

            if isinstance(self.model, FSDP):
                cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, cfg):
                    return self.model.state_dict()
        except Exception:
            pass
        if self.dist.is_main:
            return unwrap_model(self.model).state_dict()
        return None

    def load_checkpoint(self, path: str, load_model_only: bool = False) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        state = checkpoint.get("model", checkpoint)
        self.model.load_state_dict(state, strict=False)
        if not load_model_only:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if "lr_scheduler" in checkpoint:
                self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            self.start_epoch = int(checkpoint.get("epoch", 0))
            self.global_step = int(checkpoint.get("global_step", 0))
        if dist.is_initialized():
            dist.barrier()
