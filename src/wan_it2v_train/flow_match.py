from __future__ import annotations

import torch


class FlowMatchScheduler:
    def __init__(
        self,
        num_inference_steps: int = 100,
        num_train_timesteps: int = 1000,
        shift: float = 5.0,
        sigma_max: float = 1.0,
        sigma_min: float = 0.0,
        inverse_timesteps: bool = False,
        extra_one_step: bool = True,
        reverse_sigmas: bool = False,
        loss_weight: str = "bsmntw",
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.loss_weight = loss_weight
        self.set_timesteps(num_inference_steps, training=True)

    def set_timesteps(
        self,
        num_inference_steps: int = 100,
        denoising_strength: float = 1.0,
        training: bool = False,
        shift: float | None = None,
        device: torch.device | None = None,
    ) -> None:
        if shift is not None:
            self.shift = shift
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        steps = num_inference_steps + 1 if self.extra_one_step else num_inference_steps
        sigmas = torch.linspace(sigma_start, self.sigma_min, steps, device=device)
        if self.extra_one_step:
            sigmas = sigmas[:-1]
        if self.inverse_timesteps:
            sigmas = torch.flip(sigmas, dims=[0])
        sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        if self.reverse_sigmas:
            sigmas = 1 - sigmas
        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps
        if training:
            self._build_training_weights(num_inference_steps, device=device)

    def _build_training_weights(self, num_inference_steps: int, device: torch.device | None = None) -> None:
        if self.loss_weight == "none":
            self.linear_timesteps_weights = torch.ones_like(self.timesteps, device=device)
            return
        if self.loss_weight != "bsmntw":
            raise ValueError(f"Unsupported loss_weight: {self.loss_weight}")
        x = self.timesteps
        y = torch.exp(-2 * ((x - num_inference_steps / 2) / num_inference_steps) ** 2)
        y_shifted = y - y.min()
        self.linear_timesteps_weights = y_shifted * (num_inference_steps / y_shifted.sum())

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        timestep_id = torch.randint(0, self.num_train_timesteps, (batch_size,), device=device)
        return self.timesteps.to(device)[timestep_id]

    def _sigma_for_timestep(self, timestep: torch.Tensor) -> torch.Tensor:
        timesteps = self.timesteps.to(timestep.device)
        diff = (timesteps[None, :] - timestep.flatten()[:, None]).abs()
        ids = torch.argmin(diff, dim=1)
        return self.sigmas.to(timestep.device)[ids]

    def add_noise(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = self._sigma_for_timestep(timestep).to(sample.dtype)
        while sigma.ndim < sample.ndim:
            sigma = sigma.unsqueeze(-1)
        return (1 - sigma) * sample + sigma * noise

    def training_target(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        timesteps = self.timesteps.to(timestep.device)
        diff = (timesteps[None, :] - timestep.flatten()[:, None]).abs()
        ids = torch.argmin(diff, dim=1)
        return self.linear_timesteps_weights.to(timestep.device)[ids]


def add_noise_to_latents(
    latents: list[torch.Tensor],
    scheduler: FlowMatchScheduler,
    device: torch.device,
    dtype: torch.dtype,
    first_frame_is_clean: bool,
    condition_latents: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    # Flow matching predicts velocity (noise - clean latent). For I2V/IT2V the
    # first latent frame remains clean and serves as visual conditioning. When
    # condition_latents is provided, that first frame comes from ref_img instead
    # of the target video's first frame, matching WanTI2V.i2v inference.
    # Each TI2V 5B latent is [48, F_latent, H/16, W/16]. For a 5-frame
    # 704x1280 video, Wan2.2 VAE produces [48, 2, 44, 80].
    batch_size = len(latents)
    # timesteps: [B], one sampled diffusion timestep per sample.
    timesteps = scheduler.sample_timesteps(batch_size, device=device)
    # noise/noisy/targets keep the same list structure and tensor shape as latents.
    noise = [torch.randn_like(latent, device=device, dtype=dtype) for latent in latents]
    noisy = []
    targets = []
    if condition_latents is None:
        condition_latents = latents
    if len(condition_latents) != len(latents):
        raise ValueError("condition_latents must have the same batch size as latents")

    for latent, condition_latent, eps, timestep in zip(latents, condition_latents, noise, timesteps):
        latent = latent.to(device=device, dtype=dtype)
        noisy_latent = scheduler.add_noise(latent, eps, timestep.unsqueeze(0)).to(device=device, dtype=dtype)
        if first_frame_is_clean:
            condition_latent = condition_latent.to(device=device, dtype=dtype)
            noisy_latent[:, :1] = condition_latent[:, :1]
        noisy.append(noisy_latent)
        targets.append(scheduler.training_target(latent, eps, timestep.unsqueeze(0)))
    return noisy, targets, timesteps
