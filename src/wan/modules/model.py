# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .attention import flash_attention

__all__ = ['WanModel']


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.amp.autocast('cuda', enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).float()


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x.float()).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        x = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),
            k=rope_apply(k, grid_sizes, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanAudioProjModel(nn.Module):
    """把 wav2vec 逐视频帧 embedding 投影成 Wan 每个 latent frame 的 audio tokens。

    输入沿用旧项目/InfiniteTalk 风格的音频聚合方式：
    - first_frame_audio: [B, 1, audio_window, audio_layers, audio_dim]
      第一个 latent frame 对应视频第 0 帧，直接使用完整 5 帧音频滑窗。
    - latter_frame_audio: [B, F_latent - 1, vae_scale + audio_window - 1, audio_layers, audio_dim]
      后续每个 latent frame 对应 4 个视频帧，并从这些帧的滑窗中取 8 个窗口片段。

    输出是 [B, F_latent, context_tokens, dim]；Wan2.2 TI2V 5B 里 dim=3072。
    """

    def __init__(
        self,
        audio_window=5,
        vae_scale=4,
        audio_layers=12,
        audio_dim=768,
        intermediate_dim=512,
        output_dim=3072,
        context_tokens=32,
        norm_output_audio=True,
    ):
        super().__init__()
        self.audio_window = int(audio_window)
        self.vae_scale = int(vae_scale)
        self.audio_layers = int(audio_layers)
        self.audio_dim = int(audio_dim)
        self.latter_window = self.vae_scale + self.audio_window - 1
        self.intermediate_dim = int(intermediate_dim)
        self.output_dim = int(output_dim)
        self.context_tokens = int(context_tokens)

        # 首帧和后续 latent frame 的输入窗口长度不同，所以使用两个第一层投影。
        # 首帧: 5 * 12 * 768；后续: 8 * 12 * 768。
        self.proj1 = nn.Linear(self.audio_window * self.audio_layers * self.audio_dim, self.intermediate_dim)
        self.proj1_latter = nn.Linear(self.latter_window * self.audio_layers * self.audio_dim, self.intermediate_dim)
        self.proj2 = nn.Linear(self.intermediate_dim, self.intermediate_dim)
        self.proj3 = nn.Linear(self.intermediate_dim, self.context_tokens * self.output_dim)
        self.norm = nn.LayerNorm(self.output_dim) if norm_output_audio else nn.Identity()

    def forward(self, first_frame_audio, latter_frame_audio):
        # first_frame_audio: [B, 1, 5, 12, 768] -> [B, 1, intermediate_dim]
        b = first_frame_audio.shape[0]
        first = first_frame_audio.reshape(b, first_frame_audio.shape[1], -1)
        first = torch.relu(self.proj1(first.reshape(-1, first.shape[-1]))).view(b, first_frame_audio.shape[1], -1)

        if latter_frame_audio.shape[1] > 0:
            # latter_frame_audio: [B, F_latent-1, 8, 12, 768] -> [B, F_latent-1, intermediate_dim]
            latter = latter_frame_audio.reshape(b, latter_frame_audio.shape[1], -1)
            latter = torch.relu(self.proj1_latter(latter.reshape(-1, latter.shape[-1]))).view(
                b, latter_frame_audio.shape[1], -1)
            audio = torch.cat([first, latter], dim=1)
        else:
            audio = first

        b, frames, channels = audio.shape
        # 每个 latent frame 生成 context_tokens 个 audio token，供 DiT block 做 cross-attention。
        audio = torch.relu(self.proj2(audio.reshape(b * frames, channels)))
        audio = self.proj3(audio).view(b * frames, self.context_tokens, self.output_dim)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            audio = self.norm(audio)
        return audio.view(b, frames, self.context_tokens, self.output_dim)


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm,
                                            eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        # 默认保持官方 Wan block 行为；只有 load_wan_components 里 audio.enabled=true
        # 时才会真正挂载 audio_norm/audio_cross_attn。
        self.audio_cross_attn = None
        self.audio_norm = None

    def enable_audio_cross_attention(self, zero_init_output=True):
        """给当前 block 挂载逐 latent frame 的 audio cross-attention。"""
        self.audio_norm = WanLayerNorm(self.dim, self.eps, elementwise_affine=True)
        self.audio_cross_attn = WanCrossAttention(self.dim, self.num_heads, (-1, -1), self.qk_norm, self.eps)
        if zero_init_output:
            # 输出层置零让新增 audio 分支初始为 no-op，避免一开始破坏官方 pretrained 权重行为。
            nn.init.zeros_(self.audio_cross_attn.o.weight)
            if self.audio_cross_attn.o.bias is not None:
                nn.init.zeros_(self.audio_cross_attn.o.bias)

    def _audio_cross_attention(self, x, grid_sizes, audio_context):
        """逐样本、逐 latent frame 注入 audio condition。

        x: [B, seq_len, dim]，seq_len 里可能包含 batch padding。
        grid_sizes: [B, 3]，每个样本的真实 token grid 是 [F, H, W]。
        audio_context: [B, F, audio_tokens, dim]。
        """
        if audio_context is None or self.audio_cross_attn is None or self.audio_norm is None:
            return x.new_zeros(x.shape)

        output = []
        for i, (f, h, w) in enumerate(grid_sizes.tolist()):
            f, h, w = int(f), int(h), int(w)
            seq_len = f * h * w
            # 只取真实 token，跳过 padding；再按帧还原为 [F, H*W, dim]。
            x_i = self.audio_norm(x[i:i + 1, :seq_len])
            x_i = x_i.view(1, f, h * w, self.dim).reshape(f, h * w, self.dim)

            context_i = audio_context[i]
            if context_i.shape[0] < f:
                # 极端情况下 audio context 短于 latent frame 数，重复最后一帧兜底。
                pad = context_i[-1:].expand(f - context_i.shape[0], -1, -1)
                context_i = torch.cat([context_i, pad], dim=0)
            context_i = context_i[:f].reshape(f, -1, self.dim).to(device=x.device, dtype=x.dtype)

            # 把 F 当成 attention batch 维度：每个视频 latent frame 只看对应帧的 audio tokens。
            y_i = self.audio_cross_attn(x_i, context_i, None).reshape(1, seq_len, self.dim)
            if seq_len < x.shape[1]:
                y_i = torch.cat([y_i, y_i.new_zeros(1, x.shape[1] - seq_len, self.dim)], dim=1)
            output.append(y_i)
        return torch.cat(output, dim=0)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        audio_context=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, L1, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            audio_context(Tensor, optional): Shape [B, F, audio_tokens, C]
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            # e 是 WanModel.forward 里由 timestep 生成的 per-token 调制向量：
            # [B, L, 6, C]。self.modulation 是每层可学习偏置：[1, 6, C]。
            # 相加后切成 6 组 AdaLN 参数：
            # e[0]/e[1]/e[2] 用于 self-attention 的 shift/scale/gate；
            # e[3]/e[4]/e[5] 用于 FFN 的 shift/scale/gate。
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        assert e[0].dtype == torch.float32

        # 1. Self-Attention：只在视频 latent tokens 内部建模时空关系。
        # x: [B, L, C]，L = F * H * W 加 padding 后的 seq_len。
        # norm1(x) 先做 LayerNorm，再用 timestep 的 shift/scale 做 AdaLN：
        # norm1(x) * (1 + scale_msa) + shift_msa。
        # self_attn 内部会根据 grid_sizes 使用 3D RoPE。
        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            seq_lens, grid_sizes, freqs)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            # gate_msa 控制 self-attention 残差强度。
            x = x + y * e[2].squeeze(2)

        # 2. Text Cross-Attention -> Audio Cross-Attention -> FFN。
        # audio_context=None 时 _audio_cross_attention 返回 0，不影响官方路径。
        def cross_attn_ffn(x, context, context_lens, e, audio_context):
            # 2.1 文本注入：context 是 text_embedding 后的 [B, text_len, C]。
            # 这是官方 Wan block 原有的 cross-attention。
            x = x + self.cross_attn(self.norm3(x), context, context_lens)

            # 2.2 音频注入：audio_context 是 [B, F, audio_tokens, C]。
            # _audio_cross_attention 会把 x 按 grid_sizes 还原为逐帧 token：
            # [B, F*H*W, C] -> 每个样本 [F, H*W, C]，
            # 然后每个 latent frame 只 attend 对应帧的 audio tokens。
            x = x + self._audio_cross_attention(x, grid_sizes, audio_context)

            # 2.3 FFN：继续使用 timestep 的第二组 shift/scale/gate。
            y = self.ffn(
                self.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
            with torch.amp.autocast('cuda', dtype=torch.float32):
                # gate_mlp 控制 FFN 残差强度。
                x = x + y * e[5].squeeze(2)
            return x

        # 把 cross-attention 和 FFN 放进内部函数，方便 gradient checkpointing 复用同一 block 调用签名。
        x = cross_attn_ffn(x, context, context_lens, e, audio_context)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, L1, C]
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            x = (
                self.head(
                    self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)))
        return x


class WanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v', 'ti2v', 's2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            WanAttentionBlock(dim, ffn_dim, num_heads, window_size, qk_norm,
                              cross_attn_norm, eps) for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
                               dim=1)

        # initialize weights
        self.init_weights()

        # Full activation checkpointing re-computes transformer blocks/head
        # during backward to reduce activation memory at the cost of speed.
        self.gradient_checkpointing = False
        self.audio_proj = None
        self.audio_window = 5
        self.audio_vae_scale = 4
        self.audio_layers = 12
        self.audio_dim = 768
        self.audio_context_tokens = 32
        self.audio_conditioning_enabled = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    def enable_audio_conditioning(
        self,
        audio_window=5,
        vae_scale=4,
        audio_layers=12,
        audio_dim=768,
        intermediate_dim=512,
        context_tokens=32,
        norm_output_audio=True,
        zero_init_audio_output=True,
    ):
        """按配置给 WanModel 动态添加 audio condition 模块。

        这里放在 from_pretrained() 之后调用：官方 checkpoint 先正常加载，
        新增 audio_proj 和每层 audio_cross_attn 再随机初始化并参与训练。
        """
        self.audio_window = int(audio_window)
        self.audio_vae_scale = int(vae_scale)
        self.audio_layers = int(audio_layers)
        self.audio_dim = int(audio_dim)
        self.audio_context_tokens = int(context_tokens)
        self.audio_proj = WanAudioProjModel(
            audio_window=self.audio_window,
            vae_scale=self.audio_vae_scale,
            audio_layers=self.audio_layers,
            audio_dim=self.audio_dim,
            intermediate_dim=intermediate_dim,
            output_dim=self.dim,
            context_tokens=self.audio_context_tokens,
            norm_output_audio=norm_output_audio,
        )
        for block in self.blocks:
            block.enable_audio_cross_attention(zero_init_output=zero_init_audio_output)

        # 如果调用时模型已经在 GPU/bf16 上，新增模块也要同步到同一 device/dtype。
        # 当前 load_wan_components 是在 model.to() 之前调用，因此这里一般还是 CPU/fp32。
        device = self.patch_embedding.weight.device
        dtype = self.patch_embedding.weight.dtype
        self.audio_proj.to(device=device, dtype=dtype)
        for block in self.blocks:
            block.audio_norm.to(device=device, dtype=dtype)
            block.audio_cross_attn.to(device=device, dtype=dtype)
        self.audio_conditioning_enabled = True

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        y=None,
        audio_emb=None,
        mask_clean_first_audio=False,
    ):
        r"""
        Forward pass through the diffusion model.

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F_latent, H_latent, W_latent].
                TI2V 5B 当前是 [48, F_latent, H/16, W/16]。
            t (Tensor):
                Diffusion timesteps. 可以是 [B]，也可以是 [B, seq_len] 的 per-token timestep。
                IT2V/I2V 训练里第一帧 token 的 timestep 会被置为 0。
            context (List[Tensor]):
                List of text embeddings each with shape [text_len, 4096] before text_embedding projection.
            seq_len (`int`):
                Batch 内 patch 后最大视频 token 数：F_latent * (H_latent/2) * (W_latent/2)。
            y (List[Tensor], *optional*):  y在2.2 5B的TI2V中没有使用
                Conditional video inputs for image-to-video mode, same shape as x
            audio_emb (List[Tensor] | Tensor, *optional*):
                逐视频帧 wav2vec embeddings，单样本 shape 是 [T_video, 12, 768]。
                启用 audio conditioning 时会在模型内变成 [B, F_latent, audio_context_tokens, dim]。
            mask_clean_first_audio (`bool`, *optional*):
                I2V/IT2V 首个 latent frame 已被 clean ref 替换时，是否清零第 0 个 latent frame 的 audio context。

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings  # 这里x是list，每个item是[48, F_latent, H/16, W/16]
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]  # [48, F_latent, H/16, W/16] -> [48, F_latent, H/32, W/32] -> [1, 3072, F_latent, H/32, W/32]
        grid_sizes = torch.stack(  # 保存每个样本 patch 后的 3D token grid：[F_patch, H_patch, W_patch]
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]  # 把patch的F、H、W拉平
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([  # 把 batch 内样本 padding 到统一长度 seq_len，然后拼成一个 batch tensor
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        if t.dim() == 1:
            t = t.expand(t.size(0), seq_len)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            bt = t.size(0)
            t = t.flatten()
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim,
                                        t).unflatten(0, (bt, seq_len)).float())
            e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        # text context: list[[text_len, 4096]] -> [B, text_len, dim]。
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))
        # audio context: list[[T_video, 12, 768]] -> [B, F_latent, audio_tokens, dim]；
        # audio_emb=None 时返回 None，后续 block 不会注入音频。
        audio_context = self._prepare_audio_context(
            audio_emb,
            grid_sizes,
            mask_clean_first_audio=mask_clean_first_audio,
        )

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            audio_context=audio_context)

        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward

        ckpt_kwargs = {"use_reentrant": False}
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                # gradient checkpointing 路径必须把 audio_context 作为 tensor 输入传进去，
                # backward 重算 block 时才能复现完整条件路径。
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x,
                    e0,
                    seq_lens,
                    grid_sizes,
                    self.freqs,
                    context,
                    context_lens,
                    audio_context,
                    **ckpt_kwargs,
                )
            else:
                x = block(x, **kwargs)

        # head
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            x = torch.utils.checkpoint.checkpoint(
                create_custom_forward(self.head), x, e, **ckpt_kwargs)
        else:
            x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]

    def _prepare_audio_context(self, audio_emb, grid_sizes, mask_clean_first_audio=False):
        """把 batch 里的原始 audio embedding 对齐并投影到 DiT hidden dim。

        输入 audio_emb 可以是 list[[T, 12, 768]] 或 [B, T, 12, 768]。
        grid_sizes 提供每个样本的 F_latent，用它反推需要多少个视频帧音频：
        target_video_frames = 1 + (F_latent - 1) * 4。
        mask_clean_first_audio=True 时，只清零投影后的第 0 个 latent-frame audio context，
        不改原始 audio_emb[0]，避免影响后续 latent frame 的滑窗聚合。
        """
        if audio_emb is None:
            return None
        if self.audio_proj is None:
            raise ValueError("audio_emb was provided but audio conditioning is not enabled")

        if torch.is_tensor(audio_emb):
            audio_items = [audio_emb] if audio_emb.dim() == 3 else [u for u in audio_emb]
        else:
            audio_items = list(audio_emb)
        if len(audio_items) != grid_sizes.shape[0]:
            raise ValueError(f"audio_emb batch size {len(audio_items)} does not match video batch size {grid_sizes.shape[0]}")

        contexts = []
        for raw_audio, grid_size in zip(audio_items, grid_sizes.tolist()):
            latent_frames = int(grid_size[0])
            # VAE 时间压缩关系：第 0 个 latent frame 对应视频第 0 帧；
            # 后面每 4 个视频帧对应 1 个 latent frame。
            target_video_frames = 1 + max(0, latent_frames - 1) * self.audio_vae_scale
            raw_audio = self._normalize_audio_tensor(raw_audio, target_video_frames)
            audio_windows = self._audio_sliding_windows(raw_audio)
            contexts.append(self._project_audio_windows(audio_windows, latent_frames))

        # batch 内如果 F_latent 不同，padding 到相同 F，block 里会按 grid_sizes 只取真实帧。
        max_frames = max(context.shape[0] for context in contexts)
        padded = []
        for context in contexts:
            if context.shape[0] < max_frames:
                pad = context.new_zeros(max_frames - context.shape[0], context.shape[1], context.shape[2])
                context = torch.cat([context, pad], dim=0)
            padded.append(context)
        audio_context = torch.stack(padded, dim=0)
        if mask_clean_first_audio and audio_context.shape[1] > 0:
            # 第 0 个 latent frame 在 I2V/IT2V 中可能来自外部 ref，而不是视频第 0 帧；
            # 清零这里可以避免“clean ref latent + video frame 0 audio”错配。
            audio_context = audio_context.clone()
            audio_context[:, 0] = 0
        return audio_context

    def _normalize_audio_tensor(self, audio, target_video_frames):
        """把单样本 audio tensor 规范成 [target_video_frames, audio_layers, audio_dim]。"""
        audio = audio.to(device=self.patch_embedding.weight.device, dtype=self.patch_embedding.weight.dtype)
        if audio.dim() == 4 and audio.shape[0] == 1:
            audio = audio.squeeze(0)
        if audio.dim() != 3:
            raise ValueError(f"audio_emb must have shape [T, {self.audio_layers}, {self.audio_dim}], got {tuple(audio.shape)}")
        if audio.shape[1] != self.audio_layers and audio.shape[0] == self.audio_layers:
            audio = audio.transpose(0, 1).contiguous()
        if audio.shape[1] != self.audio_layers or audio.shape[2] != self.audio_dim:
            raise ValueError(
                f"audio_emb must have shape [T, {self.audio_layers}, {self.audio_dim}], got {tuple(audio.shape)}")
        if audio.shape[0] == 0:
            raise ValueError("audio_emb must not be empty")

        if audio.shape[0] < target_video_frames:
            # audio 比视频短时重复最后一帧补齐，避免因为少量尾帧缺失直接丢样本。
            pad = audio[-1:].expand(target_video_frames - audio.shape[0], -1, -1)
            audio = torch.cat([audio, pad], dim=0)
        return audio[:target_video_frames].contiguous()

    def _audio_sliding_windows(self, audio):
        # [T, 12, 768] -> [T, 5, 12, 768]。
        # 边界帧用 clamp 复制，例如第 0 帧窗口实际是 [0, 0, 0, 1, 2]。
        radius = self.audio_window // 2
        offsets = torch.arange(self.audio_window, device=audio.device) - radius
        indices = torch.arange(audio.shape[0], device=audio.device).unsqueeze(1) + offsets.unsqueeze(0)
        indices = indices.clamp_(0, audio.shape[0] - 1).long()
        return audio[indices]

    def _project_audio_windows(self, audio_windows, latent_frames):
        # 第一个 latent frame 使用视频第 0 帧的完整 5 帧音频窗口：
        # [5, 12, 768] -> AudioProjModel 的 first_frame_audio。
        first_frame_audio = audio_windows[:1].unsqueeze(0)
        if latent_frames > 1:
            required_latter = (latent_frames - 1) * self.audio_vae_scale
            # 后续视频帧先按 VAE stride=4 分组：
            # [1 + 4*n] 里的后 4*n 帧 -> [n, 4, 5, 12, 768]。
            latter = audio_windows[1:1 + required_latter].reshape(
                1, latent_frames - 1, self.audio_vae_scale, self.audio_window, self.audio_layers, self.audio_dim)
            mid_idx = self.audio_window // 2
            # 每 4 个视频帧聚合为 8 个窗口片段：
            # 第 1 帧取窗口前 3 个位置；中间 2 帧各取中心位置；第 4 帧取窗口后 3 个位置。
            first_of_group = latter[:, :, :1, :mid_idx + 1]
            middle_of_group = latter[:, :, 1:-1, mid_idx:mid_idx + 1]
            last_of_group = latter[:, :, -1:, mid_idx:]
            latter_frame_audio = torch.cat([
                first_of_group.reshape(1, latent_frames - 1, -1, self.audio_layers, self.audio_dim),
                middle_of_group.reshape(1, latent_frames - 1, -1, self.audio_layers, self.audio_dim),
                last_of_group.reshape(1, latent_frames - 1, -1, self.audio_layers, self.audio_dim),
            ], dim=2)
        else:
            latter_frame_audio = audio_windows.new_empty(
                1, 0, self.audio_vae_scale + self.audio_window - 1, self.audio_layers, self.audio_dim)
        # 输出 [F_latent, audio_context_tokens, dim]，供每层 WanAttentionBlock 使用。
        return self.audio_proj(first_frame_audio, latter_frame_audio).squeeze(0)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
