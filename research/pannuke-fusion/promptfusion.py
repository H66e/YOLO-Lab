"""Prompt-conditioned fusion modules for YOLOv13 × YOLOE integration.

Architecture: neck features → reduce → HyperACE → FiLM(prompt) → expand → gated residual
Injection points:
  ① FiLM modulation on HyperACE output (channel-wise γ, β from prompt)
  ② PromptChannelBias on cv3 features before contrastive head (optional, lightweight)
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class FiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on prompt embeddings.

    Takes context tensor C (B, width, H, W) and prompt embedding p (B, Q, embed) or (B, embed),
    produces modulated context C' = γ(p) ⊙ C + β(p) where γ, β are channel-wise scales/shifts.

    Zero-initialized so starting point is identity: γ→1, β→0.
    """
    def __init__(self, embed=512, width=32):
        super().__init__()
        self.gamma = nn.Sequential(
            nn.Linear(embed, 128),
            nn.SiLU(),
            nn.Linear(128, width)
        )
        self.beta = nn.Sequential(
            nn.Linear(embed, 128),
            nn.SiLU(),
            nn.Linear(128, width)
        )
        # Zero-init last layer, gamma biased to 1 so C' ≈ C at start
        nn.init.zeros_(self.gamma[-1].weight)
        nn.init.ones_(self.gamma[-1].bias)
        nn.init.zeros_(self.beta[-1].weight)
        nn.init.zeros_(self.beta[-1].bias)

    def forward(self, context, p):
        """
        Args:
            context: (B, width, H, W) spatial features from HyperACE
            p: (B, Q, embed) multi-prompt or (B, embed) pooled prompt embedding
        Returns:
            (B, width, H, W) modulated context
        """
        if p.ndim == 3:  # Multi-prompt: average pool
            p = p.mean(1)
        gamma = self.gamma(p)[:, :, None, None]  # (B, width, 1, 1)
        beta = self.beta(p)[:, :, None, None]
        return gamma * context + beta


class PromptChannelBias(nn.Module):
    """Lightweight prompt-to-feature residual for cv3 output (injection point ②).

    Adds gated channel-wise bias derived from prompt: f' = f + λ · MLP(p)
    Zero-initialized λ gate ensures starting point equals baseline.
    """
    def __init__(self, embed=512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed, 256),
            nn.SiLU(),
            nn.Linear(256, embed)
        )
        self.lam = nn.Parameter(torch.zeros(1))
        # An exact zero gate preserves identity while the projection gives it a gradient.

    def forward(self, features, p):
        """
        Args:
            features: (B, 512, H, W) cv3 output before contrastive head
            p: (B, Q, 512) or (B, 512) prompt embedding
        Returns:
            (B, 512, H, W) adjusted features
        """
        if p.ndim == 3:
            p = p.mean(1)  # (B, 512)
        bias = self.proj(p)[:, :, None, None]  # (B, 512, 1, 1)
        return features + self.lam * bias


class PromptFusion(nn.Module):
    """Prompt-conditioned multi-scale fusion with HyperACE and FiLM.

    Replaces the prompt-blind additive Fusion. Data flow:
      neck P3,P4,P5 → reduce(1×1 conv) → HyperACE(multi-scale context) →
      FiLM(prompt modulation) → expand(1×1 conv) → gated residual to each level

    Args:
        arm: "hyperace" (use HyperACE core) or "conv" (match params with LocalContext)
        channels: list of neck feature channel counts [c3, c4, c5]
        width: bottleneck dimension (default 32)
        prompt_dim: prompt embedding dimension (default 512)
        enable_film: whether to apply FiLM modulation (default True, Stage C)
    """
    def __init__(self, arm, channels, width=32, prompt_dim=512, enable_film=True):
        super().__init__()
        self.enable_film = enable_film

        # Lazy import to avoid circular dependency and keep v13 modules private
        from model import blocks, parameters, LocalContext

        self.reduce = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.expand = nn.ModuleList(nn.Conv2d(width, c, 1) for c in channels)
        self.gates = nn.Parameter(torch.zeros(len(channels)))  # Zero-init residual gates

        # Context aggregation core (unchanged from original Fusion)
        core = blocks().HyperACE(width, width, channel_adjust=False)
        if arm == "hyperace":
            self.context = core
        elif arm == "conv":
            initial = LocalContext(width, 1)
            hidden = 1 + round((parameters(core) - parameters(initial)) / (10 * width + 1))
            self.context = LocalContext(width, hidden)
            assert abs(parameters(self.context) / parameters(core) - 1) < 0.1
        else:
            raise ValueError(f"Unknown arm: {arm}")

        # Prompt modulation (injection point ①)
        if enable_film:
            self.film = FiLM(embed=prompt_dim, width=width)
        else:
            self.film = None

    def forward(self, features, prompts=None):
        """
        Args:
            features: list of [(B, c3, h3, w3), (B, c4, h4, w4), (B, c5, h5, w5)] from neck
            prompts: (B, Q, 512) prompt embeddings per batch, or None to disable FiLM
        Returns:
            list of modulated features, same shapes as input
        """
        # Reduce to bottleneck and aggregate multi-scale context
        reduced = [proj(x) for proj, x in zip(self.reduce, features)]
        context = self.context(reduced)  # (B, width, h_mid, w_mid)

        # Apply prompt modulation if enabled and prompts provided
        if self.film is not None and prompts is not None:
            context = self.film(context, prompts)

        # Expand and add gated residual to original features
        return [
            x + gate * proj(F.interpolate(context, size=x.shape[-2:], mode="nearest"))
            for x, gate, proj in zip(features, self.gates, self.expand)
        ]


class FilmOnlyFusion(nn.Module):
    """Middle-scale convolution with FiLM and gated residual connections."""

    def __init__(self, channels, width=32):
        super().__init__()
        self.reduce = nn.Conv2d(channels[1], width, 1)
        self.context = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(width, width, 1))
        self.expand = nn.ModuleList(nn.Conv2d(width, c, 1) for c in channels)
        self.gates = nn.Parameter(torch.zeros(len(channels)))
        self.film = FiLM(width=width)

    def forward(self, features, prompts=None):
        context = self.context(self.reduce(features[1]))
        if prompts is not None:
            context = self.film(context, prompts)
        return [
            x + gate * project(F.interpolate(context, size=x.shape[-2:], mode="nearest"))
            for x, gate, project in zip(features, self.gates, self.expand)
        ]


@contextmanager
def condition_bias(head, bias, prompts):
    """Hook each scale's cv3 tower for exactly one paired prediction."""
    if bias is None or prompts is None:
        yield
        return
    handles = []
    try:
        for tower in head.cv3:
            handles.append(tower.register_forward_hook(lambda _, inputs, output: bias(output, prompts)))
        yield
    finally:
        for handle in handles:
            handle.remove()
