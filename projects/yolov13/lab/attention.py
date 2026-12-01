# SPDX-License-Identifier: AGPL-3.0-only
# Adapted from iMoonLab/yolov13 ultralytics/nn/modules/block.py::AAttn.forward
# Upstream commit 73289949533efac82bb5f72ec19b746618656bd2.
"""Explicit, reversible attention implementations with unchanged model parameters."""
from contextlib import contextmanager
from threading import RLock
import torch
import torch.nn.functional as F
from ultralytics.nn.modules.block import AAttn

_BACKEND_LOCK = RLock()


def manual_forward(self, x):
    """Pinned upstream fallback arithmetic, independent of optional flash_attn."""
    batch, channels, height, width = x.shape
    tokens = height * width
    qk = self.qk(x).flatten(2).transpose(1, 2)
    value = self.v(x)
    positional = self.pe(value)
    value = value.flatten(2).transpose(1, 2)
    if self.area > 1:
        qk = qk.reshape(batch * self.area, tokens // self.area, channels * 2)
        value = value.reshape(batch * self.area, tokens // self.area, channels)
    local_batch, local_tokens, _ = qk.shape
    query, key = qk.split([channels, channels], dim=2)
    def heads(t):
        return t.transpose(1, 2).view(local_batch, self.num_heads, self.head_dim, local_tokens)
    query, key, value = heads(query), heads(key), heads(value)
    attention = (query.transpose(-2, -1) @ key) * (self.head_dim ** -0.5)
    exponent = torch.exp(attention - attention.max(dim=-1, keepdim=True).values)
    attention = exponent / exponent.sum(dim=-1, keepdim=True)
    out = (value @ attention.transpose(-2, -1)).permute(0, 3, 1, 2)
    out = out.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
    return self.proj(out + positional)


def sdpa_forward(self, x):
    batch, channels, height, width = x.shape
    tokens = height * width
    qk = self.qk(x).flatten(2).transpose(1, 2)
    value_map = self.v(x)
    positional = self.pe(value_map)
    value = value_map.flatten(2).transpose(1, 2)
    if self.area > 1:
        qk = qk.reshape(batch * self.area, tokens // self.area, channels * 2)
        value = value.reshape(batch * self.area, tokens // self.area, channels)
    local_batch, local_tokens, _ = qk.shape
    query, key = qk.split(channels, dim=2)
    def heads(t):
        return t.reshape(local_batch, local_tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
    out = F.scaled_dot_product_attention(heads(query), heads(key), heads(value),
                                         dropout_p=0.0, is_causal=False,
                                         scale=self.head_dim ** -0.5)
    out = out.transpose(1, 2).reshape(batch, tokens, channels)
    out = out.transpose(1, 2).reshape(batch, channels, height, width)
    return self.proj(out + positional)


@contextmanager
def attention_backend(name):
    """Process-global patch. Contexts serialize; all inference must use a context."""
    if name not in ('manual', 'sdpa'):
        raise ValueError(f'Unknown backend: {name}')
    with _BACKEND_LOCK:
        original = AAttn.forward
        try:
            AAttn.forward = {'manual': manual_forward, 'sdpa': sdpa_forward}[name]
            yield
        finally:
            AAttn.forward = original
