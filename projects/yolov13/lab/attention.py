# SPDX-License-Identifier: AGPL-3.0-only
# Adapted from iMoonLab/yolov13 ultralytics/nn/modules/block.py::AAttn.forward
# Upstream commit 73289949533efac82bb5f72ec19b746618656bd2.
"""Reversible SDPA substitution; no change to weights, areas or positional features."""
from contextlib import contextmanager
import torch.nn.functional as F
from ultralytics.nn.modules.block import AAttn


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
    """Process-local context; do not use concurrently with other backend contexts."""
    if name not in ('manual', 'sdpa'):
        raise ValueError(f'Unknown backend: {name}')
    original = AAttn.forward
    try:
        if name == 'sdpa':
            AAttn.forward = sdpa_forward
        yield
    finally:
        AAttn.forward = original
