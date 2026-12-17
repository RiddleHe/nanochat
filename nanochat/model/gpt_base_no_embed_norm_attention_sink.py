"""Ordinary baseline attention with a learned zero-value sink per target head."""
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from nanochat.model import gpt_base as base
from nanochat.model.gpt_base_no_embed_norm import GPTBaseNoEmbedNorm


@dataclass
class GPTBaseNoEmbedNormAttentionSinkConfig(base.GPTBaseConfig):
    attention_sink: bool = False
    # Retain the shared runner's serialized target-list field.
    pooled_qk_target_layers: tuple[int, ...] | None = None
    attention_chunk_size: int = 128

    def __post_init__(self):
        if type(self.attention_sink) is not bool:
            raise ValueError('attention_sink must be a boolean')
        if self.n_layer < 1 or not self.window_pattern or any(c not in 'SL' for c in self.window_pattern):
            raise ValueError('Require positive depth and an S/L window_pattern')
        if self.n_head < 1 or self.n_kv_head != self.n_head or self.n_embd % self.n_head or (self.n_embd // self.n_head) % 2:
            raise ValueError('Require equal Q/K/V head counts and an even head dimension')
        if type(self.attention_chunk_size) is not int or self.attention_chunk_size < 1:
            raise ValueError('attention_chunk_size must be a positive integer')
        enabled = [f.name for f in fields(base.GPTBaseConfig) if getattr(self, f.name) is True]
        if enabled:
            raise ValueError(f'Baseline sink requires all BoV flags disabled: {enabled}')
        full = {i for i in range(self.n_layer)
                if self.window_pattern[i % len(self.window_pattern)] == 'L' or i == self.n_layer - 1}
        targets = self.pooled_qk_target_layers
        if targets is None:
            targets = sorted(full)
        if (not isinstance(targets, (list, tuple)) or not targets
                or any(type(i) is not int or i not in full for i in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError('pooled_qk_target_layers must be distinct full-attention layer indices')
        self.pooled_qk_target_layers = tuple(sorted(targets))


class BaselineSinkAttention(base.CausalSelfAttention):
    def __init__(self, config, layer_idx, window_size):
        super().__init__(config, layer_idx, window_size)
        self.chunk_size = config.attention_chunk_size
        self.sink_logit = nn.Parameter(torch.empty(self.n_head, dtype=torch.float32))

    def _chunk(self, q, k, v, query_positions, key_positions):
        scores = (q @ k.transpose(-2, -1)).float() * self.head_dim**-0.5
        distance = query_positions[:, None] - key_positions[None, :]
        allowed = distance >= 0
        if self.window_size[0] >= 0:
            allowed = allowed & (distance <= self.window_size[0])
        scores = scores.masked_fill(~allowed, -torch.inf)
        sink = self.sink_logit.view(1, self.n_head, 1, 1).expand(*scores.shape[:-1], 1)
        # Keep the sink in the denominator, then discard its zero-value term.
        probabilities = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        return probabilities.to(v.dtype) @ v

    def forward(self, x, x0, ve, cos_sin, kv_cache):
        batch, length, width = x.shape
        q = self.c_q(x).view(batch, length, self.n_head, self.head_dim)
        k = self.c_k(x).view(batch, length, self.n_head, self.head_dim)
        v = self.c_v(x).view(batch, length, self.n_head, self.head_dim)
        q = base.norm(base.apply_rotary_emb(q, *cos_sin)) * 1.2
        k = base.norm(base.apply_rotary_emb(k, *cos_sin)) * 1.2
        offset = 0
        if kv_cache is not None:
            if torch.is_grad_enabled():
                raise ValueError('KV cache is inference-only; use no_grad or inference_mode')
            offset = kv_cache.get_pos()
            end = offset + length
            if end > kv_cache.max_seq_len:
                raise ValueError('Sequence exceeds KV cache capacity')
            key_cache, value_cache = kv_cache.get_layer_cache(self.layer_idx)
            key_cache[:, offset:end].copy_(k)
            value_cache[:, offset:end].copy_(v)
            k, v = key_cache[:, :end], value_cache[:, :end]
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        chunks = []
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            key_start = max(0, offset + start - self.window_size[0]) if self.window_size[0] >= 0 else 0
            key_end = offset + end
            args = (q[:, :, start:end], k[:, :, key_start:key_end], v[:, :, key_start:key_end],
                    torch.arange(offset + start, offset + end, device=x.device),
                    torch.arange(key_start, key_end, device=x.device))
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(self._chunk, *args, use_reentrant=False))
            else:
                chunks.append(self._chunk(*args))
        y = torch.cat(chunks, dim=2).transpose(1, 2).contiguous().view(batch, length, width)
        output = self.c_proj(y)
        if kv_cache is not None and self.layer_idx == kv_cache.n_layers - 1:
            kv_cache.advance(length)
        return output, None


class GPTBaseNoEmbedNormAttentionSink(GPTBaseNoEmbedNorm):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__(config, pad_vocab_size_to)
        if config.attention_sink:
            for i in config.pooled_qk_target_layers:
                self.transformer.h[i].attn = BaselineSinkAttention(config, i, self.window_sizes[i])

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        for block in self.transformer.h:
            if hasattr(block.attn, 'sink_logit'):
                block.attn.sink_logit.zero_()

    def num_scaling_params(self):
        counts = super().num_scaling_params()
        sinks = sum(b.attn.sink_logit.numel() for b in self.transformer.h if hasattr(b.attn, 'sink_logit'))
        counts['transformer_matrices'] -= sinks
        counts['scalars'] += sinks
        return counts

    # Inherited FLOP accounting excludes sink_logit scalars and softmax work.
    # The matrix/attention budget equals baseline; this does not imply equal runtime.
