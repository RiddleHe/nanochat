"""Single-head control: values come from the current pre-normalized residual.

At targets, y = a_scale * W_O * Attention(Q, K, RMSNorm(x_current)).
Q/K also use RMSNorm(x_current); there is no W_V. The initial residual is raw
Emb, as in the embedding-value control. Ordinary layers are unchanged.
"""

from dataclasses import dataclass

from nanochat.model.gpt_base_single_qk_embed_no_embed_norm import (
    GPTBaseSingleQKEmbedNoEmbedNormConfig,
    GPTBaseSingleQKEmbedNoEmbedNorm,
    SingleQKEmbeddingAttention,
)


@dataclass
class GPTBaseSingleQKCurrentNoEmbedNormConfig(GPTBaseSingleQKEmbedNoEmbedNormConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.norm_value_input:
            raise ValueError("Current-state values already use the block's RMSNorm(x); "
                             "norm_value_input only controls the unused Emb branch")


class SingleQKCurrentAttention(SingleQKEmbeddingAttention):
    def forward(self, x, x0, ve, cos_sin, kv_cache):
        # Block.forward supplies x = RMSNorm(current residual). Reuse the
        # single-head mixer, projection, scalar and cache with these values.
        # In decoding, each layer caches its own historical normalized states.
        return super().forward(x, x, ve, cos_sin, kv_cache)


class GPTBaseSingleQKCurrentNoEmbedNorm(GPTBaseSingleQKEmbedNoEmbedNorm):
    attention_class = SingleQKCurrentAttention

    # Same matrices, attention dimensions and scalar work as the Emb control:
    # inherited parameter/FLOP accounting and initialization apply unchanged.
