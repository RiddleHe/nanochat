"""
Model registry for selecting between different model architectures.

Usage:
    from nanochat.model_registry import get_model
    ConfigClass, ModelClass = get_model("gpt")        # base GPT
    ConfigClass, ModelClass = get_model("gpt_base")   # pre-norm Transformer without smear

All variants are registered eagerly at module-import time. Configs that only
flip flags on a base config are subclassed inline and grouped by their model
family below.
"""

from dataclasses import dataclass

# -----------------------------------------------------------------------------
# gpt.py family: full nanochat GPT (value embeds, lambdas, smear, ...)
# -----------------------------------------------------------------------------
from nanochat.model.gpt import GPTConfig, GPT

@dataclass
class GPTNoLambdaConfig(GPTConfig):
    use_lambdas: bool = False

# -----------------------------------------------------------------------------
# gpt_base.py family: pre-norm Transformer with optional BoV routing, no smear
# -----------------------------------------------------------------------------
from nanochat.model.gpt_base import GPTBaseConfig, GPTBase
from nanochat.model.gpt_base_no_embed_norm import GPTBaseNoEmbedNorm

@dataclass
class GPTBaseAddInitResConfig(GPTBaseConfig):
    add_init_res: bool = True

@dataclass
class GPTBaseAddInitResDetachConfig(GPTBaseConfig):
    add_init_res: bool = True
    detach_init_value: bool = True

@dataclass
class GPTBaseAddInitVConfig(GPTBaseConfig):
    add_init_v: bool = True

@dataclass
class GPTBaseAddInitResVConfig(GPTBaseConfig):
    add_init_res_v: bool = True

@dataclass
class GPTBaseAddInitResVDetachConfig(GPTBaseConfig):
    add_init_res_v: bool = True
    detach_init_value: bool = True

@dataclass
class GPTBaseAddInitQkvConfig(GPTBaseConfig):
    add_init_qkv: bool = True

@dataclass
class GPTBaseVFromX0Config(GPTBaseConfig):
    v_from_x0: bool = True

@dataclass
class GPTBaseVFromV1Config(GPTBaseConfig):
    v_from_v1: bool = True

@dataclass
class GPTBaseVFromValueEmbConfig(GPTBaseConfig):
    v_from_value_emb: bool = True

@dataclass
class GPTBaseAddInitValueEmbConfig(GPTBaseConfig):
    add_init_value_emb: bool = True

@dataclass
class GPTBaseAddInitValueEmbNanogptConfig(GPTBaseConfig):
    add_init_value_emb_nanogpt: bool = True

@dataclass
class GPTBaseAddInitValueEmbNanogptEvery2Config(GPTBaseConfig):
    add_init_value_emb_nanogpt: bool = True
    on_every_two_layers: bool = True

@dataclass
class GPTBaseVFromValueEmbLearnEvery2Config(GPTBaseConfig):
    v_from_value_emb: bool = True
    learn_init_coeffs: bool = True
    on_every_two_layers: bool = True

@dataclass
class GPTBaseVFromX0LearnEvery2Config(GPTBaseConfig):
    v_from_x0: bool = True
    learn_init_coeffs: bool = True
    on_every_two_layers: bool = True

@dataclass
class GPTBaseVFromValueEmbLearnEveryLayerConfig(GPTBaseConfig):
    v_from_value_emb: bool = True
    learn_init_coeffs: bool = True
    on_every_layer: bool = True

@dataclass
class GPTBaseVFromValueEmbLearnSecondHalfConfig(GPTBaseConfig):
    v_from_value_emb: bool = True
    learn_init_coeffs: bool = True
    on_second_half_layers: bool = True

@dataclass
class GPTBaseVFromValueEmbLearnLastTwoThirdsConfig(GPTBaseConfig):
    v_from_value_emb: bool = True
    learn_init_coeffs: bool = True
    on_last_two_thirds_layers: bool = True

@dataclass
class GPTBaseAddInitValueEmbLearnEvery2Config(GPTBaseConfig):
    add_init_value_emb: bool = True
    learn_init_coeffs: bool = True
    on_every_two_layers: bool = True

@dataclass
class GPTBaseAddInitValueEmbLearnEveryLayerConfig(GPTBaseConfig):
    add_init_value_emb: bool = True
    learn_init_coeffs: bool = True
    on_every_layer: bool = True

@dataclass
class GPTBaseVFromV1EveryLayerConfig(GPTBaseConfig):
    v_from_v1: bool = True
    on_every_layer: bool = True

@dataclass
class GPTBaseVFromV1LearnEvery2Config(GPTBaseConfig):
    v_from_v1: bool = True
    learn_init_coeffs: bool = True
    on_every_two_layers: bool = True

@dataclass
class GPTBaseAddInitResVLearnEveryLayerConfig(GPTBaseConfig):
    add_init_res_v: bool = True
    learn_init_coeffs: bool = True
    on_every_layer: bool = True

@dataclass
class GPTBaseAddInitValueEmbNanogptEveryLayerConfig(GPTBaseConfig):
    add_init_value_emb_nanogpt: bool = True
    on_every_layer: bool = True

@dataclass
class GPTBaseVExcludeSelfConfig(GPTBaseConfig):
    v_exclude_self: bool = True

@dataclass
class GPTBaseVFromX0ExcludeSelfConfig(GPTBaseConfig):
    v_from_x0: bool = True
    v_exclude_self: bool = True

# Learnable-coefficient variants: (alpha, beta) per late layer init to (1.0, 0.0).
# At step 0 the model is identical to vanilla; the optimizer learns how much x0 /
# layer-0 v contribution each late layer wants.
@dataclass
class GPTBaseAddInitResLearnConfig(GPTBaseConfig):
    add_init_res: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitVLearnConfig(GPTBaseConfig):
    add_init_v: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitResVLearnConfig(GPTBaseConfig):
    add_init_res_v: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitQkvLearnConfig(GPTBaseConfig):
    add_init_qkv: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitQkvSharedLearnConfig(GPTBaseConfig):
    add_init_qkv_shared: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseVFromX0LearnConfig(GPTBaseConfig):
    v_from_x0: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseVFromV1LearnConfig(GPTBaseConfig):
    v_from_v1: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseVFromValueEmbLearnConfig(GPTBaseConfig):
    v_from_value_emb: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseVFromValueEmbLearnSharedConfig(GPTBaseConfig):
    v_from_value_emb: bool = True
    learn_init_coeffs: bool = True
    value_emb_shared: bool = True

@dataclass
class GPTBaseAddInitValueEmbLearnConfig(GPTBaseConfig):
    add_init_value_emb: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseVFromV1ScalingVecConfig(GPTBaseConfig):
    v_from_v1: bool = True
    learn_init_scaling_vec: bool = True

@dataclass
class GPTBaseVScaleLearnConfig(GPTBaseConfig):
    v_scale_learn: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitProjLearnConfig(GPTBaseConfig):
    add_init_proj: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitPreNormAttnOnlyLearnConfig(GPTBaseConfig):
    add_init_pre_norm_attn_only: bool = True
    learn_init_coeffs: bool = True

@dataclass
class GPTBaseAddInitPreNormMlpOnlyLearnConfig(GPTBaseConfig):
    add_init_pre_norm_mlp_only: bool = True
    learn_init_coeffs: bool = True

# -----------------------------------------------------------------------------
# Standalone variants (each has its own model class in its own file)
# -----------------------------------------------------------------------------
from nanochat.model.gpt_attn_res import GPTAttnResConfig, GPTAttnRes
from nanochat.model.gpt_attn_res_sink import GPTAttnResSinkConfig, GPTAttnResSink
from nanochat.model.gpt_base_attn_res_qkv import GPTBaseAttnResQKVConfig, GPTBaseAttnResQKV
from nanochat.model.gpt_base_scalar_res_qkv_no_embed_norm import GPTBaseScalarResQKVNoEmbedNormConfig, GPTBaseScalarResQKVNoEmbedNorm
from nanochat.model.gpt_base_pooled_qk_embed_no_embed_norm import GPTBasePooledQKEmbedNoEmbedNormConfig, GPTBasePooledQKEmbedNoEmbedNorm
from nanochat.model.gpt_base_head_scaled_embed_no_embed_norm import GPTBaseHeadScaledEmbedNoEmbedNormConfig, GPTBaseHeadScaledEmbedNoEmbedNorm
from nanochat.model.gpt_base_single_qk_embed_no_embed_norm import GPTBaseSingleQKEmbedNoEmbedNormConfig, GPTBaseSingleQKEmbedNoEmbedNorm
from nanochat.model.gpt_base_single_qk_current_no_embed_norm import GPTBaseSingleQKCurrentNoEmbedNormConfig, GPTBaseSingleQKCurrentNoEmbedNorm
from nanochat.model.gpt_base_no_embed_norm_attention_sink import GPTBaseNoEmbedNormAttentionSinkConfig, GPTBaseNoEmbedNormAttentionSink
from nanochat.model.gpt_base_single_qk_no_out_proj_no_embed_norm import GPTBaseSingleQKNoOutProjNoEmbedNormConfig, GPTBaseSingleQKNoOutProjNoEmbedNorm
from nanochat.model.gpt_base_single_qk_value_proj_no_embed_norm import GPTBaseSingleQKValueProjNoEmbedNormConfig, GPTBaseSingleQKValueProjNoEmbedNorm
from nanochat.model.gpt_base_split_embed_shared_out_no_embed_norm import GPTBaseSplitEmbedSharedOutNoEmbedNormConfig, GPTBaseSplitEmbedSharedOutNoEmbedNorm
from nanochat.model.gpt_base_split_embed_head_out_no_embed_norm import GPTBaseSplitEmbedHeadOutNoEmbedNormConfig, GPTBaseSplitEmbedHeadOutNoEmbedNorm

# -----------------------------------------------------------------------------
# Registry: model_type string -> (ConfigClass, ModelClass)
# -----------------------------------------------------------------------------
MODELS = {
    # gpt.py family
    "gpt":              (GPTConfig,             GPT),
    "gpt_nolambda":     (GPTNoLambdaConfig,     GPT),
    # gpt_base.py family
    "gpt_base":                (GPTBaseConfig,             GPTBase),
    "gpt_base_no_embed_norm":  (GPTBaseConfig,             GPTBaseNoEmbedNorm),
    "gpt_base_no_embed_norm_attention_sink": (GPTBaseNoEmbedNormAttentionSinkConfig, GPTBaseNoEmbedNormAttentionSink),
    "gpt_base_pooled_qk_embed_no_embed_norm": (GPTBasePooledQKEmbedNoEmbedNormConfig, GPTBasePooledQKEmbedNoEmbedNorm),
    "gpt_base_head_scaled_embed_no_embed_norm": (GPTBaseHeadScaledEmbedNoEmbedNormConfig, GPTBaseHeadScaledEmbedNoEmbedNorm),
    "gpt_base_single_qk_embed_no_embed_norm": (GPTBaseSingleQKEmbedNoEmbedNormConfig, GPTBaseSingleQKEmbedNoEmbedNorm),
    "gpt_base_single_qk_current_no_embed_norm": (GPTBaseSingleQKCurrentNoEmbedNormConfig, GPTBaseSingleQKCurrentNoEmbedNorm),
    "gpt_base_single_qk_no_out_proj_no_embed_norm": (GPTBaseSingleQKNoOutProjNoEmbedNormConfig, GPTBaseSingleQKNoOutProjNoEmbedNorm),
    "gpt_base_single_qk_value_proj_no_embed_norm": (GPTBaseSingleQKValueProjNoEmbedNormConfig, GPTBaseSingleQKValueProjNoEmbedNorm),
    "gpt_base_split_embed_shared_out_no_embed_norm": (GPTBaseSplitEmbedSharedOutNoEmbedNormConfig, GPTBaseSplitEmbedSharedOutNoEmbedNorm),
    "gpt_base_split_embed_head_out_no_embed_norm": (GPTBaseSplitEmbedHeadOutNoEmbedNormConfig, GPTBaseSplitEmbedHeadOutNoEmbedNorm),
    "gpt_base_add_init_res":         (GPTBaseAddInitResConfig,         GPTBase),
    "gpt_base_add_init_res_detach":  (GPTBaseAddInitResDetachConfig,   GPTBase),
    "gpt_base_add_init_v":            (GPTBaseAddInitVConfig,           GPTBase),
    "gpt_base_add_init_res_v":        (GPTBaseAddInitResVConfig,        GPTBase),
    "gpt_base_add_init_res_v_detach": (GPTBaseAddInitResVDetachConfig,  GPTBase),
    "gpt_base_add_init_qkv":          (GPTBaseAddInitQkvConfig,         GPTBase),
    "gpt_base_v_from_x0":             (GPTBaseVFromX0Config,            GPTBase),
    "gpt_base_v_from_x0_learn":       (GPTBaseVFromX0LearnConfig,       GPTBase),
    "gpt_base_v_from_v1":             (GPTBaseVFromV1Config,            GPTBase),
    "gpt_base_v_from_v1_learn":       (GPTBaseVFromV1LearnConfig,       GPTBase),
    "gpt_base_v_from_value_emb":      (GPTBaseVFromValueEmbConfig,      GPTBase),
    "gpt_base_v_from_value_emb_learn":(GPTBaseVFromValueEmbLearnConfig, GPTBase),
    "gpt_base_v_from_value_emb_learn_shared":(GPTBaseVFromValueEmbLearnSharedConfig, GPTBase),
    "gpt_base_add_init_value_emb":    (GPTBaseAddInitValueEmbConfig,    GPTBase),
    "gpt_base_add_init_value_emb_learn":(GPTBaseAddInitValueEmbLearnConfig, GPTBase),
    "gpt_base_add_init_value_emb_nanogpt":(GPTBaseAddInitValueEmbNanogptConfig, GPTBase),
    "gpt_base_add_init_value_emb_nanogpt_every2":(GPTBaseAddInitValueEmbNanogptEvery2Config, GPTBase),
    "gpt_base_v_from_value_emb_learn_every2":(GPTBaseVFromValueEmbLearnEvery2Config, GPTBase),
    "gpt_base_v_from_x0_learn_every2":(GPTBaseVFromX0LearnEvery2Config, GPTBase),
    "gpt_base_v_from_value_emb_learn_every_layer":(GPTBaseVFromValueEmbLearnEveryLayerConfig, GPTBase),
    "gpt_base_v_from_value_emb_learn_second_half":(GPTBaseVFromValueEmbLearnSecondHalfConfig, GPTBase),
    "gpt_base_v_from_value_emb_learn_last_two_thirds":(GPTBaseVFromValueEmbLearnLastTwoThirdsConfig, GPTBase),
    "gpt_base_add_init_value_emb_learn_every2":(GPTBaseAddInitValueEmbLearnEvery2Config, GPTBase),
    "gpt_base_add_init_value_emb_learn_every_layer":(GPTBaseAddInitValueEmbLearnEveryLayerConfig, GPTBase),
    "gpt_base_v_from_v1_every_layer":(GPTBaseVFromV1EveryLayerConfig, GPTBase),
    "gpt_base_v_from_v1_learn_every2":(GPTBaseVFromV1LearnEvery2Config, GPTBase),
    "gpt_base_add_init_res_v_learn_every_layer":(GPTBaseAddInitResVLearnEveryLayerConfig, GPTBase),
    "gpt_base_add_init_value_emb_nanogpt_every_layer":(GPTBaseAddInitValueEmbNanogptEveryLayerConfig, GPTBase),
    "gpt_base_v_from_v1_scaling_vec": (GPTBaseVFromV1ScalingVecConfig,  GPTBase),
    "gpt_base_v_scale_learn":         (GPTBaseVScaleLearnConfig,        GPTBase),
    "gpt_base_v_exclude_self":        (GPTBaseVExcludeSelfConfig,       GPTBase),
    "gpt_base_v_from_x0_exclude_self": (GPTBaseVFromX0ExcludeSelfConfig, GPTBase),
    # learnable-coefficient variants
    "gpt_base_add_init_res_learn":    (GPTBaseAddInitResLearnConfig,    GPTBase),
    "gpt_base_add_init_v_learn":      (GPTBaseAddInitVLearnConfig,      GPTBase),
    "gpt_base_add_init_res_v_learn":  (GPTBaseAddInitResVLearnConfig,   GPTBase),
    "gpt_base_add_init_qkv_learn":    (GPTBaseAddInitQkvLearnConfig,    GPTBase),
    "gpt_base_add_init_qkv_shared_learn": (GPTBaseAddInitQkvSharedLearnConfig, GPTBase),
    "gpt_base_add_init_proj_learn":   (GPTBaseAddInitProjLearnConfig,   GPTBase),
    "gpt_base_add_init_pre_norm_attn_only_learn": (GPTBaseAddInitPreNormAttnOnlyLearnConfig, GPTBase),
    "gpt_base_add_init_pre_norm_mlp_only_learn":  (GPTBaseAddInitPreNormMlpOnlyLearnConfig,  GPTBase),
    # standalone variants
    "gpt_base_attn_res_qkv": (GPTBaseAttnResQKVConfig, GPTBaseAttnResQKV),
    "gpt_base_scalar_res_qkv_no_embed_norm": (GPTBaseScalarResQKVNoEmbedNormConfig, GPTBaseScalarResQKVNoEmbedNorm),
    "attn_res":      (GPTAttnResConfig,     GPTAttnRes),
    "attn_res_sink": (GPTAttnResSinkConfig, GPTAttnResSink),
}


def register(name, config_cls, model_cls):
    """Register a new model variant (e.g. for tests or experiments)."""
    MODELS[name] = (config_cls, model_cls)


def get_model(name="gpt"):
    """Get (ConfigClass, ModelClass) by name."""
    if name not in MODELS:
        available = ", ".join(sorted(MODELS.keys()))
        raise ValueError(f"Unknown model type '{name}'. Available: {available}")
    return MODELS[name]
