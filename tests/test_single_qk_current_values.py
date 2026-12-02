"""Current-state value control: independent math, matched budget and cache."""
import copy
from dataclasses import asdict

import pytest
import torch

import nanochat.flash_attention as flash
import nanochat.model.gpt_base as base
import nanochat.model.gpt_base_no_embed_norm as no_norm
from nanochat.engine import KVCache
from nanochat.model.gpt_base_single_qk_current_no_embed_norm import (
    GPTBaseSingleQKCurrentNoEmbedNormConfig as Config,
    GPTBaseSingleQKCurrentNoEmbedNorm as Model,
    SingleQKCurrentAttention,
)
from nanochat.model.gpt_base_single_qk_embed_no_embed_norm import (
    GPTBaseSingleQKEmbedNoEmbedNormConfig as EmbConfig,
    GPTBaseSingleQKEmbedNoEmbedNorm as EmbModel,
)
from nanochat.model_registry import get_model

TARGETS = [3, 7, 11, 15, 19, 23]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(flash, "USE_FA3", False)
    monkeypatch.setattr(base, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(no_norm, "COMPUTE_DTYPE", torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(42)


def options():
    return dict(n_layer=24, n_embd=16, n_head=2, n_kv_head=2,
                sequence_len=16, vocab_size=31, window_pattern="SSSL",
                pooled_qk_target_layers=TARGETS, attention_chunk_size=2)


@pytest.mark.parametrize("window", [(-1, 0), (2, 0)])
def test_current_values_dense_reference_and_gradients(window):
    model = Model(Config(**options()))
    model.init_weights()
    attn = model.transformer.h[-1].attn
    attn.window_size = window
    with torch.no_grad():
        attn.c_proj.weight.normal_(std=.1)
        attn.a_scale.fill_(-.7)
    ref = copy.deepcopy(attn)
    x = torch.randn(2, 7, 16, requires_grad=True)
    emb = torch.randn_like(x, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    cs = model.cos[:, :7], model.sin[:, :7]
    actual, _ = attn(x, emb, None, cs, None)
    q = base.norm(base.apply_rotary_emb(ref.c_q(xr).unsqueeze(2), *cs)).squeeze(2) * 1.2
    k = base.norm(base.apply_rotary_emb(ref.c_k(xr).unsqueeze(2), *cs)).squeeze(2) * 1.2
    distance = torch.arange(7)[:, None] - torch.arange(7)[None, :]
    allowed = distance >= 0
    if window[0] >= 0:
        allowed &= distance <= window[0]
    probabilities = ((q @ k.transpose(-1, -2)) / 8**.5).masked_fill(~allowed, -torch.inf).softmax(-1)
    expected = ref.c_proj(probabilities @ xr) * ref.a_scale
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    assert emb.grad is None  # No separate Emb value path, even with chunk recomputation.
    torch.testing.assert_close(x.grad, xr.grad, atol=3e-6, rtol=3e-5)
    for p, pr in zip(attn.parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, pr.grad, atol=4e-6, rtol=4e-5)


def test_matched_initialization_registry_and_budget():
    assert get_model("gpt_base_single_qk_current_no_embed_norm") == (Config, Model)
    torch.manual_seed(42)
    current = Model(Config(**options()))
    current.init_weights()
    torch.manual_seed(42)
    emb = EmbModel(EmbConfig(**options(), norm_value_input=True))
    emb.init_weights()
    for name, value in current.state_dict().items():
        torch.testing.assert_close(value, emb.state_dict()[name], atol=0, rtol=0)
    large = options() | dict(n_embd=1536, n_head=12, n_kv_head=12,
                             sequence_len=2048, vocab_size=32768)
    with torch.device("meta"):
        current = Model(Config(**large))
        emb = EmbModel(EmbConfig(**large, norm_value_input=True))
    assert current.num_scaling_params() == emb.num_scaling_params()
    assert current.estimate_flops() == emb.estimate_flops() == 4430794752
    assert current.estimate_forward_flops() == emb.estimate_forward_flops() == 1476928512
    assert round(3.91e19 / (current.estimate_flops() * 1048576)) == 8416
    for i, block in enumerate(current.transformer.h):
        assert isinstance(block.attn, SingleQKCurrentAttention) == (i in TARGETS)
        assert hasattr(block.attn, "c_v") == (i not in TARGETS)


def test_pre_norm_values_cache_and_checkpoint():
    model = Model(Config(**options()))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
    model.eval()
    tokens = torch.randint(31, (2, 9))
    inputs, values, handles = {}, {}, []
    for i in TARGETS:
        handles.append(model.transformer.h[i].register_forward_pre_hook(
            lambda m, args, i=i: inputs.__setitem__(i, args[0].detach())))
        handles.append(model.transformer.h[i].attn.register_forward_pre_hook(
            lambda m, args, i=i: values.__setitem__(i, args[0].detach())))
    with torch.no_grad():
        full = model(tokens)
    for h in handles:
        h.remove()
    for i in TARGETS:
        torch.testing.assert_close(values[i], base.norm(inputs[i]), atol=0, rtol=0)
    assert not torch.allclose(values[23], base.norm(model.transformer.wte(tokens)))
    cache = KVCache(2, 2, 16, 8, 24, "cpu", torch.float32)
    with torch.no_grad():
        cached = torch.cat([model(tokens[:, :4], kv_cache=cache),
                            model(tokens[:, 4:8], kv_cache=cache),
                            model(tokens[:, 8:], kv_cache=cache)], 1)
        assert cache.get_pos() == 9
        torch.testing.assert_close(cached, full, atol=2e-6, rtol=2e-4)
        for i in TARGETS:
            _, cached_values = cache.get_layer_cache(i)
            torch.testing.assert_close(cached_values[:, :9].reshape(2, 9, 16),
                                       values[i], atol=2e-6, rtol=2e-4)
        restored = Model(Config(**asdict(model.config)))
        restored.init_weights()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(tokens), full, atol=0, rtol=0)


def test_reject_embedding_normalization_flag():
    with pytest.raises(ValueError, match="Current-state values"):
        Config(norm_value_input=True)
