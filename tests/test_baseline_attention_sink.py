"""Baseline sinks: independent heads, equations, gradients, cache and matched budget."""
import copy
from dataclasses import asdict
import json

import pytest
import torch

import nanochat.flash_attention as flash
import nanochat.model.gpt_base as base
import nanochat.model.gpt_base_no_embed_norm as no_norm
from nanochat.engine import KVCache
from nanochat.model.gpt_base_no_embed_norm_attention_sink import (
    GPTBaseNoEmbedNormAttentionSinkConfig as Config,
    GPTBaseNoEmbedNormAttentionSink as Model,
    BaselineSinkAttention,
)
from nanochat.model_registry import get_model


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(flash, 'USE_FA3', False)
    monkeypatch.setattr(base, 'COMPUTE_DTYPE', torch.float32)
    monkeypatch.setattr(no_norm, 'COMPUTE_DTYPE', torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(42)


def make_model(sink=True, targets=(1, 2), open_output=True):
    cfg = Config(n_layer=3, n_head=2, n_kv_head=2, n_embd=16, sequence_len=16,
                 vocab_size=31, window_pattern='L', attention_chunk_size=2,
                 attention_sink=sink, pooled_qk_target_layers=targets)
    with torch.device('meta'):
        model = Model(cfg)
    model.to_empty(device='cpu')
    model.init_weights()
    if open_output:
        with torch.no_grad():
            for b in model.transformer.h:
                b.attn.c_proj.weight.normal_(std=.1)
                b.mlp.c_proj.weight.normal_(std=.03)
    return model


@pytest.mark.parametrize('window', [(-1, 0), (2, 0), (0, 0)])
@pytest.mark.parametrize('training', [False, True])
def test_dense_reference_and_all_parameter_gradients(window, training):
    model = make_model()
    attn = model.transformer.h[1].attn
    attn.window_size = window
    attn.train(training)
    with torch.no_grad():
        attn.sink_logit.copy_(torch.tensor([-.7, 1.3]))
    ref = copy.deepcopy(attn)
    x = torch.randn(2, 7, 16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    cs = model.cos[:, :7], model.sin[:, :7]
    actual, _ = attn(x, None, None, cs, None)
    q = base.norm(base.apply_rotary_emb(ref.c_q(xr).view(2, 7, 2, 8), *cs)).transpose(1, 2) * 1.2
    k = base.norm(base.apply_rotary_emb(ref.c_k(xr).view(2, 7, 2, 8), *cs)).transpose(1, 2) * 1.2
    v = ref.c_v(xr).view(2, 7, 2, 8).transpose(1, 2)
    distance = torch.arange(7)[:, None] - torch.arange(7)[None, :]
    allowed = distance >= 0
    if window[0] >= 0:
        allowed &= distance <= window[0]
    scores = (q @ k.transpose(-1, -2) / 8**.5).masked_fill(~allowed, -torch.inf)
    # Independent logaddexp denominator, without concatenating a synthetic key.
    log_z = torch.logaddexp(scores.logsumexp(-1, keepdim=True), ref.sink_logit.view(1, 2, 1, 1))
    probabilities = (scores - log_z).exp()
    expected = ref.c_proj((probabilities @ v).transpose(1, 2).reshape(2, 7, 16))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
    assert torch.count_nonzero(probabilities.masked_select(~allowed)) == 0
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, xr.grad, atol=4e-6, rtol=5e-5)
    for (name, p), (_, r) in zip(attn.named_parameters(), ref.named_parameters()):
        torch.testing.assert_close(p.grad, r.grad, atol=8e-6, rtol=8e-5, msg=name)
    assert torch.all(attn.sink_logit.grad != 0)


def test_sink_limits_and_independent_head_logits():
    attn = make_model().transformer.h[1].attn
    attn.window_size = (0, 0)
    q = k = torch.zeros(1, 2, 4, 8)
    v = torch.randn_like(q)
    positions = torch.arange(4)
    torch.testing.assert_close(attn._chunk(q, k, v, positions, positions), v / 2)
    with torch.no_grad():
        attn.sink_logit.copy_(torch.tensor([-80., 80.]))
    output = attn._chunk(q, k, v, positions, positions)
    torch.testing.assert_close(output[:, 0], v[:, 0])
    assert torch.isfinite(output).all() and output[:, 1].abs().max() < 1e-30


def test_only_sink_parameters_added_and_baseline_initialization_preserved():
    model = make_model(open_output=False)
    args = {k: v for k, v in asdict(model.config).items() if k in base.GPTBaseConfig.__dataclass_fields__}
    with torch.device('meta'):
        baseline = no_norm.GPTBaseNoEmbedNorm(base.GPTBaseConfig(**args))
    baseline.to_empty(device='cpu')
    torch.manual_seed(100)
    baseline.init_weights()
    torch.manual_seed(100)
    model.init_weights()
    extra = set(model.state_dict()) - set(baseline.state_dict())
    assert extra == {'transformer.h.1.attn.sink_logit', 'transformer.h.2.attn.sink_logit'}
    for name, tensor in baseline.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], tensor, atol=0, rtol=0)
    assert type(model.transformer.h[0].attn) is base.CausalSelfAttention
    assert all(isinstance(model.transformer.h[i].attn, BaselineSinkAttention) for i in (1, 2))
    assert not any('a_scale' in name for name, _ in model.named_parameters())
    opt = model.setup_optimizer()
    grouped = [p for g in opt.param_groups for p in g['params']]
    assert len(grouped) == len(set(map(id, grouped))) == len(list(model.parameters()))
    for i in (1, 2):
        p = model.transformer.h[i].attn.sink_logit
        assert p.shape == (2,) and p.dtype == torch.float32 and p.count_nonzero() == 0
        group = next(g for g in opt.param_groups if any(q is p for q in g['params']))
        assert group['kind'] == 'adamw' and group['lr'] == .001 and group['weight_decay'] == 0
        assert group['betas'] == (.9, .999) and group['eps'] == 1e-10
    # With the flag disabled the new registry model loads baseline state strictly.
    disabled = make_model(sink=False, open_output=False)
    disabled.load_state_dict(baseline.state_dict(), strict=True)
    tokens = torch.randint(31, (2, 7))
    torch.testing.assert_close(disabled(tokens), baseline(tokens), atol=0, rtol=0)
    # Vanishing sinks recover ordinary baseline attention after opening W_o.
    with torch.no_grad():
        for i, b in enumerate(baseline.transformer.h):
            b.attn.c_proj.weight.normal_(std=.1)
            model.transformer.h[i].attn.c_proj.weight.copy_(b.attn.c_proj.weight)
        for i in (1, 2):
            model.transformer.h[i].attn.sink_logit.fill_(-80)
    torch.testing.assert_close(model(tokens), baseline(tokens), atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize('targets', [(1, 2), (1,)])
def test_cache_serialization_and_compiled_gradients(targets):
    model = make_model(targets=targets)
    for b in model.transformer.h:
        b.attn.window_size = (2, 0)
    tokens = torch.randint(31, (2, 9))
    logits = model(tokens)
    model(tokens, tokens.roll(-1, 1)).backward()
    eager = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    torch.compile(model, backend='aot_eager', fullgraph=True)(tokens, tokens.roll(-1, 1)).backward()
    for n, p in model.named_parameters():
        torch.testing.assert_close(p.grad, eager[n], atol=2e-6, rtol=2e-4, msg=n)
    restored = Model(Config(**json.loads(json.dumps(asdict(model.config)))))
    restored.init_weights()
    restored.load_state_dict(model.state_dict(), strict=True)
    for b in restored.transformer.h:
        b.attn.window_size = (2, 0)
    with torch.no_grad():
        torch.testing.assert_close(restored(tokens), logits)
        cache = KVCache(2, 2, 16, 8, 3, 'cpu', torch.float32)
        outputs = [model(tokens[:, :3], kv_cache=cache), model(tokens[:, 3:7], kv_cache=cache),
                   model(tokens[:, 7:8], kv_cache=cache), model(tokens[:, 8:], kv_cache=cache)]
        assert cache.get_pos() == 9
        torch.testing.assert_close(torch.cat(outputs, 1), logits, atol=2e-6, rtol=2e-4)


def test_d24_targets_parameters_and_baseline_flop_budget():
    args = dict(n_layer=24, n_head=12, n_kv_head=12, n_embd=1536,
                sequence_len=2048, vocab_size=32768, window_pattern='SSSL')
    with torch.device('meta'):
        baseline = no_norm.GPTBaseNoEmbedNorm(base.GPTBaseConfig(**args))
        sink = Model(Config(**args, attention_sink=True))
    assert get_model('gpt_base_no_embed_norm_attention_sink') == (Config, Model)
    assert sink.config.pooled_qk_target_layers == (3, 7, 11, 15, 19, 23)
    assert sink.estimate_flops() == baseline.estimate_flops()
    counts, original = sink.num_scaling_params(), baseline.num_scaling_params()
    assert counts['total'] == original['total'] + 72
    assert counts['scalars'] == 72 and counts['transformer_matrices'] == original['transformer_matrices']
    assert round(3.91e19 / (sink.estimate_flops() * 1048576)) == 7809


@pytest.mark.parametrize('kwargs', [dict(attention_sink=1), dict(add_init_v=True), dict(n_kv_head=1),
    dict(pooled_qk_target_layers=[]), dict(pooled_qk_target_layers=[3, 3]),
    dict(pooled_qk_target_layers=[0]), dict(pooled_qk_target_layers=[100]),
    dict(attention_chunk_size=0), dict(window_pattern='X')])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
