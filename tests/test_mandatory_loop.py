"""Numerical/behavioral contracts; target CUDA/FA3 production preflight is separate."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import nanochat.flash_attention as attention
import nanochat.model.gpt_base as base
from scripts.train_mandatory_loop import MandatoryLoop, MandatoryLoopConfig
from scripts.train_weighted_loop_ab import WeightedLoop, WeightedLoopConfig, weighted_topk


def tiny_config(**changes):
    fields = dict(sequence_len=16, vocab_size=17, n_layer=6, n_embd=16,
                  n_head=2, n_kv_head=1, num_loops=4, select_k=4,
                  window_pattern="L", mandatory_layers=(1, 4))
    fields.update(changes)
    return MandatoryLoopConfig(**fields)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(attention, "USE_FA3", False)
    monkeypatch.setattr(base, "COMPUTE_DTYPE", torch.float32)
    torch.manual_seed(42)
    net = MandatoryLoop(tiny_config()); net.init_weights()
    with torch.no_grad():
        for block in net.transformer.h:
            block.attn.c_proj.weight.normal_(std=.07)
            block.mlp.c_proj.weight.normal_(std=.07)
    return net


def test_production_support_anchor_invariance_and_ties():
    with torch.device("meta"):
        net = MandatoryLoop(MandatoryLoopConfig())
    scores = torch.zeros(2, 3, 24, requires_grad=True)
    gates = net.gates_from_scores(scores)
    anchors = [0, 7, 12, 19]
    optional_selected = [1, 2, 3, 4, 5, 6, 8, 9]
    assert torch.equal(gates[..., anchors], torch.ones(2, 3, 4))
    assert torch.equal(gates[..., optional_selected], torch.ones(2, 3, 8))
    assert ((gates > 0).sum(-1) == 12).all()
    torch.testing.assert_close(gates.sum(-1), torch.full((2, 3), 12.))
    altered = scores.detach().clone(); altered[..., anchors] = 1000
    assert torch.equal(net.gates_from_scores(altered), gates)
    altered[..., anchors] = -1000
    assert torch.equal(net.gates_from_scores(altered), gates)
    assert [net.window_sizes[i][0] == net.config.sequence_len for i in anchors] == [False, True, False, True]


def test_gates_manual_reference_and_finite_difference(model):
    scores = torch.tensor([9., -.8, .1, -9., .4, .9], requires_grad=True)
    gates = model.gates_from_scores(scores)
    weights = 2 * torch.tensor([.4, .9]).softmax(0)
    expected = torch.tensor([1., 0., 0., 1., weights[0], weights[1]])
    torch.testing.assert_close(gates, expected)
    reward = torch.arange(6).sin()
    (gates * reward).sum().backward()
    assert torch.equal(scores.grad[:4], torch.zeros(4))
    assert (scores.grad[4:].abs() > 0).all()
    for j in range(6):
        delta = torch.zeros(6); delta[j] = 1e-3
        numerical = ((model.gates_from_scores(scores.detach() + delta) -
                      model.gates_from_scores(scores.detach() - delta)) * reward).sum() / 2e-3
        torch.testing.assert_close(scores.grad[j], numerical, atol=1e-4, rtol=2e-3)


def test_actual_block_order_manual_forward_and_diagnostics(model):
    tokens = torch.randint(17, (4, 6)); targets = tokens.roll(-1, 1)
    calls = []
    handles = [b.register_forward_pre_hook(lambda module, args, i=i: calls.append(i))
               for i, b in enumerate(model.transformer.h)]
    ce, aux, stats = model.training_loss(tokens, targets, return_stats=True)
    for handle in handles: handle.remove()
    assert calls == list(range(6)) * 4  # all candidates execute, not just selected ones
    assert aux.item() == 0
    torch.testing.assert_close(stats["selected_counts"][:, [0, 3]], torch.full((4, 2), 24.))
    torch.testing.assert_close(stats["gate_mass"][:, [0, 3]], torch.full((4, 2), 24.))
    torch.testing.assert_close(stats["selected_counts"].sum(-1), torch.full((4,), 96.))
    torch.testing.assert_close(stats["gate_mass"].sum(-1), torch.full((4,), 96.))
    # Independent small-model reference: manually choose optional support and combine residuals.
    with torch.no_grad():
        x = model._prepare_embeddings(model.transformer.wte(tokens))
        cos_sin = model.cos[:, :6], model.sin[:, :6]
        for loop in range(4):
            scores = model.selection_scores(x, loop)
            optional = scores[..., [1, 2, 4, 5]]
            picked = optional.argsort(dim=-1, descending=True, stable=True)[..., :2]
            values = 2 * optional.gather(-1, picked).softmax(-1)
            weights = torch.zeros_like(optional).scatter(-1, picked, values)
            gates = torch.ones_like(scores); gates[..., [1, 2, 4, 5]] = weights
            for j, block in enumerate(model.transformer.h):
                candidate = block(x, cos_sin, None, cache_layer_idx=loop * 6 + j)
                x = x + gates[..., j:j+1] * (candidate - x)
        logits = model.lm_head(base.norm(x))[..., :17].float()
        logits = 15 * torch.tanh(logits / 15)
        reference = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    torch.testing.assert_close(ce, reference, atol=0, rtol=0)
    ce.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert (model.selector_weight.grad[[0, 3]] == 0).all()
    assert model.selector_weight.grad.abs().sum() > 0
    torch.testing.assert_close(model(tokens, targets), ce.detach(), atol=0, rtol=0)


def test_causal_prefix_and_cached_decode(model):
    from nanochat.engine import KVCache
    model.eval(); tokens = torch.randint(17, (2, 8))
    cache = KVCache(batch_size=2, num_heads=1, seq_len=16, head_dim=8,
                    num_layers=model.cache_layers, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        full = model(tokens)
        torch.testing.assert_close(model(tokens[:, :4]), full[:, :4], atol=3e-7, rtol=3e-5)
        cached = torch.cat([model(tokens[:, :4], kv_cache=cache),
                            model(tokens[:, 4:5], kv_cache=cache),
                            model(tokens[:, 5:], kv_cache=cache)], 1)
    torch.testing.assert_close(cached, full, atol=3e-7, rtol=3e-5)
    assert cache.get_pos() == 8


def test_recomputation_gradients_and_restored_state(model):
    checked = deepcopy(model); checked.config.checkpoint_blocks = True
    tokens = torch.randint(17, (4, 6)); targets = tokens.roll(-1, 1)
    for net in (model, checked): net.training_loss(tokens, targets)[0].backward()
    for (name, p), (_, q) in zip(model.named_parameters(), checked.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0, msg=name)
    # State restoration here is model-only; not a production optimizer/resume claim.
    restored = MandatoryLoop(tiny_config()); restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(tokens), model(tokens), atol=0, rtol=0)


def test_a_hook_backward_parity_initialization_and_model_flops(monkeypatch):
    monkeypatch.setattr(attention, "USE_FA3", False)
    monkeypatch.setattr(base, "COMPUTE_DTYPE", torch.float32)
    cfg = tiny_config()
    a_cfg = WeightedLoopConfig(**{k: v for k, v in vars(cfg).items() if k != "mandatory_layers"})
    torch.manual_seed(42); a = WeightedLoop(a_cfg); a.init_weights()
    torch.manual_seed(42); c = MandatoryLoop(cfg); c.init_weights()
    for name, tensor in a.state_dict().items():
        torch.testing.assert_close(tensor, c.state_dict()[name], atol=0, rtol=0)
    assert a.estimate_flops() == c.estimate_flops()
    scores = torch.randn(2, 6, requires_grad=True)
    torch.testing.assert_close(a.gates_from_scores(scores), weighted_topk(scores, 4), atol=0, rtol=0)


@pytest.mark.parametrize("changes", [
    {"mandatory_layers": ()}, {"mandatory_layers": (1, 1)},
    {"mandatory_layers": (4, 1)}, {"mandatory_layers": (0, 3)},
    {"mandatory_layers": (1, 7)}, {"mandatory_layers": (1, 2.5)},
    {"mandatory_layers": (True, 4)}, {"select_k": 2}, {"select_k": 3},
    {"balance_alpha": .01},
])
def test_bad_model_configs(changes):
    with pytest.raises(ValueError): tiny_config(**changes)


def test_frozen_recipe_and_json_roundtrip():
    root = Path(__file__).resolve().parents[1]
    recipe = json.loads((root / "configs/mandatory12/learned.json").read_text())
    MandatoryLoop.validate_training_config(recipe)
    cfg = MandatoryLoopConfig(**recipe["model"])
    assert cfg.mandatory_layers == (1, 8, 13, 20)
    reference = json.loads((root / "configs/weighted12/a.json").read_text())
    stripped = deepcopy(recipe); stripped["model"].pop("mandatory_layers")
    assert stripped == reference
    for key, value in [("mandatory_layers", [1, 7, 13, 19]), ("balance_alpha", .01), ("select_k", 16)]:
        changed = deepcopy(recipe); changed["model"][key] = value
        with pytest.raises(ValueError): MandatoryLoop.validate_training_config(changed)
    changed = deepcopy(recipe); changed["world_size"] = 1
    with pytest.raises(ValueError): MandatoryLoop.validate_training_config(changed)
