"""Single-GPU BF16/FA3 correctness smoke test, not a production training pilot.

Run after allocation: NANOCHAT_DTYPE=bfloat16 python -m
scripts.preflight_mandatory_loop --output <new-report.json>.
No real training data or production checkpoint is read or written.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import traceback

import torch

import nanochat.flash_attention as attention
import nanochat.model.gpt_base as base
from nanochat.engine import KVCache
from scripts.preflight_weighted_loop_ab import compare_tensors
from scripts.train_mandatory_loop import MandatoryLoop, MandatoryLoopConfig


def run():
    assert torch.cuda.is_available(), "CUDA required"
    assert attention.USE_FA3, "Target stack must use FA3"
    assert base.COMPUTE_DTYPE == torch.bfloat16, "Set NANOCHAT_DTYPE=bfloat16"
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    cfg = MandatoryLoopConfig(n_layer=6, n_embd=128, n_head=2, n_kv_head=2,
        sequence_len=512, vocab_size=64, num_loops=4, select_k=4,
        mandatory_layers=(1, 4), window_pattern="SSSL")
    net = MandatoryLoop(cfg).cuda(); net.init_weights()
    with torch.no_grad():
        # Nonzero transforms expose gradients; separated biases keep support stable
        # when comparing compiled versus eager BF16 rounding, not router quality.
        for block in net.transformer.h:
            block.attn.c_proj.weight.normal_(std=.01)
            block.mlp.c_proj.weight.normal_(std=.01)
        net.selector_bias.copy_(torch.arange(6, device="cuda").float()[None, :] * .2)
    compiled = deepcopy(net)
    for block in compiled.transformer.h: block.compile(dynamic=False)
    tokens = torch.randint(64, (4, 160), device="cuda"); targets = tokens.roll(-1, 1)
    outputs, grads, losses = [], [], []
    for model in (net, compiled):
        ce, aux, stats = model.training_loss(tokens, targets, return_stats=True)
        assert aux.item() == 0
        assert torch.equal(stats["selected_counts"][:, [0, 3]], torch.full((4, 2), 640., device="cuda"))
        assert torch.equal(stats["gate_mass"][:, [0, 3]], torch.full((4, 2), 640., device="cuda"))
        ce.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert (model.selector_weight.grad[[0, 3]] == 0).all()
        assert model.selector_weight.grad.abs().sum() > 0
        grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters()})
        losses.append(ce.item())
        model.zero_grad(set_to_none=True); model.eval()
        with torch.no_grad(): outputs.append(model(tokens))
    # Same predeclared BF16 numerical thresholds as the earlier A/B GPU gate.
    forward = compare_tensors({"logits": outputs[1]}, {"logits": outputs[0]}, .03, .08)
    backward = compare_tensors(grads[1], grads[0], .04, .12)
    assert forward["passed"] and backward["passed"], (forward, backward)
    with torch.no_grad():
        prefix = compiled(tokens[:, :140])
        causal = compare_tensors({"prefix": prefix}, {"prefix": outputs[1][:, :140]}, .03, .08)
        assert causal["passed"], causal
        # Cached inference uses eager FA3, as in the existing generation path.
        cache = KVCache(batch_size=4, num_heads=2, seq_len=512, head_dim=64,
                        num_layers=net.cache_layers, device="cuda", dtype=torch.bfloat16)
        cached = torch.cat([net(tokens[:, :140], kv_cache=cache),
                            net(tokens[:, 140:141], kv_cache=cache),
                            net(tokens[:, 141:], kv_cache=cache)], 1)
        decoding = compare_tensors({"logits": cached}, {"logits": outputs[0]}, .03, .08)
        assert decoding["passed"] and cache.get_pos() == 160, decoding
    return dict(state="passed", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        ce_eager=losses[0], ce_compiled=losses[1], compiled_forward=forward,
        compiled_gradients=backward, causal_prefix=causal, eager_cached_decode=decoding,
        scope="Tiny single-GPU smoke only; D24 two-worker optimizer/data/resume pilot still required")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True)
    args = parser.parse_args(); output = Path(args.output)
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = run()
    except Exception:
        output.write_text(json.dumps(dict(state="failed", traceback=traceback.format_exc()), indent=2) + "\n")
        raise
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
