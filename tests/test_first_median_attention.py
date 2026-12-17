"""Independent reference for visible-key medians and first-key masking."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

from scripts.inspect.self_attention_mass.collect_first_median import first_median, reuse_tokens, validate_model_config, attention_metadata
from scripts.inspect.raw_activation_norms.common import write_json, tree_hashes, sha256


@pytest.mark.parametrize('window', [-1, 0, 2, 4])
@pytest.mark.parametrize('offset', [0, 3])
def test_first_median_matches_dense_probabilities(window, offset):
    torch.manual_seed(42)
    q = torch.arange(offset, offset + 7)
    k = torch.arange(offset + 7)
    allowed = (q[:, None] >= k)
    if window >= 0:
        allowed &= q[:, None] - k <= window
    scores = torch.randn(2, 3, len(q), len(k), dtype=torch.float64)
    # Include ties as well as odd/even visible-key counts.
    scores[0, 0] = 0
    probabilities = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    expected = np.zeros((2, 3, len(q), 2))
    expected[..., 0] = probabilities[..., 0].numpy()
    for i in range(len(q)):
        expected[:, :, i, 1] = np.median(probabilities[:, :, i, allowed[i]].numpy(), axis=-1)
    actual = first_median(scores, allowed, k)
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-14)
    lse = torch.logsumexp(scores.masked_fill(~allowed, -torch.inf), -1)
    torch.testing.assert_close(first_median(scores, allowed, k, lse), actual)


def test_absent_first_key_is_zero_and_even_median_is_probability_midpoint():
    scores = torch.tensor([[[[0., 2.]]]])
    actual = first_median(scores, torch.ones(1, 2, dtype=torch.bool), torch.tensor([5, 6]))
    assert actual[0, 0, 0, 0] == 0
    assert actual[0, 0, 0, 1].item() == pytest.approx(.5)


def test_baseline_allowed_but_sink_and_bov_flags_rejected():
    cfg = dict(n_layer=24, window_pattern='SSSL', n_head=12, n_kv_head=12, sequence_len=2048)
    validate_model_config('gpt_base_no_embed_norm', cfg)
    for flag in ('attention_sink', 'add_init_v'):
        with pytest.raises(AssertionError):
            validate_model_config('gpt_base_no_embed_norm', dict(cfg, **{flag: True}))
    validate_model_config('gpt_base_single_qk_embed_no_embed_norm', dict(cfg,
        pooled_qk_target_layers=[3, 7, 11, 15, 19, 23], norm_value_input=True))


def test_full_context_window_can_be_finite_or_unbounded_independent_of_heads():
    blocks = [SimpleNamespace(attn=SimpleNamespace(n_head=h, window_size=(w, 0)))
              for h, w in [(12, 512), (12, 2048), (1, 2048), (12, -1)]]
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=2048), transformer=SimpleNamespace(h=blocks))
    assert attention_metadata(model) == [dict(layer=i, heads=h, window=w)
        for i, (h, w) in enumerate([(12, 'S'), (12, 'L'), (1, 'L'), (12, 'L')])]


@pytest.mark.parametrize('mismatch', [None, 'validation.parquet', 'runtime_base/tokenizer/tokenizer.pkl',
                                      'token_ids.u32', 'config.json'])
def test_token_reuse_requires_identical_verified_inputs(tmp_path, mismatch):
    parent, run = tmp_path / 'parent', tmp_path / 'new'
    for root in (parent, run):
        inputs = root / 'inputs'
        (inputs / 'runtime_base/tokenizer').mkdir(parents=True)
        (inputs / 'runtime_base/tokenizer/tokenizer.pkl').write_bytes(b'tokenizer')
        (inputs / 'validation.parquet').write_bytes(b'corpus')
        write_json(inputs / 'config.json', dict(sequence_length=2048, token_policy='same'))
    inputs = parent / 'inputs'
    (inputs / 'token_ids.u32').write_bytes(b'\0' * 8)
    write_json(inputs / 'tokenization.json', dict(tokens=2))
    for name in ('document_offsets.npy', 'token_frequencies.npy'):
        (inputs / name).write_bytes(b'array')
    write_json(parent / 'manifest.json', dict(inputs_hashes=tree_hashes(inputs)))
    if mismatch:
        target = (parent if mismatch == 'token_ids.u32' else run) / 'inputs' / mismatch
        if mismatch == 'config.json':
            write_json(target, dict(sequence_length=1024, token_policy='same'))
        else:
            target.write_bytes(b'changed')
        with pytest.raises(AssertionError):
            reuse_tokens(parent, run)
    else:
        provenance = reuse_tokens(parent, run)
        assert provenance['token_ids_sha256'] == sha256(run / 'inputs/token_ids.u32')
