"""Exercise the real shell recipes and CPU resolver without training data or GPUs."""

import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest
import tiktoken


@pytest.mark.parametrize("study,recipe,depth,steps,params,microbatch", [
    ("d24_f3p91e19", "gpt_base_no_embed_norm", 24, 7809, 780140544, 4),
    ("d28_f8p97717e20", "gpt_base_no_embed_norm", 28, 116232, 1196425216, 4),
    ("d28_f8p97717e20", "single_qk_norm_input_l_only_7_attention_sink", 28, 125215, 1132199950, 2),
])
def test_recipe(tmp_path, study, recipe, depth, steps, params, microbatch):
    # Resolution only reads vocabulary size and file metadata.
    tok = tmp_path / "tokenizer"
    tok.mkdir()
    enc = tiktoken.Encoding(name="test", pat_str=".", mergeable_ranks={bytes([i]): i for i in range(256)},
                            special_tokens={"<|bos|>": 32767})
    (tok / "tokenizer.pkl").write_bytes(pickle.dumps(enc))
    (tok / "token_bytes.pt").touch()
    data = tmp_path / "base_data_climbmix"
    data.mkdir()
    for index in (0, 6542):
        (data / f"shard_{index:05d}.parquet").touch()

    script = Path(__file__).resolve().parents[1] / "runs/bov" / study / f"{recipe}.sh"
    manifest = tmp_path / "manifest.json"
    subprocess.run([str(script), "--dry-run", "--manifest", str(manifest), "--source-commit", "test",
                    "--base-dir", str(tmp_path), "--gpu-count", "2"], cwd=tmp_path, check=True,
                   env=dict(os.environ, PYTHON=sys.executable, CUDA_VISIBLE_DEVICES=""))
    m = json.loads(manifest.read_text())
    cfg, cmd = m["model_config"], m["command"]
    assert cfg["n_layer"] == depth and cfg["window_pattern"] == "SSSL"
    assert cfg["n_embd"] == depth * 64 and cfg["n_head"] == cfg["n_kv_head"] == depth // 2
    assert cfg["sequence_len"] == 2048 and m["global_batch_tokens"] == 1048576
    assert m["device_batch_size"] == microbatch and m["parameter_counts"]["total"] == params
    assert m["target_flops"] == (8.97717e20 if depth == 28 else 3.91e19)
    if depth == 28:
        assert m["checkpoint_mode"] == "exact" and "session_hours" not in m
        assert not any(arg.startswith(("--session-hours", "--pause-at-step")) for arg in cmd)
        assert {"--save-every=1000", "--keep-last=2", "--milestone-every=10000",
                "--checkpoint-mode=exact"} <= set(cmd)
    else:
        assert m["checkpoint_mode"] == "legacy"
    assert m["expected_steps"] == steps and m["expected_tokens"] == steps * 1048576
    assert Path(m["training_log"]).parent == tmp_path / f"arch_d{depth}"
    assert not Path(m["training_log"]).exists() and not Path(m["checkpoint_dir"]).exists()
    if recipe == "gpt_base_no_embed_norm":
        assert "--model-type=gpt_base_no_embed_norm" in cmd and m["all_boolean_flags_false"]
        assert "--target-layers" not in cmd
    else:
        targets = list(range(3, depth, 4))
        assert "--model-type=gpt_base_single_qk_embed_no_embed_norm" in cmd
        assert cfg["attention_sink"] and cfg["norm_value_input"] and not cfg["sum_head_attention"]
        assert cfg["pooled_qk_target_layers"] == targets
        assert "--norm-value-input" in cmd and "--attention-sink" in cmd
        assert cmd[cmd.index("--target-layers") + 1:] == list(map(str, targets))
