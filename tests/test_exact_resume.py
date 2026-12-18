"""Synthetic restart tests. Set NANOCHAT_TEST_GPUS to two idle GPU indices for the 100-step test."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import runpy
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken
import torch

from nanochat import resume
from nanochat.checkpoint_manager import capture_rng, restore_rng
from nanochat.dataloader import snapshot_loader, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.tokenizer import RustBPETokenizer


def prepare_data(root):
    tok = root / "tokenizer"
    tok.mkdir()
    enc = tiktoken.Encoding(name="test", pat_str=".", mergeable_ranks={bytes([i]): i for i in range(256)},
                            special_tokens={"<|bos|>": 256})
    (tok / "tokenizer.pkl").write_bytes(pickle.dumps(enc))
    torch.save(torch.tensor([1] * 256 + [0]), tok / "token_bytes.pt")
    data = root / "base_data_climbmix"
    data.mkdir()
    for k in range(3):
        texts = [f"{k}-{i}" + "x" * (i % 19) for i in range(1053)]
        pq.write_table(pa.table({"text": texts}), data / f"{k}.parquet", row_group_size=259)
    return RustBPETokenizer(enc, "<|bos|>")


@pytest.mark.parametrize("rank", (0, 1))
def test_loader_crosses_shards_and_epochs(tmp_path, monkeypatch, rank):
    tok = prepare_data(tmp_path)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setattr("nanochat.dataset.DATA_DIR", str(tmp_path / "base_data_climbmix"))
    monkeypatch.setattr("nanochat.dataloader.get_dist_info", lambda: (True, rank, rank, 2))

    def loader(state=None, exact=True):
        return tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok, 4, 64, "train", device="cpu", tokenizer_batch_size=83, buffer_size=27,
            resume_state_dict=state, exact=exact)

    original, legacy = loader(), loader(exact=False)
    restored = None
    cursors = set()
    for i in range(175):
        x, y, state = next(original)
        cursors.add((state["pq_idx"], state["epoch"]))
        u, v, _ = next(legacy)
        assert torch.equal(x, u) and torch.equal(y, v)
        if restored is not None:
            u, v, other = next(restored)
            assert torch.equal(x, u) and torch.equal(y, v)
            assert other == state
        if i % 7 == 0:
            saved = snapshot_loader(state, x, y)
            restored = loader(saved)
            assert torch.equal(x, saved["x"]) and torch.equal(y, saved["y"])
    assert {(0, 1), (1, 1), (0, 2)} <= cursors


def test_rng():
    device = torch.device("cpu")
    state = capture_rng(device)
    def draws():
        return random.random(), np.random.randn(), torch.rand(3).tolist()
    first = draws()
    restore_rng(state, device)
    assert first == draws()
    restore_rng(state, device)


def test_commit_fallback_and_retention(tmp_path):
    def save(step):
        for name in resume.filenames(step, 2):
            (tmp_path / name).write_bytes(b"test")
        resume.commit(tmp_path, step, 2, "test", False, 2, 10)
    for step in (1, 10, 11, 12):
        save(step)
    assert resume.steps(tmp_path) == [12, 11, 10]
    assert not list(tmp_path.glob("*_000001*"))
    (tmp_path / "model_000013.pt").touch()
    assert resume.latest_checkpoint(tmp_path, 2, "test")["step"] == 12
    (tmp_path / "resume_000012_rank1.pt").unlink()
    (tmp_path / "optim_000011_rank0.pt").write_bytes(b"oops")
    with pytest.warns(UserWarning):
        assert resume.latest_checkpoint(tmp_path, 2, "test")["step"] == 10
    with pytest.raises(ValueError):
        resume.verify_checkpoint(tmp_path, 10, 1, "test")
    with pytest.raises(ValueError):
        resume.verify_checkpoint(tmp_path, 10, 2, "different")


def fingerprint(value):
    # Exact tensor bytes, including BF16, and scalar optimizer settings.
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x):
                visit(key)
                visit(x[key])
        elif isinstance(x, (list, tuple)):
            for elem in x:
                visit(elem)
        else:
            h.update(repr(x).encode() + b"\0")
    visit(value)
    return h.hexdigest()


def instrument_trainer():
    """Observe the actual trainer in a fresh process. Perturb all four RNG streams every batch."""
    from nanochat.model.gpt_base_no_embed_norm import GPTBaseNoEmbedNorm
    from torch.optim.optimizer import register_optimizer_step_post_hook
    rank = int(os.environ.get("RANK", 0))
    trace = Path(os.environ["RESUME_TEST_TRACE"] + f".{rank}")
    events = []
    def forward(model, args, out):
        if isinstance(model, GPTBaseNoEmbedNorm) and model.training:
            device = args[0].device
            draws = (random.random(), np.random.randn(), torch.rand(2), torch.rand(2, device=device))
            events.append((fingerprint(args[:2]), fingerprint(draws), fingerprint(out)))
    def update(opt, args, kwargs):
        weights = [p for group in opt.param_groups for p in group["params"]]
        with trace.open("a") as f:
            print(json.dumps(dict(batches=events, lr=[g["lr"] for g in opt.param_groups],
                                  weights=fingerprint(weights), optimizer=fingerprint(opt.state_dict()))), file=f)
        events.clear()
    torch.nn.modules.module.register_module_forward_hook(forward)
    register_optimizer_step_post_hook(update)
    runpy.run_module("scripts.base_train", run_name="__main__")


@pytest.mark.parametrize("sink", [False, True])
def test_process_restart(tmp_path, sink):
    prepare_data(tmp_path)
    gpus = os.environ.get("NANOCHAT_TEST_GPUS", "")
    world = 2 if gpus else 1
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES=gpus,
               TORCH_COMPILE_DISABLE="1", PYTHONPATH=str(root), OMP_NUM_THREADS="1",
               NANOCHAT_DTYPE="bfloat16" if gpus else "float32", HF_HUB_OFFLINE="1")
    for k in ("NANOCHAT_RUN_ID", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    count, first, second = (100, 30, 70) if gpus else (8, 2, 5)
    model = "gpt_base_single_qk_embed_no_embed_norm" if sink else "gpt_base_no_embed_norm"
    cmd = [sys.executable]
    if gpus:
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(Path(__file__).resolve()), "--model-type", model, "--depth=28", "--aspect-ratio=4",
            "--head-dim=8", "--max-seq-len=16", "--device-batch-size=2", "--total-batch-size=128",
            "--eval-tokens=128", f"--num-iterations={count}", "--warmup-steps=2",
            "--checkpoint-mode=exact", "--sample-every=-1", "--core-metric-every=-1",
            f"--eval-every={first}", "--save-every=-1"]
    if sink:
        cmd += ["--norm-value-input", "--attention-sink", "--target-layers", *map(str, range(3, 28, 4))]
    for tag, start, stop in [("full", -1, -1), ("split", -1, first),
                             ("split", first, second), ("split", second, -1)]:
        env["RESUME_TEST_TRACE"] = str(tmp_path / tag)
        result = subprocess.run(cmd + [f"--model-tag={tag}", f"--resume-from-step={start}",
                                f"--pause-at-step={stop}"], env=env, cwd=root, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        assert result.returncode == 0, result.stdout[-4500:]
        if start == first:
            assert f"Step {first:05d} | Validation" not in result.stdout
        if stop > 0:
            record = json.loads(resume.marker(tmp_path / "base_checkpoints" / tag, stop).read_text())
            assert record["paused"]
    for rank in range(world):
        full, split = [(tmp_path / f"{tag}.{rank}").read_text().splitlines() for tag in ("full", "split")]
        assert len(full) == len(split) == count
        for step, (before, after) in enumerate(zip(full, split)):
            assert len(json.loads(before)["batches"]) == 4 // world
            assert before == after, (rank, step, before, after)


def test_explicit_pause_rejects_changed_inputs_and_resumes_to_completion(tmp_path):
    prepare_data(tmp_path)
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES="",
               NANOCHAT_DTYPE="float32", OMP_NUM_THREADS="1", TORCH_COMPILE_DISABLE="1",
               HF_HUB_OFFLINE="1")
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "NANOCHAT_RUN_ID"):
        env.pop(k, None)
    cmd = [sys.executable, "-m", "scripts.base_train", "--model-tag=manual", "--depth=4",
           "--model-type=gpt_base_no_embed_norm", "--aspect-ratio=8", "--head-dim=8",
           "--max-seq-len=16", "--device-batch-size=2", "--total-batch-size=32",
           "--eval-tokens=32", "--num-iterations=3", "--checkpoint-mode=exact",
           "--sample-every=-1", "--core-metric-every=-1", "--eval-every=2", "--save-every=2"]
    def execute(*extra):
        return subprocess.run(cmd + list(extra), env=env, cwd=Path(__file__).resolve().parents[1],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    first = execute("--pause-at-step=1")
    assert first.returncode == 0, first.stdout
    folder = tmp_path / "base_checkpoints" / "manual"
    assert json.loads(resume.marker(folder, 1).read_text())["paused"]
    bad = execute("--resume-from-step=1", "--warmup-steps=9")
    assert bad.returncode != 0 and "Incompatible checkpoint marker" in bad.stdout, bad.stdout
    last = execute("--resume-from-step=1")
    assert last.returncode == 0, last.stdout
    assert resume.steps(folder) == [3, 2, 1]
    assert not json.loads(resume.marker(folder, 3).read_text())["paused"]


if __name__ == "__main__":
    if "RESUME_TEST_TRACE" not in os.environ:
        raise SystemExit("Run with python -m pytest tests/test_exact_resume.py")
    instrument_trainer()
