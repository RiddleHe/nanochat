"""Test per-rank data, RNG and checkpoint integrity."""
import json
from pathlib import Path
import pickle
import random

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
