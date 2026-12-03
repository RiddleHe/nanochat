# nanochat

## Overview

Architecture experiments on [karpathy/nanochat](https://github.com/karpathy/nanochat).
Train a model, change its architecture, and compare validation bits per byte
(BPB; lower is better) against **`gpt_base_no_embed_norm`** under a fixed
estimated training FLOP budget.

The canonical baseline is a pre-norm decoder Transformer with raw token
embeddings entering the residual stream, RoPE, QK normalization, squared-ReLU
MLPs, and untied embedding/output weights. It has no initial embedding RMSNorm,
value-embedding tables, residual/x0 lambdas, or embedding smear.

| Canonical protocol | Value |
|---|---|
| Baseline | `gpt_base_no_embed_norm` |
| Layers / width / heads | 24 / 1,536 / 12 |
| Context / attention windows | 2,048 / SSSL |
| Vocabulary | 32,768 |
| Precision / seed | BF16 / 42 |
| Global tokens per optimizer step | 1,048,576 |
| Estimated training FLOP budget | 3.91 × 10¹⁹ |
| Validation interval / tokens | 50 steps / 41,943,040 |
| Checkpoints | Every 1,000 steps and at completion |

Settings: [common.json](runs/bov/d24_f3p91e19/common.json).
Keep the dataset, tokenizer, optimizer, and evaluation settings matched between
runs. Resolve each model's step count from its FLOP estimate; keep the global
token batch fixed when changing GPU count or device microbatch.
The baseline resolves to 7,809 steps with the reference vocabulary.
The FLOP budget is an estimate of model computation, not measured runtime.

The setup below creates a fresh baseline comparison using ClimbMix. Comparing
against a historical run requires that run's dataset and tokenizer.

Optional: [research agent workflow](.agents/skills/research-workflow/SKILL.md).
License: [MIT](LICENSE).

<details>
<summary>Citation</summary>

```bibtex
@misc{nanochat-arch,
  author = {Muyu He, Yuchen Liu, Ran Tao},
  title = {nanochat-arch: Architecture experiments on nanochat},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/RiddleHe/nanochat}
}

@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that $100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

</details>

## Model definition

**Canonical baseline** — [gpt_base_no_embed_norm.py](nanochat/model/gpt_base_no_embed_norm.py)

```python
from nanochat.model.gpt_base import GPTBase

class GPTBaseNoEmbedNorm(GPTBase):
    def _prepare_embeddings(self, embeddings):
        return embeddings
```

**Registry** — [model_registry.py](nanochat/model_registry.py)

```python
from nanochat.model.gpt_base import GPTBaseConfig
from nanochat.model.gpt_base_no_embed_norm import GPTBaseNoEmbedNorm

# Existing registration:
MODELS["gpt_base_no_embed_norm"] = (GPTBaseConfig, GPTBaseNoEmbedNorm)
```

**Add a model** — example: restore the initial embedding RMSNorm.

```python
# nanochat/model/gpt_my_model.py
from nanochat.model.gpt_base import norm
from nanochat.model.gpt_base_no_embed_norm import GPTBaseNoEmbedNorm

class GPTMyModel(GPTBaseNoEmbedNorm):
    def _prepare_embeddings(self, embeddings):
        return norm(embeddings)
```

```python
# nanochat/model_registry.py — add after the existing MODELS definition
from nanochat.model.gpt_my_model import GPTMyModel

MODELS["my_model"] = (GPTBaseConfig, GPTMyModel)
```

```python
# For other architectures, update the inherited interfaces as needed:
# init_weights()
# setup_optimizer(...)
# estimate_flops()
# num_scaling_params()
# forward(idx, targets=None, kv_cache=None, loss_reduction="mean")
# Add architecture, initialization, optimizer, cache, and checkpoint checks.
```

## Canonical training and setup

### Environment

```bash
git clone --branch master https://github.com/RiddleHe/nanochat.git
cd nanochat

# Install uv if needed.
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Create your own .venv from pyproject.toml, uv.lock, and .python-version.
# The installed environment is local to this checkout and is not included in Git.
# GPU training requires compatible NVIDIA hardware and drivers.
uv sync --locked --extra gpu --group dev
source .venv/bin/activate

export PYTHON="$PWD/.venv/bin/python"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-d24-comparison"
export OMP_NUM_THREADS=1
mkdir -p "$NANOCHAT_BASE_DIR/manifests"
```

### Dataset and tokenizer — once for both models

```bash
python -m nanochat.dataset -n 170
python -m scripts.tok_train --vocab-size 32768
python -m scripts.tok_eval
```

### Model checks

```bash
python -m pytest tests/test_gpt_base.py tests/test_gpt_base_no_embed_norm.py
```

### Preview the canonical baseline

```bash
bash runs/bov/d24_f3p91e19/gpt_base_no_embed_norm.sh \
  --gpu-count 2 --device-batch-size 4 --dry-run
```

### Train the baseline

```bash
# Select two available GPUs. Use fresh run IDs for repeated comparisons.
# Manifests record source hashes; preserve matching source and environment separately.
nvidia-smi
export CUDA_VISIBLE_DEVICES=0,1
export BASELINE_RUN="baseline_$(date -u +%Y%m%dT%H%M%SZ)"
export VARIANT_RUN="embed_norm_$(date -u +%Y%m%dT%H%M%SZ)"

bash runs/bov/d24_f3p91e19/gpt_base_no_embed_norm.sh \
  --gpu-count 2 --device-batch-size 4 \
  --run-id "$BASELINE_RUN" \
  --manifest "$NANOCHAT_BASE_DIR/manifests/$BASELINE_RUN.json" \
  --launch
```

### Train the built-in embedding-norm comparison

```bash
# Run after the baseline finishes; reuse its environment, data, and tokenizer.
bash runs/bov/d24_f3p91e19/gpt_base.sh \
  --gpu-count 2 --device-batch-size 4 \
  --run-id "$VARIANT_RUN" \
  --manifest "$NANOCHAT_BASE_DIR/manifests/$VARIANT_RUN.json" \
  --launch
```

### Compare validation BPB against training FLOPs

```bash
python scripts/inspect/visualize_val_bpb.py \
  --logs \
    "$NANOCHAT_BASE_DIR/arch_d24/${BASELINE_RUN}_train.log" \
    "$NANOCHAT_BASE_DIR/arch_d24/${VARIANT_RUN}_train.log" \
  --labels gpt_base_no_embed_norm gpt_base \
  --output "$NANOCHAT_BASE_DIR/comparison.png"
```

### Train your registered model

```bash
# After adding my_model in the Model definition section:
export CUSTOM_RUN="my_model_$(date -u +%Y%m%dT%H%M%SZ)"

python runs/lib/pretrain.py \
  --recipe runs/bov/d24_f3p91e19/common.json \
  --model-type my_model --tag-prefix my_model \
  --gpu-count 2 --device-batch-size 4 \
  --run-id "$CUSTOM_RUN" --dry-run

python runs/lib/pretrain.py \
  --recipe runs/bov/d24_f3p91e19/common.json \
  --model-type my_model --tag-prefix my_model \
  --gpu-count 2 --device-batch-size 4 \
  --run-id "$CUSTOM_RUN" \
  --manifest "$NANOCHAT_BASE_DIR/manifests/$CUSTOM_RUN.json" \
  --launch
```

### Outputs

```text
$NANOCHAT_BASE_DIR/
├── manifests/<run-id>.json
├── arch_d24/<run-id>_train.log
├── base_checkpoints/<run-id>/
└── comparison.png
```

```bash
# Inspect a run from another terminal.
tail -f "$NANOCHAT_BASE_DIR/arch_d24/${BASELINE_RUN}_train.log"
```
