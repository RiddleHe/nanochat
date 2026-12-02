#!/usr/bin/env bash
# Six-L control: one Q/K head, no W_v, values = RMSNorm(current residual).
# Prepare only by default. Training requires explicit --launch.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$recipe_dir/../../.." && pwd)"
exec "${PYTHON:-python3}" "$repo_dir/runs/lib/pretrain.py" \
    --recipe "$recipe_dir/common.json" \
    --model-type gpt_base_single_qk_current_no_embed_norm \
    --target-layers 3 7 11 15 19 23 \
    --device-batch-size 2 \
    --tag-prefix bov_d24_f3p91e19_single_qk_current_l_only_6_nosmear_s42 "$@"
