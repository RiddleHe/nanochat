#!/usr/bin/env bash
# Baseline Q/K/V attention with one learned zero-value sink per head at six L layers.
# Prepare only by default. Training requires explicit --launch.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$recipe_dir/../../.." && pwd)"
exec "${PYTHON:-python3}" "$repo_dir/runs/lib/pretrain.py" \
    --recipe "$recipe_dir/common.json" \
    --model-type gpt_base_no_embed_norm_attention_sink --attention-sink \
    --target-layers 3 7 11 15 19 23 \
    --device-batch-size 4 \
    --tag-prefix bov_d24_f3p91e19_baseline_l_only_6_attention_sink_nosmear_s42 "$@"
