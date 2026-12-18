#!/usr/bin/env bash
# Learned zero-value softmax sinks on all seven L layers with normalized Emb values.
# Prepare only by default. Training requires explicit --launch.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$recipe_dir/../../.." && pwd)"
exec "${PYTHON:-python3}" "$repo_dir/runs/lib/pretrain.py" \
    --recipe "$recipe_dir/common.json" \
    --model-type gpt_base_single_qk_embed_no_embed_norm --norm-value-input --attention-sink \
    --target-layers 3 7 11 15 19 23 27 \
    --device-batch-size 2 \
    --tag-prefix bov_d28_f8p97717e20_single_qk_norm_input_l_only_7_attention_sink_nosmear_s42 "$@"
