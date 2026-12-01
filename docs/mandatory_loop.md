# Idea 3: mandatory layers plus learned selection

Question: does a fixed processing path help when each loop otherwise chooses its layers?
This tests a structural change. It does not assume we have found why A/B failed.

Read `scripts/train_mandatory_loop.py` for the complete new model logic. It reuses
A's scoring, residual arithmetic, trainer, optimizer, data and evaluation.

| Model | Each token, each loop | Coefficients |
| --- | --- | --- |
| Full looping (existing) | All24 layers | All1 |
| A (existing) | Choose12 of24 | Selected coefficients sum12 |
| Mandatory12 (new) | Always1,8,13,20; choose8 of the other20 | Mandatory1 each; optional coefficients sum8 |

All four loops reuse the same24 physical layers in their original order. At loop
entrance, the same learned scorer gives one score per layer. Remove the four
mandatory scores from consideration, choose the eight highest remaining scores,
and assign `8 * softmax(selected scores)` to those eight. All other coefficients
are zero. For each block, apply `h + coefficient * (block(h) - h)` in FP32, then
cast to BF16. A mandatory coefficient1 retains its candidate transformation; it
does not guarantee that transformation is useful or nonzero.

The four mandatory positions are fixed before training: one in each six-layer
region, first short-window layer in regions1/3 and first long-window layer in
regions2/4. With SSSL this gives two short and two long windows. This is a coverage
hypothesis, not an optimized layout or a claim these layers are uniquely necessary.

## Frozen first screen

- Fresh seed42 initialization, D24/width1536, four loops, context2048, SSSL.
- Same tokenizer, training shards/order, optimizer and LR schedule as A.
- Two workers; microbatch4 each, global batch1,048,576 tokens.
- Same3.91e19 estimated model-training FLOPs; expected2049 updates, about2.149B tokens.
- Prediction CE only. No balancing objective. Evaluation BPB is pure prediction
  quality (lower is better). Top-k membership is still discrete; only selected
  optional weights receive direct task gradients through their scores.
- Same primary validation panels; verify token hashes, initialization and source
  hashes before interpreting the comparison. Keep confirmation text separate.
- All96 candidate blocks still execute. No sparse FLOP saving. Optional/mandatory
  weighting operations are outside the inherited model-FLOP estimate; report
  wall time and memory separately. About22h on two H100s is a planning estimate
  from A/B, not a measured runtime for this model.

`configs/mandatory12/learned.json` differs from A only by the mandatory-layer list;
the new entry point changes the gate rule. Scorer dimensions and initialization
are retained. Mandatory scorer rows have zero task gradient and do not control
their fixed coefficients. A/B code gains only a gate-construction override hook.

## Verification and launch sequence

1. CPU tests: exact support/mass, finite-difference gradients, manual forward
   reference, causal prefix/cache, recomputation, initialization and config parity.
2. Bounded single-GPU BF16/FA3 smoke: compiled/eager forward and backward, prefix
   causality and eager cached decoding. This uses tiny synthetic input only.
3. Before a full run, freeze source/runtime/data identities and complete a D24
   two-worker pilot: finite CE/gradients, every parameter has a gradient, mandatory
   counts/mass100%, optional support8/mass8, schedule2049, memory and throughput.
   Check checkpoint restoration and optimizer/data position. Full-trajectory
   bitwise replay was unresolved in earlier A/B; do not claim it is solved here.
4. Use a new output directory and do not resume a failed run automatically. Stop
   on nonfinite values, missing gradients, wrong counts, wrong horizon or data/hash
   mismatch. No full run or queue is launched by this PR.

```bash
# Only after GPU allocation and the target-stack pilot:
NANOCHAT_DTYPE=bfloat16 NANOCHAT_BASE_DIR=/path/to/verified/data \
  torchrun --standalone --nproc_per_node=2 -m scripts.train_mandatory_loop \
  --config configs/mandatory12/learned.json --output /new/run/directory
```

For a bounded pilot, add `--stop-after 3`; keep the full schedule. Do not substitute
one worker without checking training/evaluation data parity. Short runs test
correctness and cost, not final quality: A/B initially led and later lost.

## Readout and decision

Compare final BPB and CE with A and Full at matched estimated model compute and
tokens. Plot complete curves; report per-loop selection frequency and coefficient
mass separately, especially optional-layer concentration. Mandatory frequency100%
is a software invariant, not a learned discovery. Existing stats log all24 layers;
any inherited balance statistic is diagnostic only and not part of the objective.

- Better than A but worse than Full: partial recovery, not a winning architecture.
- Better than Full: repeat with another seed and held-out confirmation before a
  general claim; report runtime alongside quality.
- No final improvement: stop this layout rather than search many mandatory lists.
- Inconclusive small differences: report uncertainty; do not decide from early loss.

A comparison changes forced support and coefficient constraints together. It cannot
prove missing mandatory layers caused A's failure. If promising, add a matched
control with the same mandatory layers and eight randomly selected optional layers;
retain score-derived optional weights to isolate selection of support. Freeze random
selection/evaluation rules before that follow-up. The colleague's regional-drop
Idea1 has a different schedule and is not this matched control. No follow-up control
or extra training is authorized automatically.

Related fixed/adaptive module arrangements already exist in
[Mixture-of-Modules](https://aclanthology.org/2024.emnlp-main.1164/). The question here
is their value in this shared four-loop setting, not whether fixed layers are new.

## Verification record (November 30)

The new model plus weighted A/B contracts passed28 CPU tests. A bounded H100 NVL
BF16/FA3 smoke passed: worst compiled/eager relative gradient error2.14% under the
predeclared4% threshold; cached/full-logit relative error0.20% under3%. Independent
source review found no blocking issue. These are implementation checks, not quality
results. D24 distributed pilot, full-run parity and training outcome remain pending.
