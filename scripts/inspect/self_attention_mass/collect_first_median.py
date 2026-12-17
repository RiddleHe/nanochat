"""Full-shard first-key and exact visible-key median probabilities, all layers.

Separate prepare/collect stages; execute collection from the frozen code tree.
Median is per query/head (arithmetic midpoint for even counts), followed by
equal query/head means within a sequence, then equal sequence means.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import torch

from scripts.inspect.raw_activation_norms.common import read_json, write_json, sha256, tree_hashes


def first_median(scores, allowed, key_positions, lse=None):
    """Scores [B,H,Q,K], boolean mask [Q,K]; return [B,H,Q,2]."""
    masked = scores.masked_fill(~allowed, -torch.inf)
    if lse is None:
        lse = torch.logsumexp(masked, -1)
    # nanmedian returns the lower middle. Negating gives the upper middle;
    # average probabilities (not logits) for the conventional even median.
    eligible = scores.masked_fill(~allowed, torch.nan)
    lower = eligible.nanmedian(-1).values
    upper = -(-eligible).nanmedian(-1).values
    median = .5 * (torch.exp(lower - lse) + torch.exp(upper - lse))
    first_logit = masked.masked_fill(key_positions != 0, -torch.inf).amax(-1)
    first = torch.exp(first_logit - lse)
    return torch.stack((first, median), -1)


def gpu_info(gpu):
    raw = subprocess.check_output(['nvidia-smi', '--id=' + gpu,
        '--query-gpu=uuid,name,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    uuid, name, memory, utilization = [x.strip() for x in raw.strip().split(',')]
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                        '--format=csv,noheader,nounits'], text=True)
    assert uuid not in processes and int(memory) <= 100 and int(utilization) <= 5, raw + processes
    return dict(uuid=uuid, name=name)


def validate_model_config(model_type, cfg):
    assert cfg['n_layer'] == 24 and cfg['window_pattern'] == 'SSSL'
    assert cfg['n_head'] == cfg['n_kv_head'] == 12 and cfg['sequence_len'] == 2048
    assert not cfg.get('attention_sink', False)
    if model_type == 'gpt_base_single_qk_embed_no_embed_norm':
        assert cfg['pooled_qk_target_layers'] == [3, 7, 11, 15, 19, 23]
        assert cfg['norm_value_input'] and not cfg.get('sum_head_attention', False)
    else:
        assert model_type == 'gpt_base_no_embed_norm', model_type
        assert not any(value is True for value in cfg.values()), 'Baseline BoV flags must be disabled'


def reuse_tokens(parent, run):
    """Reuse only a hash-verified stream with identical source data and policy."""
    parent = parent.resolve()
    manifest = read_json(parent / 'manifest.json')
    assert read_json(parent / 'inputs/config.json') == read_json(run / 'inputs/config.json')
    names = ['validation.parquet', 'config.json'] + [str(p.relative_to(run / 'inputs'))
             for p in sorted((run / 'inputs/runtime_base/tokenizer').iterdir()) if p.is_file()]
    for name in names:
        digest = manifest['inputs_hashes'][name]
        assert sha256(parent / 'inputs' / name) == digest, name
        assert sha256(run / 'inputs' / name) == digest, name
    for name in ('token_ids.u32', 'tokenization.json', 'document_offsets.npy', 'token_frequencies.npy'):
        digest = manifest['inputs_hashes'][name]
        assert sha256(parent / 'inputs' / name) == digest, name
        shutil.copy2(parent / 'inputs' / name, run / 'inputs' / name)
        assert sha256(run / 'inputs' / name) == digest, name
    metadata = read_json(run / 'inputs/tokenization.json')
    assert (run / 'inputs/token_ids.u32').stat().st_size == metadata['tokens'] * 4
    return dict(run=str(parent), manifest_sha256=sha256(parent / 'manifest.json'),
                token_ids_sha256=manifest['inputs_hashes']['token_ids.u32'])


def attention_metadata(model):
    length = model.config.sequence_len
    return [dict(layer=l, heads=block.attn.n_head,
                 window='L' if block.attn.window_size[0] < 0 or block.attn.window_size[0] >= length - 1 else 'S')
            for l, block in enumerate(model.transformer.h)]


def prepare(args):
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    training = args.training_run.resolve()
    manifest = read_json(training / 'manifest.json')
    step = manifest['expected_steps']
    checkpoint = Path(manifest['checkpoint_dir'])
    meta = read_json(checkpoint / f'meta_{step:06d}.json')
    cfg = meta['model_config']
    assert cfg == manifest['model_config'] and meta['step'] == step
    validate_model_config(meta['model_type'], cfg)
    gpu = gpu_info(args.gpu)
    write_json(run / 'status.json', dict(state='preparing'))
    for d in ('code', 'inputs/checkpoint', 'inputs/runtime_base', 'measurements', 'validation', 'logs', 'derived'):
        (run / d).mkdir(parents=True, exist_ok=True)
    source = Path(manifest['repo'])
    for name, digest in manifest['source_sha256'].items():
        if name.startswith('nanochat/'):
            assert sha256(source / name) == digest, name
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(source / 'nanochat', run / 'code/nanochat', ignore=ignore)
    repo = Path(__file__).resolve().parents[3]
    for package in ('self_attention_mass', 'raw_activation_norms'):
        shutil.copytree(repo / 'scripts/inspect' / package,
                        run / 'code/scripts/inspect' / package, ignore=ignore)
    for prefix, ext in (('model', 'pt'), ('meta', 'json')):
        name = f'{prefix}_{step:06d}.{ext}'
        shutil.copy2(checkpoint / name, run / 'inputs/checkpoint' / name)
    tokenizer = run / 'inputs/runtime_base/tokenizer'
    tokenizer.mkdir()
    for path, digest in manifest['tokenizer_sha256'].items():
        assert sha256(path) == digest
        shutil.copy2(path, tokenizer / Path(path).name)
    shutil.copy2(manifest['validation_shard'], run / 'inputs/validation.parquet')
    cache = Path(os.environ.get('HF_HUB_CACHE', str(Path.home() / '.cache/huggingface/hub')))
    shutil.copytree(cache / 'models--varunneal--flash-attention-3',
                    run / 'kernel_cache/models--varunneal--flash-attention-3', ignore=ignore)
    config = dict(sequence_length=2048, token_policy='Parquet row order; one BOS per document; concatenate; '
                  'nonoverlapping 2048-token contexts; keep final partial context; no padding or repetition.')
    write_json(run / 'inputs/config.json', config)
    env = dict(NANOCHAT_BASE_DIR=str(run / 'inputs/runtime_base'), NANOCHAT_DTYPE='bfloat16',
               CUDA_VISIBLE_DEVICES=gpu['uuid'], PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
               HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(run / 'kernel_cache'),
               KERNELS_CACHE=str(run / 'kernel_cache'), HF_KERNELS_CACHE=str(run / 'kernel_cache'))
    write_json(run / 'environment_overrides.json', env)
    token_parent = None
    if args.tokens_from:
        token_parent = reuse_tokens(args.tokens_from, run)
    else:
        subprocess.run([sys.executable, '-m', 'scripts.inspect.raw_activation_norms.tokenize',
                        '--run-dir', str(run)], cwd=run / 'code',
                       env=dict(os.environ, **dict(env, CUDA_VISIBLE_DEVICES='')), check=True)
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    write_json(run / 'environment.json', dict(python=sys.version, executable=sys.executable, packages=packages))
    write_json(run / 'manifest.json', dict(created=datetime.now(timezone.utc).isoformat(),
        training_run=str(training), training_manifest_sha256=sha256(training / 'manifest.json'),
        model_type=meta['model_type'], model_config=cfg, step=step, gpu=gpu, token_parent=token_parent,
        tokenization=read_json(run / 'inputs/tokenization.json'), inputs_hashes=tree_hashes(run / 'inputs'),
        code_hashes=tree_hashes(run / 'code'), kernel_hashes=tree_hashes(run / 'kernel_cache'),
        environment_sha256=sha256(run / 'environment.json'),
        definitions=dict(first='P(key=0 | query); zero when masked',
          median='per-query/head median over visible real keys, average two middle probabilities for even count',
          aggregation='query mean then head mean within each sequence; equal mean over sequences',
          query_zero='included', sequence_first='absolute context position zero, not necessarily BOS',
          precision='BF16 model; ordinary FP32 QK with FA3 LSE; single-head native BF16 QK; FP64 accumulation')))
    write_json(run / 'status.json', dict(state='prepared'))
    print('Prepared', run, flush=True)


class Observer:
    def __init__(self, model, chunk):
        self.model, self.chunk = model, chunk
        self.enabled = True
        self.check = False
        self.checks = []
        self.reset()

    def reset(self):
        self.sums = {}
        self.counts = {}

    def measure(self, layer, scores, allowed, keys, queries, lse=None):
        metrics = first_median(scores, allowed, keys, lse)
        value = metrics.double().sum(2)
        self.sums[layer] = self.sums.get(layer, 0) + value
        self.counts[layer] = self.counts.get(layer, 0) + scores.shape[2]
        if self.check:
            # Independent dense FP64 softmax and NumPy median on selected rows.
            positions = [0, scores.shape[2] - 1]
            ref = scores[:, :, positions].double().masked_fill(~allowed[positions], -torch.inf).softmax(-1)
            observed = metrics[:, :, positions].double()
            expected_first = ref.masked_fill(keys != 0, 0).sum(-1)
            expected_median = torch.stack([ref[:, :, i, allowed[q]].quantile(.5, dim=-1)
                                           for i, q in enumerate(positions)], -1)
            reference = torch.stack((expected_first, expected_median), -1)
            error = float((observed - reference).abs().max())
            assert error < 3e-5, (layer, error)
            assert torch.isfinite(metrics).all() and metrics.min() >= 0 and metrics.max() <= 1.00003
            assert torch.count_nonzero(ref.masked_select(~allowed[positions])) == 0
            self.checks.append(dict(layer=layer, queries=queries[positions].tolist(), max_abs_error=error))

    @contextmanager
    def install(self):
        import nanochat.flash_attention as fa
        original = fa.flash_attn.flash_attn_func
        handles, methods = [], []
        current = [None]
        for l, block in enumerate(self.model.transformer.h):
            handles.append(block.attn.register_forward_pre_hook(lambda m, a, l=l: current.__setitem__(0, l)))
            if hasattr(block.attn, '_chunk'):
                old = block.attn._chunk
                methods.append((block.attn, old))
                def wrapped(module, q, k, emb, qp, kp, old=old, l=l):
                    out = old(q, k, emb, qp, kp)
                    if self.enabled:
                        scores = (q @ k.transpose(-2, -1)).float() * module.head_dim**-.5
                        distance = qp[:, None] - kp[None, :]
                        allowed = distance >= 0
                        if module.window_size[0] >= 0:
                            allowed &= distance <= module.window_size[0]
                        self.measure(l, scores, allowed, kp, qp)
                    return out
                block.attn._chunk = types.MethodType(wrapped, block.attn)
        def observe(q, k, v, causal=False, window_size=(-1, -1)):
            if not self.enabled:
                return original(q, k, v, causal=causal, window_size=window_size)
            assert causal and fa.USE_FA3 and q.shape[2] == k.shape[2]
            out, lse = fa._fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size, return_attn_probs=True)
            if self.check:
                assert torch.equal(out, original(q, k, v, causal=True, window_size=window_size))
            length = q.shape[1]
            for start in range(0, length, self.chunk):
                end = min(length, start + self.chunk)
                key_start = max(0, start - window_size[0]) if window_size[0] >= 0 else 0
                qp = torch.arange(start, end, device=q.device)
                kp = torch.arange(key_start, end, device=q.device)
                distance = qp[:, None] - kp[None, :]
                allowed = distance >= 0
                if window_size[0] >= 0:
                    allowed &= distance <= window_size[0]
                scores = (q[:, start:end].transpose(1, 2).float() @
                          k[:, key_start:end].transpose(1, 2).float().transpose(-2, -1)) * q.shape[-1]**-.5
                self.measure(current[0], scores, allowed, kp, qp, lse[:, :, start:end])
            return out
        fa.flash_attn.flash_attn_func = observe
        try:
            yield self
        finally:
            fa.flash_attn.flash_attn_func = original
            for module, method in methods:
                module._chunk = method
            for handle in handles:
                handle.remove()

    def result(self, length):
        assert sorted(self.sums) == list(range(24))
        assert all(n == length for n in self.counts.values())
        result = torch.stack([self.sums[l].mean(1) / length for l in range(24)], 1).cpu().numpy()
        assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1.00003
        return result


class TrunkComplete(Exception):
    pass


def collect(args):
    run = args.run_dir.resolve()
    assert Path(__file__).resolve().is_relative_to(run / 'code')
    env = read_json(run / 'environment_overrides.json')
    if any(os.environ.get(k) != v for k, v in env.items()):
        os.execve(sys.executable, [sys.executable, '-m', 'scripts.inspect.self_attention_mass.collect_first_median',
                                 *sys.argv[1:]], dict(os.environ, **env))
    manifest = read_json(run / 'manifest.json')
    for folder, key in (('inputs', 'inputs_hashes'), ('code', 'code_hashes'), ('kernel_cache', 'kernel_hashes')):
        assert tree_hashes(run / folder) == manifest[key], folder
    gpu = manifest['gpu']['uuid']
    locks = Path(tempfile.gettempdir()) / f'nanochat-gpu-locks-{os.getuid()}'
    locks.mkdir(exist_ok=True)
    with (locks / (gpu + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_info(gpu)
        _collect(args, run, manifest)


def _collect(args, run, manifest):
    from nanochat.checkpoint_manager import build_model
    import nanochat.flash_attention as fa
    assert fa.USE_FA3 and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model, _, _ = build_model(str(run / 'inputs/checkpoint'), manifest['step'], torch.device('cuda'), 'eval')
    model.requires_grad_(False)
    layer_metadata = attention_metadata(model)
    assert [row['layer'] for row in layer_metadata if row['window'] == 'L'] == [3, 7, 11, 15, 19, 23]
    if manifest['model_type'] == 'gpt_base_no_embed_norm':
        assert all(row['heads'] == 12 for row in layer_metadata)
    ids = np.memmap(run / 'inputs/token_ids.u32', dtype='<u4', mode='r')
    length = manifest['model_config']['sequence_len']
    total = (len(ids) + length - 1) // length
    stop = min(total, args.limit_sequences) if args.limit_sequences else total
    tag = 'smoke' if args.limit_sequences else 'full'
    outdir = run / 'measurements' / tag
    outdir.mkdir(exist_ok=True)
    checks = []
    started = time.monotonic()
    with torch.inference_mode(), Observer(model, args.query_chunk).install() as observer:
        # Check a full context and the final partial context before collection.
        for index in sorted({0, total - 1}):
            tokens = torch.from_numpy(np.array(ids[index*length:(index+1)*length], dtype=np.int64))[None].cuda()
            observer.enabled = False
            reference = model(tokens)
            observer.enabled, observer.check = True, True
            observer.reset()
            observed = model(tokens)
            assert torch.equal(reference, observed), 'Instrumentation changed logits'
            observer.result(tokens.shape[1])
            checks.append(dict(sequence=index, length=tokens.shape[1], logits_bitwise_equal=True))
            del reference, observed
        write_json(run / 'validation' / f'{tag}.json', dict(passed=True, sequences=checks,
                   dense_reference_checks=observer.checks, max_abs_error=max(c['max_abs_error'] for c in observer.checks)))
        observer.check = False
        # All measurements precede lm_head. Skip only that unused readout; leave
        # the embedding, attention, residual, MLP and normalization forward intact.
        def stop_before_readout(module, inputs):
            raise TrunkComplete()
        handle = model.lm_head.register_forward_pre_hook(stop_before_readout)
        try:
            for start in range(0, stop, args.batch_size):
                end = min(stop, start + args.batch_size)
                if end == total and len(ids) % length and end - start > 1:
                    ranges = [(start, end-1), (end-1, end)]
                else:
                    ranges = [(start, end)]
                for lo, hi in ranges:
                    output = outdir / f'{lo:06d}_{hi:06d}.npz'
                    if output.exists():
                        continue
                    array = np.array(ids[lo*length:min(hi*length, len(ids))], dtype=np.int64).reshape(hi-lo, -1)
                    tokens = torch.from_numpy(array).cuda()
                    observer.reset()
                    try:
                        model(tokens)
                    except TrunkComplete:
                        pass
                    values = observer.result(tokens.shape[1])
                    temporary = output.with_suffix('.tmp.npz')
                    np.savez(temporary, sequence=np.arange(lo, hi), lengths=np.full(hi-lo, tokens.shape[1]), scores=values)
                    temporary.replace(output)
                if start == 0 or end % 32 == 0 or end == stop:
                    elapsed = time.monotonic() - started
                    write_json(run / 'status.json', dict(state='collecting', population=tag,
                        completed_sequences=end, total_sequences=stop, seconds=elapsed))
                    print(f'{end}/{stop} sequences; {elapsed:.1f}s', flush=True)
        finally:
            handle.remove()
    chunks = [np.load(p) for p in sorted(outdir.glob('*.npz'))]
    sequences = np.concatenate([c['sequence'] for c in chunks])
    lengths = np.concatenate([c['lengths'] for c in chunks])
    values = np.concatenate([c['scores'] for c in chunks])
    assert np.array_equal(sequences, np.arange(stop))
    assert int(lengths.sum()) == min(stop*length, len(ids))
    means = values.mean(0)
    std = values.std(0)
    np.savez(run / 'derived' / f'{tag}_sequences.npz', sequence=sequences, lengths=lengths, scores=values)
    summary = dict(population=tag, sequences=stop, tokens=int(lengths.sum()),
        final_sequence_length=int(lengths[-1]), checkpoint_step=manifest['step'],
        model_type=manifest['model_type'], definitions=manifest['definitions'], rows=[dict(**layer_metadata[l],
        first_mean=float(means[l, 0]), median_mean=float(means[l, 1]),
        first_sequence_sd=float(std[l, 0]), median_sequence_sd=float(std[l, 1])) for l in range(24)])
    write_json(run / 'derived' / f'{tag}_summary.json', summary)
    write_json(run / f'{tag}_results.json', dict(state='complete', seconds=time.monotonic()-started,
        manifest_sha256=sha256(run / 'manifest.json'), validation_sha256=sha256(run / 'validation' / f'{tag}.json'),
        outputs_sha256=tree_hashes(outdir), summary_sha256=sha256(run / 'derived' / f'{tag}_summary.json'),
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))
    write_json(run / 'status.json', dict(state='complete', population=tag, sequences=stop, tokens=int(lengths.sum())))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'collect'])
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--training-run', type=Path)
    parser.add_argument('--tokens-from', type=Path, help='Existing probe with identical corpus/tokenizer/context policy')
    parser.add_argument('--gpu', default='2')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--query-chunk', type=int, default=128)
    parser.add_argument('--limit-sequences', type=int)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args)
    else:
        collect(args)


if __name__ == '__main__':
    main()
