"""Render the complete, validated first/median collection as an inline chart."""
import argparse
import copy
import json
from pathlib import Path
import shutil

from scripts.inspect.raw_activation_norms.common import read_json, write_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = read_json(run / 'full_results.json')
    assert result['state'] == 'complete' and result['manifest_sha256'] == sha256(run / 'manifest.json')
    assert result['validation_sha256'] == sha256(run / 'validation/full.json')
    assert read_json(run / 'validation/full.json')['passed']
    summary = read_json(run / 'derived/full_summary.json')
    assert result['summary_sha256'] == sha256(run / 'derived/full_summary.json')
    manifest = read_json(run / 'manifest.json')
    baseline = manifest['model_type'] == 'gpt_base_no_embed_norm'
    prefix = 'baseline' if baseline else 'six-l'
    title = 'Baseline' if baseline else 'Six-L + Emb'
    assert summary['population'] == 'full' and summary['tokens'] == manifest['tokenization']['tokens']
    for name, digest in result['outputs_sha256'].items():
        assert sha256(run / 'measurements/full' / name) == digest
    rows = []
    for row in summary['rows']:
        for key, label in [('first_mean', 'First token'), ('median_mean', 'Median visible key')]:
            rows.append(dict(layer=row['layer'], score=row[key], series=label,
                             heads=row['heads'], window=row.get('window', 'L' if row['heads'] == 1 else 'S'),
                             sequences=summary['sequences'], query_tokens=summary['tokens']))
    base = dict(id=f'{prefix}-first-median-chart', title=f'{title}: first token versus median key',
        description=f"{summary['tokens']:,} validation tokens · {summary['sequences']:,} contexts · "
                    'equal sequence weighting · L layers 3, 7, 11, 15, 19, 23',
        height=360, rows=rows,
        spec=dict(type='line', x='layer', y='score', series='series', xLabel='Layer index (zero-based)',
                  yLabel='Attention probability', showLegend=True, yScale='linear', startAtZero=True,
                  valueFormat=dict(style='percent', maximumFractionDigits=4),
                  tooltipFields=[dict(field=field, label=label) for field, label in
                                 [('heads', 'Heads'), ('window', 'Window'),
                                  ('sequences', 'Contexts'), ('query_tokens', 'Query tokens')]]))
    logarithmic = copy.deepcopy(base)
    logarithmic['spec'].update(yScale='log', startAtZero=False, yLabel='Attention probability (log scale)')
    assert all(row['score'] > 0 for row in rows)
    template = Path(__file__).with_name('first_median_view.html').read_text()
    encode = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    html = template.replace('__LINEAR__', encode(base)).replace('__LOG__', encode(logarithmic))
    assert len(html.encode()) < 1_000_000
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f'{prefix}-first-median-attention.html'
    output.write_text(html)
    archive = run / 'visualization'
    archive.mkdir(exist_ok=True)
    shutil.copy2(output, archive / output.name)
    for name in ('plot_first_median.py', 'first_median_view.html'):
        shutil.copy2(Path(__file__).with_name(name), archive / name)
    write_json(archive / 'data.json', summary)
    write_json(archive / 'provenance.json', dict(summary_sha256=result['summary_sha256'],
                manifest_sha256=result['manifest_sha256'], html_sha256=sha256(output),
                aggregation=summary['definitions'], smoothing=False))
    print(output)


if __name__ == '__main__':
    main()
