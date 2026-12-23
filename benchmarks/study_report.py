"""Rebuild CSV tables, PNG figures and one self-contained offline report."""
import argparse
import base64
import json
from pathlib import Path

from benchmarks.study_data import load, export, NAMES
from benchmarks.study_plots import gpu_figures, quality_figures, cache_figure, overwrite_figure


def render(data, out):
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in data.items():
        if name not in ('groups', 'runs'):
            export(out/f'{name}.csv', rows)
    gpu_figures(data['timing'], out)
    quality_figures(data, out)
    cache_figure(data['cache'], out)
    template = Path(__file__).with_name('study.html').read_text()
    if 'overwrite_distance' in data:
        overwrite_figure(data['overwrite_distance'], out)
    else:
        before, tail = template.split('<!-- overwrite start -->')
        template = before + tail.split('<!-- overwrite end -->')[1]
        template = template.replace('<a href="#overwrite">Перезапись</a>', '')
    plots = {}
    for p in sorted(out.glob('*.png')):
        url = 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode('ascii')
        if f'src="{p.name}"' in template:
            template = template.replace(f'src="{p.name}"', f'src="{url}"')
        else:
            plots[p.name] = url
    content = json.dumps(dict(data, plots=plots, names=NAMES), allow_nan=False,
                         ensure_ascii=False, separators=(',',':')).replace('<',r'\u003c')
    (out/'index.html').write_text(template.replace('__DATA__',content))
    print(out/'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results'))
    parser.add_argument('--weights',type=Path,default=Path('results/recall-6c7f63c'))
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    render(load(args.root,args.weights), args.output or args.root/'study')


if __name__ == '__main__':
    main()
