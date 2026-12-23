"""Rebuild CSV tables, PNG figures and one self-contained offline report."""
import argparse
import base64
import json
from pathlib import Path

from benchmarks.study_data import load, export, NAMES
from benchmarks.study_plots import (gpu_figures, quality_figures, cache_figure, overwrite_figure,
                                    recall_comparison, extra_transfer)


def render(data, out):
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in data.items():
        if name not in ('groups', 'runs'):
            export(out/f'{name}.csv', rows)
    gpu_figures(data['timing'], out)
    quality_figures(data, out)
    cache_figure(data['cache'], out)
    template = Path(__file__).with_name('study.html').read_text()
    if 'gpu_4090' in data:
        template = template.replace('<a href="#speed">Скорость', '<a href="#rtx">RTX 4090</a><a href="#speed">Скорость')
    if 'quality_4090' in data:
        recall_comparison(data, out)
        template = template.replace('на длинном контексте.</p>', 'на длинном контексте. В дополнительной серии на RTX 4090 проверяем ещё три модели на тех же коротких задачах.</p>', 1)
        template = template.replace('<!-- recall comparison -->', '<img src="recall_8.png" alt="Тестовая точность восьми моделей по трём задачам">')
    if 'transfer_4090' in data:
        extra_transfer(data['transfer_4090'], out)
        template = template.replace('<!-- paired RTX -->', '<img src="transfer_4090.png" alt="Результаты парного теста на растущих длинах">')
    if 'quality_extension' in data:
        recall_comparison(data, out, expanded=True)
        extra_transfer(data['transfer_extension'], out, extension=True)
        template = template.replace('<!-- transfer extension -->',
                                    '<img src="transfer_extension.png" alt="GQA, MQA и Mamba на растущих длинах">')
        template = (template.replace('recall_8.png', 'recall_11.png')
                    .replace('восьми моделей', 'одиннадцати моделей')
                    .replace('ещё три модели на тех же', 'ещё шесть моделей на тех же')
                    .replace('Что выучили три дополнительные модели', 'Что выучили шесть дополнительных моделей')
                    .replace('Ещё 27 обучений', 'Ещё 54 обучения')
                    .replace('Как три модели переносят рост контекста', 'Как шесть моделей переносят рост контекста')
                    .replace('Gated DeltaNet, Kimi Delta Attention и MLA на RTX 4090', 'Повторные замеры и новые модели на RTX 4090'))
    if 'decode_cpu' in data:
        template = template.replace('<a href="#check">', '<a href="#cpu">MLA, GDN и KDA</a><a href="#check">')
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
