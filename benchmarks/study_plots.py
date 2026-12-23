"""Reproducible, offline figures for the single-device study."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.study_data import ARCH, BATCH, LENS, MODELS, MODES, NAMES, TASKS, default

PALETTE = ['#17344b','#008376','#bc4808','#7056ac','#b73765','#4878b2','#847517']
COLORS = dict(zip(ARCH, PALETTE))
LABELS = {'forward_backward':'Прямой и обратный проходы','prefill':'Обработка префикса',
          'decode':'Генерация одного токена'}
METRICS = {'latency_p50_ms':('Задержка, мс',1),'throughput_tokens_s':('Токенов в секунду',1),
           'peak_allocated_bytes':('Пик памяти PyTorch, МиБ',2**20)}
plt.rcParams.update({'font.size':10,'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.left':False, 'axes.spines.bottom':False, 'axes.titleweight':'bold',
                     'axes.titlepad':13, 'axes.axisbelow':True, 'grid.color':'#dfe5e6',
                     'text.color':'#17344b','axes.labelcolor':'#17344b','axes.grid':True,
                     'axes.grid.axis':'y','xtick.color':'#415868','ytick.color':'#415868',
                     'legend.frameon':False, 'figure.facecolor':'white'})


def finish(fig, path, title, caption):
    fig.suptitle(title, x=.06, ha='left', fontsize=17, weight='bold')
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', ncol=len(labels), bbox_to_anchor=(.05,.915))
    fig.text(.06,.035,caption,fontsize=10,color='#425C63')
    fig.tight_layout(rect=(.01,.07,1,.835),w_pad=2.0)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def recall_comparison(data, out, *, expanded=False):
    """Compare training cohorts under the common short-context protocol."""
    labels = dict(MODELS, gdn="GDN", kda="KDA", mla="MLA")
    values = {(r['model'], r['task']): (r['accuracy']['mean'], r['accuracy']['sd'])
              for r in data['groups']}
    values.update({(r['architecture'], r['task']): (r['accuracy'], r['sd'])
                   for r in data['quality_4090']})
    if expanded:
        labels.update(full_gqa="GQA", full_mqa="MQA", mamba="Mamba")
        values.update({(r['architecture'], r['task']): (r['accuracy'], r['sd'])
                       for r in data['quality_extension']})
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.4 if expanded else 5.2))
    for ax, (task, title) in zip(axes, TASKS.items()):
        ax.set_title(title, loc='left')
        ax.grid(axis='y', visible=False)
        ax.grid(axis='x', visible=True)
        ax.set_xlim(0, 130)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks(range(len(labels)), labels.values())
        ax.set_ylim(len(labels)-.5, -.5)
        ax.tick_params(length=0, pad=5)
        for i, arch in enumerate(labels):
            acc, sd = np.array(values[arch, task])*100
            ax.barh(i, acc, height=.54, color='#315674' if arch in MODELS else '#008376')
            ax.errorbar(acc, i, xerr=sd, color='#be4c13', capsize=3, linewidth=1.5)
            ax.text(127, i, f'{acc:.2f}'.replace('.', ','), va='center', ha='right', fontsize=9)
    fig.subplots_adjust(left=.07, right=.985, bottom=.16, top=.78, wspace=.28)
    fig.suptitle('Точность по целевым токенам, %', x=.025, y=.96, ha='left', fontsize=17, weight='bold')
    fig.text(.025, .04, ('Синим показаны пять исходных моделей, зелёным — шесть дополнительных. ' if expanded else
                         'Синим показаны пять исходных моделей, зелёным — три дополнительные. ') +
             'Отрезки показывают ±1 стандартное отклонение по трём запускам.', fontsize=9.5)
    fig.savefig(out/('recall_11.png' if expanded else 'recall_8.png'), dpi=145)
    plt.close(fig)


def extra_transfer(rows, out, *, extension=False):
    models = [('gdn', 'Gated DeltaNet', '#17344b', 'o'),
              ('kda', 'Kimi Delta Attention', '#008376', 's'),
              ('mla', 'MLA', '#bc4808', '^')]
    if extension:
        models = [('full_gqa', 'GQA', '#7056ac', 'o'),
                  ('full_mqa', 'MQA', '#b73765', 's'),
                  ('mamba', 'Mamba-1', '#4878b2', '^')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9))
    for ax, (task, title) in zip(axes, TASKS.items()):
        ax.set_title(title, loc='left')
        ax.set_ylim(-5, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        for arch, name, color, marker in models:
            data = sorted((r for r in rows if r['condition']=='paired' and r['task']==task
                           and r['arch']==arch), key=lambda r:r['length'])
            lengths = [r['length'] for r in data]
            acc = np.array([r['accuracy'] for r in data])*100
            sd = np.array([r['sd'] for r in data])*100
            ax.plot(lengths, acc, label=name, color=color, marker=marker, linewidth=2)
            ax.fill_between(lengths, acc-sd, acc+sd, color=color, alpha=.16, linewidth=0)
        ax.set_xscale('log', base=2)
        ax.set_xticks(lengths, [str(l) for l in lengths])
        ax.set_xlabel('Длина, токены')
    filename = 'transfer_extension.png' if extension else 'transfer_4090.png'
    finish(fig, out/filename, 'Как меняется точность при росте контекста, %',
           'Парный тест на RTX 4090, по 1 280 примеров. Линия — среднее по трём инициализациям, заливка — ±1 стандартное отклонение.')


def curve(ax, name, x, y, **opts):
    i = ARCH.index(name)
    return ax.plot(x, y, marker='o^sDvx+'[i], color=COLORS[name], label=NAMES[name],
                   ms=5, linewidth=1.8, linestyle='--' if i >= 5 else '-', **opts)


def axis(ax, lengths):
    ax.set_xscale('log',base=2)
    ax.set_xticks(lengths,[str(v) if v<1024 else f'{v//1024}k' for v in lengths])
    ax.set_xlabel('Длина контекста в токенах')


def gpu_figures(rows, out):
    by = {(r['mode'],r['batch'],r['arch'],r['length']):r for r in rows if default(r)}
    for metric, (unit, scale) in METRICS.items():
        for b in BATCH:
            lengths = [l for l in LENS if l*b<=131072]
            fig, axes = plt.subplots(1,3,figsize=(13.5,5.45))
            for ax, mode in zip(axes, MODES):
                for a in ARCH:
                    vals = [by.get((mode,b,a,l)) for l in lengths]
                    y = [r[metric]/scale if r and r['stable'] else np.nan for r in vals]
                    curve(ax,a,lengths,y)
                    if metric == 'latency_p50_ms':
                        bands = [[r[f'latency_p{n}_ms'] if r and r['stable'] else np.nan for r in vals]
                                 for n in (10,90)]
                        ax.fill_between(lengths,*bands,color=COLORS[a],alpha=.10)
                axis(ax, lengths)
                lo,hi = ax.dataLim.intervaly
                if lo>0 and np.isfinite(hi):
                    ax.set_yscale('log')
                    ticks = [a*(10.**k) for k in range(-2,10) for a in (1,2,3,5,7)
                             if .98*lo <= a*10.**k <= 1.02*hi]
                    if len(ticks)<3:
                        ticks = np.geomspace(lo,hi,4)
                    elif len(ticks)>7:
                        ticks = ticks[::2]
                    ax.set_yticks(ticks, [f'{t:,.2g}' if t<1 else f'{t:,.0f}'.replace(',', ' ') if t>5 else f'{t:.2g}' for t in ticks])
                    ax.minorticks_off()
                ax.set_title(LABELS[mode])
                ax.set_ylabel(unit)
            note = 'Полосы показывают p10–p90. ' if metric=='latency_p50_ms' else ''
            finish(fig,out/f'{metric}-b{b}.png',f'{unit}   /   B = {b}',
                   note+'Один слой, BF16, 16 голов по 64. Только стабильные точки. Логарифмические шкалы, 1k = 1 024 токена.')


def quality_figures(data,out):
    for name in ['convergence','transfer','budget']:
        fig, axes = plt.subplots(1,3,figsize=(13.5,5.65))
        for ax, (t, title) in zip(axes,TASKS.items()):
            for a in MODELS:
                if name=='convergence':
                    curves = np.array([r['curve'] for r in data['runs'] if r['task']==t and r['model']==a])*100
                    x,y,sd = np.arange(1,21),curves.mean(0),curves.std(0,ddof=1)
                    ax.set_xlabel('Эпоха')
                    ax.set_xticks([1,5,10,15,20])
                else:
                    rows = [r for r in data['transfer'] if r['task']==t and r['arch']==a and r['condition']=='paired']
                    x = [r['length'] for r in rows]
                    y = np.array([r['accuracy']*100 for r in rows])
                    sd = np.array([r['sd']*100 for r in rows])
                    if name=='budget':
                        state = rows[-1]['state_KiB']
                        ax.errorbar(state,y[-1],yerr=sd[-1],color=COLORS[a],marker='o^sDv'[ARCH.index(a)],
                                    capsize=4,label=NAMES[a],ms=8,alpha=.86)
                        ax.set_xscale('log', base=2)
                        ax.set_xlim(350,24000)
                        ax.set_xticks([512,1024,2048,4096,8192,16384],['0,5','1','2','4','8','16'])
                        ax.set_xlabel('Состояние двух слоёв, МиБ')
                        title_at = f'{title}, L = {x[-1]}'
                        continue
                    ax.set_xticks(range(len(x)),x)
                    x = np.arange(len(x))
                    ax.set_xlabel('Длина контекста в токенах')
                curve(ax,a,x,y)
                ax.fill_between(x,y-sd,y+sd,color=COLORS[a],alpha=.11)
            ax.set_title(title_at if name=='budget' else title)
            ax.set_ylim((-2,105) if t=='mqar' else
                        (-1,6) if name!='convergence' and t=='overwrite' else
                        (-2,35) if t=='overwrite' else (-2,85))
            if name!='convergence' and t=='overwrite':
                ax.set_ylim(-.2, max(2, ax.dataLim.ymax*1.25))
            elif ax.dataLim.ymax>ax.get_ylim()[1]:
                ax.set_ylim(top=ax.dataLim.ymax*1.08)
            ax.set_ylabel('Точность по токенам, %')
        title, note = {'convergence':('Точность на валидации в ходе обучения','20 эпох на RTX 4090.'),
                       'transfer':('Перенос на длинный контекст','Ответы фиксированы, позиции и отвлекающие токены меняются.'),
                       'budget':('Качество при разном объёме состояния','Расчёт полезных байтов для одной последовательности. Точки могут совпадать.')}[name]
        finish(fig,out/f'{name}.png',title, note+' Среднее ± одно стандартное отклонение по трём инициализациям.')


def cache_figure(rows,out):
    fig,axes = plt.subplots(1,2,figsize=(11,5.4))
    for ax,b in zip(axes,(1,4)):
        for i,(k,label) in enumerate([('fla','FLA'),('copy','Буфер и copy_'),('triton','Буфер и Triton')]):
            rr = [v for v in rows if v['batch']==b and v['variant']==k]
            ax.plot([v['length'] for v in rr],[v['step'] for v in rr],color=PALETTE[i],
                    label=label,marker='o^s'[i],lw=2)
        ax.set_title('B = '+str(b))
        axis(ax,[512,4096,16384,32768])
        ax.set_ylabel('Миллисекунды на шаг')
        ax.set_ylim(bottom=0)
    finish(fig,out/'cache.png','Обновление кеша MHA при генерации 128 токенов',
           'Медиана девяти серий с чередованием вариантов. Время слоя включает проекции и чтение истории.')


def overwrite_figure(rows, out):
    """Two protocols have different populations, so use separate axes with one scale."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, protocol, title, labels in [
        (axes[0], 'original', 'Исходный тест', ['0', '1-3', '4-7', '8+']),
        (axes[1], 'paired', 'Две записи одного ключа', ['0', '1', '3', '7', '15']),
    ]:
        for arch in MODELS:
            vals = {r['gap']: r['accuracy'] for r in rows
                    if r['arch'] == arch and r['protocol'] == protocol}
            curve(ax, arch, range(len(labels)), [100*vals[k] for k in labels])
        ax.set_title(title, loc='left', color='#17344b')
        ax.set_xticks(range(len(labels)), [k.replace('-', '–') for k in labels])
        ax.set_ylim(-2, 103)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel('Число записей после обновления', labelpad=9)
    axes[0].set_ylabel('Правильные ответы, %')
    finish(fig, out/'overwrite_distance.png', 'Как долго сохраняется новое значение ключа',
           'Слева 1 280 строк сгруппированы по расстоянию. Справа одни и те же 512 строк на каждой дистанции. Три инициализации, CPU, FP32.')
