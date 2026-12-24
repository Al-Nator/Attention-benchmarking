"""Audit one physical GPU and join the held-out results of all four training cohorts."""
import argparse
import csv
import json
from pathlib import Path

from benchmarks import confirmation_report, extra_report
from benchmarks.study_data import require, transfer, verify_manifest
from benchmarks.unified import ARCHS, MODES, RNN, grid
from training.recall_report import MODELS, PROTOCOL, SEEDS, TASKS, verify_file

LABELS = dict(full_mha="MHA", full_gqa="GQA", full_mqa="MQA", swa="SWA", nsa="NSA",
              mla="MLA", linear="KLA", gla="GLA", gdn="GDN", kda="KDA", mamba="Mamba",
              flashrnn="FlashRNN", pararnn="ParaRNN")
TITLES = ["Прямой и обратный проход", "Обработка префикса", "Один новый токен"]


def archive(root):
    """Select only training logs from the previous series, never prior timings."""
    return [
        (root/"recall-6c7f63c", tuple(MODELS), PROTOCOL["commit"], extra_report.DEVICE),
        (root/"extra-4090/recall/main", extra_report.ARCHS[:3],
         extra_report.REVISION, extra_report.DEVICE),
        (root/"confirmation-4090/recall/main", confirmation_report.COHORT,
         confirmation_report.REVISION, extra_report.DEVICE)
    ]


def logs(cohorts, weights):
    runs = []
    for folder, models, commit, gpu in cohorts:
        extra_report.verify_hashes(folder, weights=weights, cohort=models)
        for model in models:
            for task in TASKS:
                for seed in SEEDS:
                    path = folder / f"{model}-{task}-{seed}.jsonl"
                    with path.open() as f:
                        config = json.loads(next(f))["settings"]
                    require((config["gpu"], config["commit"]) == (gpu, commit)
                            and not config.get("validation_only", False), path)
                    run = verify_file(path, model, task, seed, weights, original=False)
                    run.pop("curve")
                    runs.append(dict(**run, gpu=gpu, commit=commit))
    return runs


def sample(row, job, meta):
    extra_report.validate(row, job, False)
    env = f"{meta['gpu']}:torch-{meta['torch']}:cuda-{meta['cuda']}"
    require(row["device_uuid"] == meta["uuid"] and row["environment_id"] == env
            and row["gpu"] == meta["gpu"] and row["commit"] == meta["commit"]
            and row["warmup"] == 30 and row["peak_allocated_bytes"] > 0, job)
    if job[0] in RNN and job[1] != "forward_backward":
        require(row["state_logical_bytes"] == 4096 * job[2], job)
    fields = ("architecture", "mode", "B", "backend", "gpu", "num_parameters",
              "latency_p10_ms", "latency_p50_ms", "latency_p90_ms", "throughput_tokens_s",
              "peak_allocated_bytes", "incremental_peak_bytes", "state_logical_bytes",
              "state_allocated_bytes", "workspace_bytes", "spread", "stable")
    return dict(length=job[-1], **{k: row[k] for k in fields})


def audit(root, base, weights=False):
    meta = json.loads((base/"manifest.json").read_text())
    require("A100" in meta["gpu"] and len(meta["uuid"]) == 16, "expected A100")
    expected = {"manifest.json", "packages.txt", "checks.txt", "recall/main/SHA256SUMS"}
    expected.update("layers/{}-{}-b{}-l{}.json".format(*job) for job in grid())
    expected.update(f"transfer-cuda/{a}-{t}-{s}.json" for a in RNN for t in TASKS for s in SEEDS)
    sums = base / "SHA256SUMS"
    require({line.split()[1] for line in sums.read_text().splitlines()} == expected
            and verify_manifest(base, sums) == len(expected), "unified inventory")
    require("8 passed," in (base/"checks.txt").read_text(), "GPU checks")
    layers = []
    for job in grid():
        path = base/"layers"/("{}-{}-b{}-l{}.json".format(*job))
        layers.append(sample(json.loads(path.read_text()), job, meta))
    new = logs([(base/"recall/main", RNN, meta["commit"], meta["gpu"])], weights)
    runs = logs(archive(root), weights) + new
    require(len(runs) == 117 and {r["model"] for r in runs} == set(ARCHS) == set(LABELS),
            "training coverage")
    quality = extra_report.summary(runs, LABELS)
    for row in quality:
        group = [r for r in runs if (r["model"], r["task"]) == (row["architecture"], row["task"])]
        require(len(group) == 3 and len({r["parameters"] for r in group}) == 1, row)
        row.update(gpu=group[0]["gpu"], **{f"seed{r['seed']}": r["accuracy"] for r in group})
    stress, controls = transfer_checks(base, new)
    data = dict(layers=layers, quality=quality, runs=runs, transfer_rnn=stress)
    if controls:
        data["sequential_control"] = controls
    if any(not r["stable"] for r in layers):
        data["repeat"] = repeats(base, meta)
    return data


def transfer_checks(base, runs):
    """Exclude any non-finite parallel condition from the three-seed comparison."""
    groups = transfer(base, runs)
    exclude, controls = set(), []
    for r in runs:
        file = base / "transfer-cuda" / "{model}-{task}-{seed}.json".format(**r)
        for obs in json.loads(file.read_text()):
            if "evaluation" in obs or "parallel_invalid_examples" in obs:
                require(obs["architecture"] == "pararnn" and obs["condition"] == "paired"
                        and obs["evaluation"] == "sequential" and obs["sequential_batch"] == 256
                        and 0 < obs["parallel_invalid_examples"] <= obs["examples"], file)
                exclude.add((obs["architecture"], obs["task"], obs["condition"], obs["length"]))
                controls.append({k: obs[k] for k in ("architecture", "task", "length", "seed",
                                 "parallel_invalid_examples", "examples", "evaluation", "accuracy")})
    return [g for g in groups if (g["arch"], g["task"], g["condition"], g["length"])
            not in exclude], controls


def repeats(base, meta):
    from benchmarks.unified_repeat import selected

    folder = base / "repeat"
    manifest = folder / "SHA256SUMS"
    jobs = list(selected(base))
    require({line.split()[1] for line in manifest.read_text().splitlines()} == {j[2] for j in jobs}
            and verify_manifest(folder, manifest) == len(jobs), "repeat inventory")
    rows = []
    for job, first, filename in jobs:
        raw = json.loads((folder/filename).read_text())
        record = sample(raw, job, meta)
        require(raw["independent_repeat"] and raw["backend"] == first["backend"], job)
        record.update(first_p50_ms=first["latency_p50_ms"], first_spread=first["spread"],
                      change_pct=100*(record["latency_p50_ms"]/first["latency_p50_ms"] - 1))
        rows.append(record)
    return rows


def save_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plots(out, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import numpy as np

    ink, gray = "#142f41", "#43586b"
    cmap = LinearSegmentedColormap.from_list("ocean", ["#edf7f4", "#96d4c6", "#167e81", "#093a55"])
    shapes = sorted({(b, n) for _, _, b, n in grid()})
    labels = [f"{b} × {n:,}".replace(",", " ") for b, n in shapes]
    index = {(r["architecture"], r["mode"], r["B"], r["length"]): r for r in data["layers"]}

    def render(name, title, caption, panels, ticks, values, show, note, logscale=True):
        fig, axes = plt.subplots(1, len(panels), figsize=(16, 8.5), squeeze=False)
        fig.subplots_adjust(left=.112, right=.985, bottom=.125, top=.765, wspace=.06)
        fig.text(.028, .925, title, color=ink, size=22, weight="bold")
        fig.text(.029, .871, caption, size=13, color=gray)
        for column, panel in enumerate(panels):
            ax = axes[0, column]
            ax.set_title(panel, color=ink, size=13, weight="bold", pad=10)
            cells = [[values(a, column, j) for j in range(len(ticks))] for a in LABELS]
            val = np.array([[s[0] for s in row] for row in cells])
            if logscale:
                val = np.log2(val)
                val = (val-val.min()) / max(1e-8, val.max()-val.min())
            ax.imshow(val, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="none")
            ax.set_xticks(range(len(ticks)), ticks, fontsize=10, color=gray)
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(LABELS)), list(LABELS.values()) if not column else [],
                          fontsize=12, color=ink)
            ax.set_xticks(np.arange(len(ticks)+1)-.5, minor=True)
            ax.set_yticks(np.arange(len(LABELS)+1)-.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=1.6)
            ax.tick_params(which="both", length=0, pad=6)
            ax.spines[:].set_visible(False)
            for i, row in enumerate(cells):
                for j, cell in enumerate(row):
                    ax.text(j, i, show(*cell), color="white" if val[i,j] >= .61 else ink,
                            ha="center", va="center", size=11)
        fig.text(.03, .048, note, size=11, color=gray)
        fig.savefig(out/f"{name}.png", dpi=155, facecolor="white")
        plt.close(fig)

    for name, title, metric, scale in [
        ("speed", "Время одного слоя на A100 SXM  ·  медиана, мс", "latency_p50_ms", 1),
        ("memory", "Пиковая память одного слоя на A100 SXM  ·  МиБ", "peak_allocated_bytes", 2**20)
    ]:
        def point(a, c, j):
            row = index[(a, MODES[c], *shapes[j])]
            return row[metric]/scale, name == "speed" and not row["stable"]

        def display(x, flag):
            return (f"{x:.3f}" if x < 1 else f"{x:.2f}" if x < 10 else f"{x:.1f}") + ("*" if flag else "")

        note = ("* Разброс медиан серий превышает 10%. Время шага декодирования исключает подготовку префикса."
                if name == "speed" else
                "Пик включает веса, входы и рабочие тензоры PyTorch. Объём состояния выделен в отдельной таблице.")
        render(name, title, "Батч × длина контекста   /   Темнее означает большее значение. "
               "Логарифмическая шкала своя для каждого режима.", TITLES, labels, point, display, note)

    quality = {(r["architecture"], r["task"]): r for r in data["quality"]}

    def accuracy(a, c, j):
        r = quality[a, list(TASKS)[c]]
        return r["accuracy"], r["sd"]

    render("quality", "Точность на отложенных данных  ·  %", "Три инициализации на задачу   /   "
           "Среднее ± стандартное отклонение   /   Темнее означает выше точность.",
           list(TASKS.values()), ["1 280 примеров"], accuracy,
           lambda x, sd: f"{100*x:.2f} ± {100*sd:.2f}",
           "FlashRNN и ParaRNN обучены на A100, остальные модели на RTX 4090. "
           "Ширина и глубина общие, число параметров различается.", False)


def html(out, data, meta):
    import base64

    def img(name):
        return "data:image/png;base64," + base64.b64encode((out/f"{name}.png").read_bytes()).decode()

    unstable = sum(not r["stable"] for r in data["layers"])
    parts = ["""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>13 архитектур на одной A100</title>
<style>
body{font:17px/1.5 system-ui,sans-serif;color:#142f41;background:#f1f5f6;margin:0}
main{max-width:1230px;margin:auto;padding:2vw}h1{font-size:clamp(28px,4vw,48px);margin:8px 0}
h2{font-size:24px}p{max-width:90ch}img{display:block;width:100%;margin:1em 0}
a{color:#006e71}nav{display:flex;flex-wrap:wrap;gap:25px}select{font:inherit;padding:.25em}
section{background:white;border-radius:12px;padding:1.6em;margin-top:1.4em;overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:.45em;border-bottom:1px solid #dfe9ec;white-space:nowrap}
td:first-child,th:first-child{text-align:left}tr:hover{background:#edf7f4}
small{color:#43586b}.flag{color:#a34c0d}
</style><main><small>ИТМО &nbsp; / &nbsp; ATTENTION BENCHMARKING</small>
<h1>13 архитектур на одной A100</h1>
<nav><a href="#compare">Сравнение</a><a href="#speed">Скорость</a>
<a href="#memory">Память</a><a href="#quality">Качество</a><a href="#how">Методика</a></nav>
<section id="compare"><h2>Сколько стоит один проход слоя</h2>
<p>Выберите режим и размер входа. За единицу принята скорость MHA при том же входе.
Значение 2× означает, что слой справился вдвое быстрее.</p>
<select aria-label="Режим" id="mode"><option value="prefill">Префикс</option>
<option value="decode">Следующий токен</option><option value="forward_backward">Прямой и обратный</option></select>
<select aria-label="Батч и контекст" id="size">"""]
    for b, l in sorted({(b, n) for _, _, b, n in grid()}):
        selected = " selected" if (b,l) == (1,16384) else ""
        parts.append(f'<option value="{b},{l}"{selected}>B = {b} · L = {l}</option>')
    parts.append("""</select><table><thead><tr><th>Модель</th><th>p50, мс</th><th>p10–p90, мс</th>
<th>К MHA</th><th>Токенов/с</th><th>Пик, МиБ</th><th>Состояние, КиБ</th></tr></thead>
<tbody id="rows"></tbody></table>""")
    parts.append(f'<p class="flag">* Разброс медиан выше 10% у {unstable} из 195 замеров. '
                 'Малые различия в этих случаях ненадёжны.</p></section>')
    if "repeat" in data:
        remaining = sum(not r["stable"] for r in data["repeat"])
        parts.append(f'<section><h2>Проверка устойчивости</h2><p>Повторили все {unstable} '
                     f'нестабильных измерений. Выше порога остались {remaining}. '
                     'В таблице сохранены первые измерения.</p><table><thead><tr>'
                     '<th>Слой</th><th>Режим</th><th>Батч × длина</th><th>Было, мс</th>'
                     '<th>Повтор, мс</th><th>Разброс повтора</th></tr></thead><tbody>')
        for r in data["repeat"]:
            parts.append(f'<tr><td>{LABELS[r["architecture"]]}</td><td>{TITLES[MODES.index(r["mode"])]}</td>'
                         f'<td>{r["B"]} × {r["length"]}</td><td>{r["first_p50_ms"]:.3f}</td>'
                         f'<td>{r["latency_p50_ms"]:.3f}</td><td>{100*r["spread"]:.1f}%</td></tr>')
        parts.append('</tbody></table></section>')
    if "sequential_control" in data:
        parts.append('<section><h2>Где параллельная GRU дала сбой</h2><p>На удлинённых входах ParaRNN '
                     'вернула нечисловые значения. Каждую затронутую выборку целиком пересчитали пошагово '
                     'с теми же весами. Эти контрольные результаты исключены из основного сравнения.</p>'
                     '<table><thead><tr><th>Задача</th><th>Инициализация</th><th>Длина</th>'
                     '<th>Примеров со сбоем</th><th>Пошаговая точность</th></tr></thead><tbody>')
        for r in data["sequential_control"]:
            parts.append(f'<tr><td>{TASKS[r["task"]]}</td><td>{r["seed"]}</td><td>{r["length"]}</td>'
                         f'<td>{r["parallel_invalid_examples"]} из {r["examples"]}</td>'
                         f'<td>{100*r["accuracy"]:.2f}%</td></tr>')
        parts.append('</tbody></table></section>')
    for name, title in zip(("speed", "memory", "quality"), ("Скорость","Память","Качество")):
        parts.append(f'<section id="{name}"><img alt="{title}" src="{img(name)}"></section>')
    parts.append(f"""<section id="how"><h2>Что именно измеряли</h2>
<p>{meta['gpu']} · PyTorch {meta['torch']} · CUDA {meta['cuda']} · версия {meta['commit'][:8]}.</p>
<p>Ширина слоя 1024. Вход и выход BF16. ParaRNN считает диагональную GRU в FP32.
FlashRNN использует LSTM с 16 головами. Эти реализации различаются и ячейкой, и алгоритмом.
Из результатов нельзя выделить вклад одного только распараллеливания.</p>
<p>30 прогревов, затем 3 серии по 30 повторов с CUDA Events. Время обратного прохода
включает прямой проход, без шага оптимизатора. Для каждого шага генерации заново
готовили префикс вне таймера. Состояние приведено для всего батча без временных буферов.
Пик включает тензоры, которые выделяет PyTorch.</p>
<p>117 обучений с нуля. Два слоя, по 20 эпох, 12 800 обучающих примеров, три инициализации,
одна разбивка данных. Лучшую эпоху выбирали по минимуму ошибки на валидации.
Точность считается по целевым токенам. Размер моделей и внутренние операции различаются.
Синтетические задачи проверяют отдельные свойства памяти, по ним нельзя судить о качестве языковых моделей.</p>
</section></main><script>const data={json.dumps(data["layers"])}, labels={json.dumps(LABELS)};""")
    parts.append("""const mode=document.querySelector('#mode'),size=document.querySelector('#size');
function render(){
  const rows=data.filter(x=>x.mode===mode.value && [x.B,x.length].join(',')===size.value);
  const ref=rows.find(x=>x.architecture==='full_mha').latency_p50_ms;
  document.querySelector('#rows').innerHTML=rows.sort((a,b)=>a.latency_p50_ms-b.latency_p50_ms)
    .map(x=>'<tr><td>'+labels[x.architecture]+(x.stable?'':' *')+'</td><td>'+
      x.latency_p50_ms.toFixed(3)+'</td><td>'+x.latency_p10_ms.toFixed(3)+'–'+
      x.latency_p90_ms.toFixed(3)+'</td><td>'+(ref/x.latency_p50_ms).toFixed(2)+'×</td><td>'+
      Math.round(x.throughput_tokens_s).toLocaleString('ru-RU')+'</td><td>'+
      (x.peak_allocated_bytes/1048576).toFixed(1)+'</td><td>'+
      (x.state_logical_bytes===null?'—':(x.state_logical_bytes/1024).toFixed(1))+'</td></tr>').join('');
}
mode.onchange=size.onchange=render;render();</script></html>""")
    (out/"index.html").write_text("".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--base", type=Path, default=Path("results/unified-a100"))
    parser.add_argument("--output", type=Path, default=Path("results/unified"))
    parser.add_argument("--weights", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = audit(args.root, args.base, args.weights)
    print({name: len(rows) for name, rows in data.items()})
    if not args.check_only:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, rows in data.items():
            save_table(args.output/f"{name}.csv", rows)
        plots(args.output, data)
        html(args.output, data, json.loads((args.base/"manifest.json").read_text()))


if __name__ == "__main__":
    main()
