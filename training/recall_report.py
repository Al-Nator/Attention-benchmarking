"""Audit and summarize the five-architecture recall experiment on 6c7f63c."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

MODELS = {"full_mha": "MHA", "swa": "SWA", "linear": "KLA", "gla": "GLA", "nsa": "NSA"}
TASKS = {"mqar": "MQAR", "overwrite": "Overwrite", "selective_copying": "Selective Copying"}
SEEDS = (42, 43, 44)
BASE = {"mqar": 1280/5120, "overwrite": 218/1280, "selective_copying": 2646/20480}
PROTOCOL = dict(width=1024, depth=2, batch=64, epochs=20, train_examples=12800,
                eval_examples=1280, lr=0.001, weight_decay=0.1, data_seed=100,
                gpu="NVIDIA GeForce RTX 4090", commit="6c7f63c4345b492f6acb5351ccdce75f33b3511d")
CONFIG = {"mqar": dict(vocab_size=256, seq_len=64, num_kv_pairs=4),
          "overwrite": dict(vocab_size=128, seq_len=65, num_keys=8),
          "selective_copying": dict(vocab_size=16, seq_len=256, num_tokens_to_copy=16)}


def verify_file(path, arch, task, seed, weights, *, original=True):
    def check(condition, message):
        if not condition:
            raise ValueError(f"{path.name}: {message}")

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    settings, epochs, end = rows[0]["settings"], rows[1:-1], rows[-1]
    expected = dict(PROTOCOL, architecture=arch, task=task, seed=seed, config=CONFIG[task])
    if not original:
        del expected['commit'], expected['gpu']
    check(expected.items() <= settings.items(), "settings mismatch")
    check([r['epoch'] for r in epochs] == list(range(1, 21)), "missing epochs")
    check(all(math.isfinite(r['train_loss']) for r in epochs), "training loss")
    check(min(epochs, key=lambda r: r["validation"]["loss"])["epoch"] == end["best_epoch"],
          "validation selection")
    for result in [r['validation'] for r in epochs] + [end["test"]]:
        check(math.isfinite(result["loss"]), "loss")
        check(0 <= result['exact_match'] <= result['accuracy'] <= 1, "accuracy")
        check(result["examples"] == 1280 and result["targets"] == int(1280 *
              {"mqar": 4, "overwrite": 1, "selective_copying": 16}[task]), "test size")
        if task == "overwrite":
            check(0 < result["changed_examples"] <= 1280 and
                  0 <= result["changed_accuracy"] <= 1, "changed examples")
    if task == "overwrite":
        check(end["test"]["changed_examples"] == 1255, "unexpected test subset")
    if weights:
        import torch
        state = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
        check(state["settings"] == settings and state["epoch"] == end["best_epoch"], "weights")
        check(sum(v.numel() for v in state["model"].values()) >= settings['parameters'],
              "missing tensors")
        check(all(torch.isfinite(v).all().item() for v in state["model"].values()), "NaN weights")
    return dict(model=arch, task=task, seed=seed, parameters=settings["parameters"],
                epoch=end["best_epoch"], **end["test"],
                curve=[r["validation"]["accuracy"] for r in epochs])


def audit(folder, weights, partial, *, original=True):
    runs = []
    for task in TASKS:
        for arch in MODELS:
            for seed in SEEDS:
                path = folder / f"{arch}-{task}-{seed}.jsonl"
                if partial and (not path.exists() or not path.with_suffix(".pt").exists()):
                    continue
                runs.append(verify_file(path, arch, task, seed, weights, original=original))
    if weights and not partial:
        sums = {}
        for line in (folder / 'SHA256SUMS').read_text().splitlines():
            sha, name = line.split()
            sums[name] = sha
        for row in runs:
            for ext in ("jsonl", "pt"):
                name = "{model}-{task}-{seed}.".format(**row) + ext
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sums[name]:
                    raise ValueError(f"SHA256 mismatch: {name}")
    return runs


def summary(runs):
    output = []
    for task in TASKS:
        for model in MODELS:
            group = [r for r in runs if r["task"] == task and r["model"] == model]
            if not group:
                continue
            entry = dict(task=task, model=model, parameters=group[0]["parameters"], n=len(group))
            for key in ["accuracy", "exact_match", "loss"] + (
                    ["changed_accuracy"] if task == "overwrite" else []):
                vals = [r[key] for r in group]
                entry[key] = dict(mean=statistics.mean(vals), sd=statistics.stdev(vals)
                                  if len(vals) > 1 else None, values=vals)
            output.append(entry)
    return output


def pct(x):
    return f"{100*x:.2f}".replace(".", ",")


def pm(metric):
    return f"{pct(metric['mean'])} ± {pct(metric['sd'])}"


def report(groups, runs):
    colors = ["#184680", "#008477", "#b2531b", "#9d3e78", "#6655c3"]
    content = ["""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Обучение пяти механизмов внимания</title>
<style>
*{box-sizing:border-box}body{max-width:1050px;margin:auto;padding:3vw;background:#f4f6f9;color:#142e44;
font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}h1{line-height:1.13;
font-size:clamp(29px,4vw,47px);letter-spacing:-.03em;margin:12px 0}h2{font-size:24px;
margin:0 0 8px}article{background:white;border:1px solid #dfe6eb;border-radius:14px;padding:22px;
margin:22px 0;break-inside:avoid}div{overflow:auto}table{border-collapse:collapse;width:100%;
font-size:15px;white-space:nowrap}td,th{padding:9px;text-align:right;border-bottom:1px solid #e6eaed}
th{font-weight:600}th:first-child,td:first-child{text-align:left}thead,small,p{color:#485f72}
strong{color:#033d46}summary{cursor:pointer;color:#115e71;margin:12px 0}header{font-weight:650;
letter-spacing:.1em;color:#08776b;font-size:13px}svg{width:100%;max-width:830px;display:block;
margin:auto}b{display:inline-block;margin-right:18px}mark{color:#005d50;background:#daf4ec;
border-radius:4px;padding:3px 6px}@media print{body{padding:0;background:white}details{display:none}
article{padding:10px}td,th{padding:6px}svg{max-height:210px}}
</style><header>ATTENTION BENCHMARKING  /  RECALL  /  6c7f63c</header>
<h1>Что запомнили пять моделей</h1>
<p>45 независимых обучений с нуля на RTX 4090. В таблице показана точность на тесте в процентах.
После знака ± указано выборочное стандартное отклонение по трём инициализациям в процентных пунктах.
Зелёным выделено наибольшее среднее в столбце. Само по себе оно не доказывает превосходства.</p>
<article><h2>Правильные ответы, %</h2><div><table><thead><tr><th>Механизм</th>
<th>MQAR</th><th>Overwrite</th><th>Selective Copying</th></tr></thead>"""]
    for model, label in MODELS.items():
        content.append(f"<tr><th>{label}</th>")
        for task in TASKS:
            relevant = [g for g in groups if g["task"] == task]
            score = next(g["accuracy"] for g in relevant if g["model"] == model)
            value = pm(score)
            if score["mean"] == max(g["accuracy"]["mean"] for g in relevant):
                value = f"<mark>{value}</mark>"
            content.append(f"<td>{value}</td>")
        content.append("</tr>")
    content.append("<tr><td>Последнее значение</td>" + "".join(
        f"<td>{pct(value)}</td>" for value in BASE.values()) + "</tr></table></div>"
        "<p>Простое правило без обучения всегда возвращает последнее значение исходных пар или "
        "повторяет последний содержательный токен перед маркером. Оно не учитывает ключ и порядок "
        "ответов. Для каждой задачи использованы те же тестовые примеры.</p></article>")
    descriptions = [
        "Найти значения четырёх ключей в контексте длиной 64. Полное совпадение требует всех четырёх верных ответов.",
        "Из 32 записей по 8 ключам вернуть последнее значение запрошенного ключа. В 1 255 из 1 280 примеров оно отличается от первого. Их точность показана отдельно.",
        "Из 256 позиций восстановить 16 токенов в исходном порядке. Полное совпадение требует всех 16 правильных токенов."]
    for (task, title), desc in zip(TASKS.items(), descriptions):
        extra, column = (("changed_accuracy", "После изменения") if task == "overwrite" else
                         ("exact_match", "Полное совпадение"))
        content.append(f"<article><h2>{title}</h2><p>{desc}</p><div><table><thead><tr>"
                       "<th>Механизм</th><th>Параметры, млн</th><th>Seed 42</th><th>43</th><th>44</th>"
                       f"<th>{column}, %</th></tr></thead>")
        for g in groups:
            if g["task"] == task:
                scores = "".join(f"<td>{pct(x)}</td>" for x in g["accuracy"]["values"])
                content.append(f"<tr><th>{MODELS[g['model']]}</th><td>{g['parameters']/1e6:.3f}</td>"
                               f"{scores}<td>{pm(g[extra])}</td></tr>")
        content.append('</table></div><p>Средняя точность на валидации по эпохам, %</p>')
        content.append("".join(f'<b style="color:{color}">● {label}</b>'
                               for color, label in zip(colors, MODELS.values())))
        content.append(f'<svg role="img" aria-label="{title}, валидация" viewBox="0 0 800 240" '
                       'font-size="14" fill="#43576b">')
        for y in range(0, 101, 25):
            pos = 210 - y * 1.9
            content.append(f'<path d="M45 {pos}h722" stroke="#dce4ec"/>'
                           f'<text x="35" y="{pos+5}" text-anchor="end">{y}</text>')
        for epoch in [1, 5, 10, 15, 20]:
            content.append(f'<text x="{45+38*(epoch-1)}" y="234" text-anchor="middle">{epoch}</text>')
        for color, model in zip(colors, MODELS):
            curves = [r["curve"] for r in runs if r["model"] == model and r["task"] == task]
            points = " ".join(f"{45+i*38},{210-statistics.mean(v)*190:.2f}"
                              for i, v in enumerate(zip(*curves)))
            content.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                           f'stroke-width="2.7"><title>{MODELS[model]}</title></polyline>')
        content.append('</svg><details><summary>Эпохи выбранных весов и потери на тесте</summary>'
                       '<div><table><tr><th>Механизм</th><th>Seed</th><th>Эпоха</th><th>Test loss</th></tr>')
        for r in runs:
            if r["task"] == task:
                content.append(f"<tr><td>{MODELS[r['model']]}</td><td>{r['seed']}</td>"
                               f"<td>{r['epoch']}</td><td>{r['loss']:.5f}</td></tr>")
        content.append("</table></div></details></article>")
    content.append("""<article><h2>Как сравнивали</h2>
<p>Все модели имеют два блока шириной 1 024. Это минимальная общая ширина с NSA в данном проекте.
Число параметров разное. KLA соответствует linear с картой признаков ELU. В SWA четыре KV-головы,
у MHA их 16. Окно SWA и локальное окно NSA равны 512, что больше любой последовательности в эксперименте.
По этим результатам нельзя оценить эффект обрезания длинного контекста.</p>
<p>Обучение на 12 800 примерах, валидация и тест по 1 280. Наборы фиксированы для всех повторов
одной задачи (seed 100, 101 и 102). Разброс отражает смену инициализации при одинаковых данных.
AdamW с начальным шагом 0,001 и weight decay 0,1. Косинусное снижение шага, 20 эпох, батч 64,
веса FP32, вычисления BF16. Для теста взята эпоха с минимальными потерями на валидации.</p>
<p>Измерялось качество. Задания выполнялись параллельно, поэтому время эпох нельзя использовать для сравнения скорости.</p></article></html>""")
    return "".join(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/recall-6c7f63c"))
    parser.add_argument("--weights", action="store_true", help="Verify checkpoints and SHA256SUMS")
    parser.add_argument("--partial", action="store_true", help="Only check available jobs and print")
    args = parser.parse_args()
    runs = audit(args.folder, args.weights, args.partial)
    groups = summary(runs)
    print(f"{len(runs)} / 45")
    for g in groups:
        print(g['task'], MODELS[g['model']], *(round(x*100, 3) for x in g["accuracy"]["values"]))
    if not args.partial:
        (args.folder / "summary.json").write_text(json.dumps(
            dict(protocol=PROTOCOL, tasks=CONFIG, last_value=BASE, groups=groups, runs=runs),
            indent=2) + "\n")
        (args.folder / "report.html").write_text(report(groups, runs))


if __name__ == "__main__":
    main()
