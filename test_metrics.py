"""Timing metadata for inference adapters and the dataset results table."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


ACCURACY_METRICS = ("top1", "top5", "mAP50", "mAP50_95")
DATASETS = {"cnv": "CIFAR-10 test", "resnet18": "CIFAR-10 test",
            "yolov8n": "COCO val2017", "deit-tiny": "ImageNet val"}


@dataclass(frozen=True)
class InferenceResult:
    """An adapter's output and optional timing sampled from the circuit."""

    output: Any
    latency_cycles: int | None = None
    frame_interval_cycles: int | None = None
    clock_mhz: float | None = None


def format_value(value, scale=1, suffix=""):
    return "—" if value is None else f"{value * scale:.4g}{suffix}"


def dataset_table(report):
    rows = [
        "# Результаты тестов",
        "",
        f"Выборка — `{report['scope']}`. "
        "`smoke` означает пробный запуск на части датасета.",
        "",
        "| Модель | Датасет | Вариант / среда | Статус | Кадров | Top‑1 | Top‑5 | mAP50 | mAP50–95 | p50 / p95, мс | FPS вызова | FPS прогона | Прогон, с |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    circuit = []
    for name, case in report["tests"].items():
        if name.endswith("-reference"):
            continue
        model, _, variant = name.rpartition("-")
        if model not in DATASETS:
            continue
        metrics = case.get("metrics", {}) if case["status"] == "passed" else {}
        status = case["status"]
        if case.get("file"):
            status = f"[{status}]({Path(case['file']).name})"
        backend = metrics.get("backend")
        backend_label = f"{variant} / {backend}" if backend else variant
        scores = [format_value(metrics.get(metric), 100, "%")
                  if metrics.get(metric, -1) >= 0 else "—" for metric in ACCURACY_METRICS]
        latency = " / ".join(format_value(metrics.get(key)) for key in ("latency_p50_ms", "latency_p95_ms"))
        rows.append("| " + " | ".join([
            model, DATASETS[model], backend_label, status, str(metrics.get("images", "—")), *scores, latency,
            format_value(metrics.get("runner_fps")), format_value(metrics.get("wall_fps")),
            format_value(metrics.get("wall_seconds")),
        ]) + " |")
        if "latency_cycles_mean" in metrics or "frame_interval_cycles_mean" in metrics:
            circuit.append("| " + " | ".join([model, backend_label, *[
                format_value(metrics.get(key)) for key in (
                    "latency_cycles_mean", "latency_cycles_samples", "frame_interval_cycles_mean",
                    "frame_interval_cycles_samples", "circuit_clock_mhz", "estimated_circuit_fps",
                )
            ]]) + " |")
    rows += [
        "",
        "FPS вызова учитывает время получения выхода от выбранной среды. FPS прогона также "
        "учитывает загрузку и подготовку изображений, обработку выходов и расчёт метрик. "
        "Строка XSIM показывает скорость работы симулятора на ПК.",
    ]
    if circuit:
        rows += [
            "", "## Такты схемы", "",
            "| Модель | Среда | Задержка, тактов | Замеров задержки | Интервал, тактов/кадр | Замеров интервала | Частота, МГц | Расчётные FPS схемы |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *circuit, "",
            "Расчётные FPS равны частоте в Гц, делённой на средний измеренный интервал между "
            "кадрами. Частоту для этого расчёта задаёт адаптер. Фактические FPS платы требуют аппаратного измерения.",
        ]
    if report["comparisons"]:
        rows += ["", "## Изменение точности относительно исходной модели", "",
                 "| Модель | Сравнение | Метрика | Разница, п. п. |",
                 "| --- | --- | --- | ---: |"]
        for model, variants in report["comparisons"].items():
            for variant, metrics in variants.items():
                for name, value in metrics.items():
                    rows.append(f"| {model} | {variant.removesuffix('_minus_original_pp')} | {name} | {value:+.4g} |")
    return "\n".join(rows) + "\n"
