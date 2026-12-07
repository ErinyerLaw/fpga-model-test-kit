#!/usr/bin/env python3
"""Evaluate one exported graph or an explicitly supplied inference adapter."""

import argparse
import importlib
import json
from math import isclose, isfinite
from operator import index
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from test_metrics import InferenceResult


ROOT = Path(__file__).resolve().parent
SHAPES = {"cnv": ((1, 3, 32, 32), (1, 10)), "resnet18": ((1, 3, 32, 32), (1, 10)),
          "yolov8n": ((1, 3, 640, 640), (1, 84, 8400)), "deit-tiny": ((1, 196, 768), (1, 1000))}


def build_runner(model, variant, adapter=None):
    models = ROOT / "models" / model
    if adapter:
        module, separator, function = adapter.partition(":")
        if not separator or not module or not function:
            raise ValueError("--runner must be a module:callable")
        return getattr(importlib.import_module(module), function), f"adapter:{adapter}"
    if model == "deit-tiny":
        raise ValueError("DeiT-Tiny requires --runner for the HG-PIPE HLS/RTL interface")
    if model == "yolov8n" and variant == "original":
        import onnxruntime as ort
        path = models / "original.onnx"
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        output = session.get_outputs()[0].name
        return lambda sample: session.run([output], {name: sample})[0], path.name
    sys.path.insert(0, str(ROOT / "runtime"))
    os.environ.setdefault("FINN_ROOT", str(ROOT / "runtime"))
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.custom_op.registry import getCustomOp
    from qonnx.transformation.infer_shapes import InferShapes
    from finn.core.onnx_exec import execute_onnx
    if model == "yolov8n":
        sys.path.insert(0, str(ROOT / "tools"))
        from finn_yolo_activation import register_hls_activation
        register_hls_activation()
        path = models / "dataflow-parent.onnx"
        graph = ModelWrapper(str(path))
        child, = graph.get_nodes_by_op_type("StreamingDataflowPartition")
        getCustomOp(child).set_nodeattr("model", str(models / "folded-software.onnx"))
        label = "folded-software.onnx"
    else:
        filename = "software-before-hardware.onnx" if variant == "adapted" else "original.onnx"
        if model == "cnv" and variant == "original":
            # The original export omitted the declaration for onnx.brevitas.
            filename = "compiler-input.onnx"
        path = models / filename
        graph = ModelWrapper(str(path))
        if not graph.check_all_tensor_shapes_specified():
            graph = graph.transform(InferShapes())
        label = path.name
    inp, out = graph.get_first_global_in(), graph.get_first_global_out()
    return lambda sample: execute_onnx(graph, {inp: sample.astype(np.float32, copy=False)})[out], label


def cifar_preprocess(image, model, variant):
    sample = image[None].astype(np.float32) / np.float32(255)
    if model == "resnet18":
        mean = np.array([0.491, 0.482, 0.447], dtype=np.float32)[None, :, None, None]
        std = np.array([0.247, 0.243, 0.262], dtype=np.float32)[None, :, None, None]
        sample = (sample - mean) / std
        if variant == "adapted":
            sample = np.rint(sample * 4096).astype(np.int16)
    return sample


def cifar_batches(path, model, variant, limit):
    path = path / "test_batch.bin" if path.is_dir() else path
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != 10_000 * 3073:
        raise ValueError(f"{path} must be the CIFAR-10 binary test_batch.bin with 10,000 records")
    rows = raw.reshape(-1, 3073)
    if rows[:, 0].max() > 9:
        raise ValueError("CIFAR-10 contains an invalid test class")
    for row in rows[:limit]:
        yield cifar_preprocess(row[1:].reshape(3, 32, 32), model, variant), int(row[0])


def imagenet_batches(manifest, limit):
    count = 0
    seen = set()
    for raw in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip():
            continue
        entry = json.loads(raw)
        name = entry["image"]
        if name in seen:
            raise ValueError(f"Duplicate ImageNet image {name}")
        seen.add(name)
        label = entry["label"]
        if type(label) is not int or not 0 <= label < 1000:
            raise ValueError(f"Invalid ImageNet logit index for {name}")
        path = manifest.parent / entry["input"]
        values = np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.fromfile(path, dtype="<i8")
        if values.size != 196 * 768 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Expected one quantized HG-PIPE input of 196 × 768 integer values: {path}")
        if values.min() < -128 or values.max() > 127:
            raise ValueError(f"HG-PIPE PATCH_EMBED expects signed 8-bit values: {path}")
        yield values.reshape(1, 196, 768).astype(np.int8, copy=False), label
        count += 1
        if limit is not None and count == limit:
            break
    if limit is None and count != 50_000:
        raise ValueError("Use all 50,000 ImageNet validation samples, or set --limit for a smoke run")


def measured_inference(runner, sample, model, timings=None):
    input_shape, output_shape = SHAPES[model]
    if sample.shape != input_shape:
        raise ValueError(f"Input has shape {sample.shape}, expected {input_shape}")
    start = perf_counter()
    result = runner(sample)
    if not isinstance(result, InferenceResult):
        result = InferenceResult(result)
    output = np.asarray(result.output)
    duration = perf_counter() - start
    if output.shape != output_shape or not np.isfinite(output).all():
        raise ValueError(f"Invalid output {output.shape}, expected finite {output_shape}")
    if timings is not None:
        timings.record(duration, result)
    return output, duration


class InferenceTimings:
    def __init__(self):
        self.seconds = []
        self.latencies = []
        self.intervals = []
        self.clock_mhz = None

    def record(self, elapsed, result):
        self.seconds.append(elapsed)
        for value, samples in ((result.latency_cycles, self.latencies),
                               (result.frame_interval_cycles, self.intervals)):
            if value is not None:
                if isinstance(value, (bool, np.bool_)):
                    raise ValueError("Adapter cycle counts must be positive integers")
                cycles = index(value)
                if cycles < 1:
                    raise ValueError("Adapter cycle counts must be positive integers")
                samples.append(cycles)
        if result.clock_mhz is not None:
            clock = float(result.clock_mhz)
            if not isfinite(clock) or clock <= 0:
                raise ValueError("Adapter clock_mhz must be finite and positive")
            if self.clock_mhz is not None and not isclose(clock, self.clock_mhz):
                raise ValueError("Adapter clock changed during this evaluation")
            self.clock_mhz = clock

    def metrics(self, wall_seconds):
        runner_seconds = sum(self.seconds)
        count = len(self.seconds)
        p50, p95 = np.percentile(self.seconds, (50, 95)) * 1000
        metrics = dict(runner_seconds=runner_seconds, runner_fps=count / runner_seconds,
                       wall_seconds=wall_seconds, wall_fps=count / wall_seconds,
                       latency_mean_ms=1000 * runner_seconds / count,
                       latency_p50_ms=float(p50), latency_p95_ms=float(p95))
        if self.latencies:
            metrics.update(latency_cycles_mean=sum(self.latencies) / len(self.latencies),
                           latency_cycles_samples=len(self.latencies))
        if self.intervals:
            metrics.update(frame_interval_cycles_mean=sum(self.intervals) / len(self.intervals),
                           frame_interval_cycles_samples=len(self.intervals))
        if self.clock_mhz is not None:
            metrics["circuit_clock_mhz"] = self.clock_mhz
            if self.intervals:
                metrics["estimated_circuit_fps"] = 1e6 * self.clock_mhz / metrics["frame_interval_cycles_mean"]
        return metrics


def classify(samples, runner, model, timings, progress_every=0):
    count, top1, top5 = 0, 0, 0
    for sample, target in samples:
        output, _ = measured_inference(runner, sample, model, timings)
        ranking = np.argsort(-output[0].astype(np.float64), kind="stable")[:5]
        count += 1
        top1 += int(ranking[0] == target)
        top5 += int(target in ranking)
        if progress_every and count % progress_every == 0:
            print(f"Progress: {count} images", flush=True, file=sys.stderr)
    if count == 0:
        raise ValueError("No inputs were evaluated")
    return dict(images=count, top1=top1 / count, top5=top5 / count)


def coco_eval(dataset, annotations, limit, runner, conf, iou, timings, progress_every=0):
    import cv2
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(annotations))
    categories = sorted(gt.getCatIds())
    if len(categories) != 80:
        raise ValueError("Use COCO detection annotations with the official 80 categories")
    ids = sorted(gt.getImgIds())[:limit]
    if not ids or (limit is None and len(ids) != 5000):
        raise ValueError("Use all 5000 val2017 images, or set --limit for a smoke run")
    detections = []
    for image_number, info in enumerate(gt.loadImgs(ids), 1):
        with Image.open(dataset / info["file_name"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"Image shape differs from COCO annotations: {info['file_name']}")
        scale = min(640 / w, 640 / h)
        scaled_w, scaled_h = round(w * scale), round(h * scale)
        left, top = (640 - scaled_w) // 2, (640 - scaled_h) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[top:top + scaled_h, left:left + scaled_w] = cv2.resize(rgb, (scaled_w, scaled_h))
        sample = canvas.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255)
        output, _ = measured_inference(runner, sample, "yolov8n", timings)
        output = output[0].T
        valid_boxes = (output[:, 2] > 0) & (output[:, 3] > 0)
        positions, classes = np.where((output[:, 4:] >= conf) & valid_boxes[:, None])
        image_result = []
        for cls in np.unique(classes):
            index = positions[classes == cls]
            centers = output[index, :4]
            scores = output[index, 4 + cls].astype(float)
            boxes = centers.copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf, iou)
            for pick in np.asarray(keep, dtype=int).reshape(-1)[:300]:
                x, y, bw, bh = boxes[pick]
                x0, x1 = np.clip(np.array([x, x + bw]) / scale - left / scale, 0, w)
                y0, y1 = np.clip(np.array([y, y + bh]) / scale - top / scale, 0, h)
                if x1 > x0 and y1 > y0:
                    image_result.append(dict(image_id=info["id"], category_id=categories[cls],
                                              bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                                              score=float(scores[pick])))
        image_result.sort(key=lambda result: result["score"], reverse=True)
        detections.extend(image_result[:300])
        if progress_every and image_number % progress_every == 0:
            print(f"Progress: {image_number}/{len(ids)} images", flush=True, file=sys.stderr)
    if detections:
        predictions = gt.loadRes(detections)
    else:
        predictions = COCO()
        predictions.dataset = dict(images=gt.loadImgs(ids), categories=gt.loadCats(categories), annotations=[])
        predictions.createIndex()
    evaluation = COCOeval(gt, predictions, "bbox")
    evaluation.params.imgIds = ids
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    return dict(images=len(ids), mAP50_95=float(evaluation.stats[0]), mAP50=float(evaluation.stats[1]),
                confidence_threshold=conf, nms_iou=iou)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SHAPES, required=True)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="CIFAR binary test batch, COCO image directory, or HG-PIPE ImageNet JSONL")
    parser.add_argument("--annotations", type=Path, help="COCO instances_val2017.json")
    parser.add_argument("--variant", choices=("original", "adapted"), default="original")
    parser.add_argument("--runner", help="Optional installed module:callable taking one Numpy input tensor")
    parser.add_argument("--backend", choices=("xsim", "external"),
                        help="Execution environment of the supplied --runner")
    parser.add_argument("--limit", type=int, help="Smoke run only")
    parser.add_argument("--progress-every", type=int, default=0, help="Print a status line every N images")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--output", type=Path, help="Write metrics as JSON")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if not 0 < args.conf < 1 or not 0 < args.iou < 1:
        parser.error("Detection thresholds must be strictly between zero and one")
    if args.model == "yolov8n" and args.annotations is None:
        parser.error("COCO evaluation requires --annotations")
    if args.runner and args.variant != "adapted":
        parser.error("--runner evaluates the adapted model. Set --variant adapted.")
    if args.backend and not args.runner:
        parser.error("--backend requires --runner.")
    runner, source = build_runner(args.model, args.variant, args.runner)
    backend = (args.backend or "external") if args.runner else "cpu"
    timings = InferenceTimings()
    start = perf_counter()
    if args.model == "yolov8n":
        metrics = coco_eval(args.dataset, args.annotations, args.limit, runner, args.conf, args.iou,
                            timings, args.progress_every)
        metrics["annotations"] = str(args.annotations.resolve())
    else:
        batches = (imagenet_batches(args.dataset, args.limit) if args.model == "deit-tiny"
                   else cifar_batches(args.dataset, args.model, args.variant, args.limit))
        metrics = classify(batches, runner, args.model, timings, args.progress_every)
    metrics.update(timings.metrics(perf_counter() - start))
    metrics.update(model=args.model, variant=args.variant, execution=source, backend=backend,
                   dataset=str(args.dataset.resolve()),
                   split_scope="smoke" if args.limit is not None else "full",
                   batch_size=1)
    report = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
