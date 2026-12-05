#!/usr/bin/env python3
"""Reproduce the CPU comparisons and check a supplied inference adapter on a saved vector."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import ROOT, build_runner, cifar_preprocess, measured_inference


def saved_vector(model):
    refs = ROOT / "models" / model / "reference"
    if model == "deit-tiny":
        return (np.fromfile(refs / "patch_embed_input.bin", dtype="<i8").reshape(1, 196, 768).astype(np.int8),
                np.fromfile(refs / "head_output.bin", dtype="<i8").reshape(1, 1000))
    sample = np.load(refs / "input.npy", allow_pickle=False)
    if model == "resnet18":
        sample = sample.astype(np.int16)
    return sample, np.load(refs / "expected_output.npy", allow_pickle=False)


def cifar_comparison(model):
    original, _ = build_runner(model, "original")
    adapted, _ = build_runner(model, "adapted")
    images = np.random.default_rng(20261205).integers(0, 256, (3, 3, 32, 32), dtype=np.uint8)
    result = []
    for image in images:
        before, _ = measured_inference(original, cifar_preprocess(image, model, "original"), model)
        after, _ = measured_inference(adapted, cifar_preprocess(image, model, "adapted"), model)
        result.append(dict(original_top1=int(before.argmax()), adapted_top1=int(after.argmax()),
                           max_abs_difference=float(np.max(np.abs(before - after)))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnv", "resnet18", "deit-tiny", "yolov8n"), required=True)
    parser.add_argument("--runner", help="Adapter module:callable for the saved vector")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runner, source = build_runner(args.model, "adapted", args.runner)
    sample, expected = saved_vector(args.model)
    actual, _ = measured_inference(runner, sample, args.model)
    if args.model == "deit-tiny":
        matched = actual == expected
    else:
        matched = np.isclose(actual, expected, atol=1e-3, rtol=1e-5)
    result = dict(model=args.model, execution=source, scope="one_saved_vector",
                  matches=int(matched.sum()), values=int(expected.size),
                  max_abs_error=float(np.max(np.abs(actual - expected))), passed=bool(matched.all()))
    if args.model in ("cnv", "resnet18") and not args.runner:
        result["original_vs_adapted_synthetic_images"] = cifar_comparison(args.model)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
