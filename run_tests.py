#!/usr/bin/env python3
"""Run the FPGA model test matrix and save publishable results."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from time import perf_counter
import venv
from zipfile import BadZipFile

from test_datasets import cifar_input, coco_input, file_hash
from test_metrics import ACCURACY_METRICS, dataset_table


ROOT = Path(__file__).resolve().parent
FINN_MODELS = ("cnv", "resnet18", "yolov8n")
MODELS = (*FINN_MODELS, "deit-tiny")


@dataclass(frozen=True)
class Case:
    name: str
    script: str
    arguments: list
    blocked: str = ""
    requires: str = ""


def configured_adapter(value):
    model, separator, adapter = value.partition("=")
    if model not in MODELS or not separator or ":" not in adapter:
        raise argparse.ArgumentTypeError("Use MODEL=module:callable for a supported model")
    return model, adapter


def test_python(use_current):
    if use_current:
        return Path(sys.executable)
    environment = ROOT / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(environment)
    fingerprint = file_hash(ROOT / "requirements.txt") + " torch==2.8.0+cpu"
    stamp = environment / ".fpga-test-dependencies"
    if not stamp.is_file() or stamp.read_text(encoding="utf-8").strip() != fingerprint:
        subprocess.run([python, "-m", "pip", "install", "-r", ROOT / "requirements.txt"], check=True)
        subprocess.run([python, "-m", "pip", "install", "--index-url",
                        "https://download.pytorch.org/whl/cpu", "torch==2.8.0"], check=True)
        stamp.write_text(fingerprint + "\n", encoding="utf-8")
    return python


def check_package():
    files = []
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8-sig").splitlines():
        digest, relative = line.split(maxsplit=1)
        files.append((digest, relative, ROOT / relative))
    for _, _, path in files:
        if not path.is_file() or (path.stat().st_size < 200 and path.read_bytes().startswith(
                b"version https://git-lfs.github.com/spec/v1")):
            subprocess.run(["git", "lfs", "pull"], cwd=ROOT, check=True)
            break
    for digest, relative, path in files:
        if file_hash(path) != digest:
            raise ValueError(f"SHA256 mismatch for {relative}")


def dataset_options(args, runners):
    root = args.datasets.resolve()
    options = {}
    errors = {}
    identities = {}
    for name in ("cifar10", "coco", "imagenet"):
        try:
            if name == "cifar10":
                files = [cifar_input(root, args.download)]
            elif name == "coco":
                files = list(coco_input(root, args.limit, args.download))
            else:
                if "deit-tiny" not in runners:
                    continue
                manifest = root / "imagenet/hg-inputs.jsonl"
                if not manifest.is_file():
                    raise FileNotFoundError(f"Prepare HG-PIPE input tensors and {manifest}")
                files = [manifest]
            options[name] = ["--dataset", str(files[0])]
            if name == "coco":
                options[name] += ["--annotations", str(files[1])]
            identities[name] = {"path": str(files[0]), "annotation_or_batch_sha256": file_hash(files[-1])}
        except (OSError, ValueError, KeyError, tarfile.TarError, BadZipFile, EOFError) as error:
            errors[name] = str(error)
    return options, errors, identities


def test_cases(args, runners, xsim_runners, datasets, errors):
    cases = []

    def dataset_case(model, variant, label, dataset, adapter=None, requires=""):
        options = ["--model", model, "--variant", variant, *datasets.get(dataset, [])]
        if args.limit is not None:
            options += ["--limit", str(args.limit)]
        options += ["--progress-every", str(min(args.limit or 10, 10))]
        if adapter:
            options += ["--runner", adapter]
            if model in xsim_runners:
                options += ["--backend", "xsim"]
        return Case(f"{model}-{label}", "evaluate.py", options, errors.get(dataset, ""), requires)

    for model in FINN_MODELS:
        dataset = "coco" if model == "yolov8n" else "cifar10"
        cases.append(Case(f"{model}-reference", "verify_reference.py", ["--model", model]))
        for variant in ("original", "adapted"):
            cases.append(dataset_case(model, variant, variant, dataset))
    if args.software_only:
        return cases

    cases.append(Case("deit-tiny-original", "", [], "The matching FP32 DeiT-Tiny baseline is unavailable"))
    for model in MODELS:
        adapter = runners.get(model)
        reference = f"{model}-adapter-reference"
        dataset = {"yolov8n": "coco", "deit-tiny": "imagenet"}.get(model, "cifar10")
        if not adapter:
            reason = f"Supply a real inference adapter with --runner {model}=module:callable"
            cases += [Case(reference, "", [], reason), Case(f"{model}-adapter", "", [], reason)]
            continue
        cases.append(Case(reference, "verify_reference.py", ["--model", model, "--runner", adapter]))
        cases.append(dataset_case(model, "adapted", "adapter", dataset, adapter, reference))
    return cases


def write_text(path, content):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def run_case(case, python, output, env):
    json_file = output / f"{case.name}.json"
    json_file.unlink(missing_ok=True)
    log = output / f"{case.name}.log"
    start = perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        command = [python, "-u", ROOT / case.script, *case.arguments, "--output", json_file]
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as child:
            try:
                for line in child.stdout:
                    stream.write(line)
                    if line.startswith("Progress:"):
                        print(f"  {line.rstrip()}", flush=True)
            except KeyboardInterrupt:
                child.terminate()
                raise
            returncode = child.wait()
    result = {"status": "failed", "seconds": round(perf_counter() - start, 3)}
    if json_file.is_file():
        result["file"] = json_file.name
        measurement = json.loads(json_file.read_text(encoding="utf-8"))
        result["metrics"] = measurement
    if not returncode and json_file.is_file():
        result["status"] = "passed"
    else:
        result["reason"] = f"Exit code {returncode}. See {log.name} locally."
        print(result["reason"], flush=True)
    return result


def write_summary(output, report):
    cases = report["tests"]
    report["counts"] = dict(Counter(case["status"] for case in cases.values()))
    report["comparisons"] = {}
    for model in FINN_MODELS:
        original = cases.get(f"{model}-original", {})
        if original.get("status") != "passed":
            continue
        before = original["metrics"]
        for variant in ("adapted", "adapter"):
            candidate = cases.get(f"{model}-{variant}", {})
            if candidate.get("status") != "passed":
                continue
            after = candidate["metrics"]
            if (before["images"], before["split_scope"]) != (after["images"], after["split_scope"]):
                continue
            delta = {metric: round((after[metric] - before[metric]) * 100, 4) for metric in ACCURACY_METRICS
                     if metric in before and metric in after and min(before[metric], after[metric]) >= 0}
            if delta:
                report["comparisons"].setdefault(model, {})[f"{variant}_minus_original_pp"] = delta
    write_text(output / "summary.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_text(output / "summary.md", dataset_table(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--download", action="store_true", help="Download public CIFAR-10 and COCO data as needed")
    parser.add_argument("--output", type=Path, help="Reuse the same folder to resume completed tests")
    parser.add_argument("--limit", type=int, help="Number of images per dataset in a smoke run")
    parser.add_argument("--software-only", action="store_true", help="Run the three available CPU baselines and adaptations")
    parser.add_argument("--runner", action="append", type=configured_adapter, default=[], metavar="MODEL=MODULE:CALLABLE")
    parser.add_argument("--xsim-runner", action="append", type=configured_adapter, default=[],
                        metavar="MODEL=MODULE:CALLABLE", help="Use a Vivado XSIM adapter for a model")
    parser.add_argument("--use-current-env", action="store_true", help="Use an already configured Python environment")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    runners = dict(args.runner + args.xsim_runner)
    xsim_runners = dict(args.xsim_runner)
    if len(runners) != len(args.runner) + len(args.xsim_runner) or (runners and args.software_only):
        parser.error("Provide one adapter per model, and omit --software-only when using adapters")
    if not args.use_current_env and sys.version_info[:2] != (3, 10):
        parser.error("Use Python 3.10 for the pinned environment, or --use-current-env with installed requirements")

    output = (args.output or ROOT / "test-results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Results: {output}", flush=True)
    package_files = ["run_tests.py", "test_datasets.py", "test_metrics.py", "evaluate.py", "verify_reference.py",
                     "requirements.txt", "SHA256SUMS", "models", "runtime", "tools"]
    settings = {
        "commit": subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", *package_files], cwd=ROOT, text=True,
        ).strip(),
        "datasets": str(args.datasets.resolve()), "limit": args.limit, "software_only": args.software_only,
        "runners": runners, "xsim_models": sorted(xsim_runners),
    }
    summary = output / "summary.json"
    report = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {
        "settings": settings, "scope": "smoke" if args.limit is not None else "full",
        "platform": platform.platform(), "tests": {},
    }
    if report["settings"] != settings:
        parser.error("Run settings changed. Choose a new --output folder.")
    write_summary(output, report)
    try:
        check_package()
        python = test_python(args.use_current_env)
        datasets, errors, identities = dataset_options(args, runners)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        report["setup_error"] = str(error)
        write_summary(output, report)
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1
    for name, old in report.get("data", {}).items():
        if name in identities and identities[name] != old:
            parser.error(f"{name} inputs changed. Choose a new --output folder.")
    report.pop("setup_error", None)
    report["data"] = {**report.get("data", {}), **identities}
    report["python"] = subprocess.check_output([python, "--version"], text=True).strip()
    cases = test_cases(args, runners, xsim_runners, datasets, errors)
    results = report["tests"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case.name}", flush=True)
        old = results.get(case.name, {})
        if old.get("status") == "passed" and (output / old["file"]).is_file():
            print("  Reused completed result", flush=True)
            continue
        reason = case.blocked
        if case.requires and results[case.requires]["status"] != "passed":
            reason = f"Control vector check {case.requires} must pass first"
        if reason:
            results[case.name] = {"status": "blocked", "reason": reason}
            print(f"  Blocked: {reason}", flush=True)
        else:
            try:
                results[case.name] = run_case(case, python, output, env)
            except KeyboardInterrupt:
                results[case.name] = {"status": "interrupted"}
                write_summary(output, report)
                return 130
        write_summary(output, report)
    print(json.dumps(report["counts"]), flush=True)
    return 1 if report["counts"].get("failed") else 2 if report["counts"].get("blocked") else 0


if __name__ == "__main__":
    raise SystemExit(main())
