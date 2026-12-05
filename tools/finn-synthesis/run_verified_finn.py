"""Start a native FINN build using a folding configuration that passed verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from time import sleep

from finn_night import TARGET_PARTS, build_sequence, check_native_targets, prepare_native_runtime


def wait_for_preflight_memory():
    other_run = os.environ.get("ISP_FINN_WAIT_FOR_VIVADO_GROUP")
    if not other_run:
        return
    process = Path("/proc") / other_run
    while process.exists():
        available_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
        # The U250 Vivado preflight peaked above 3 GiB during this run.
        if available_kib >= 4 * 1024**2:
            break
        print(f"Waiting for RAM before Vivado preflight ({available_kib // 1024} MiB available)", flush=True)
        sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--yolo-export", type=Path)
    parser.add_argument("--reuse-hls-from", type=Path, help="Prior native YOLOv8n run with exported HLS IP")
    parser.add_argument("--prepared-fifos", type=Path, help="Analytical FIFO manifest for the verified partition")
    parser.add_argument("--target", choices=("U250", "Virtex"), default="U250")
    parser.add_argument("--license", help="Vivado license file or FlexNet server (PORT@HOST)")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    verification = json.loads(args.verification.read_text(encoding="utf-8"))
    model = verification["model"]
    if model not in ("CNV", "ResNet18", "YOLOv8n"):
        parser.error(f"Unknown FINN model {model}")
    if model == "YOLOv8n" and args.yolo_export is None:
        parser.error("--yolo-export must identify the verified YOLOv8n software export")
    if args.target == "Virtex" and (model != "YOLOv8n" or not args.prepared_fifos):
        parser.error("Virtex requires YOLOv8n and its checked, target-specific FIFO graph")
    if args.reuse_hls_from:
        previous_partition = args.reuse_hls_from / "finn/intermediate_models/checked_partition.onnx"
        if (model != "YOLOv8n" or not previous_partition.is_file()
                or hashlib.sha256(previous_partition.read_bytes()).hexdigest() != verification["partition_sha256"]):
            parser.error("The prior HLS run must use the same verified YOLOv8n partition")
    if args.prepared_fifos:
        if model != "YOLOv8n" or not args.reuse_hls_from:
            parser.error("Prepared FIFO depths require a verified YOLOv8n run and its HLS cache")
        prepared = json.loads(args.prepared_fifos.read_text(encoding="utf-8"))
        source = args.reuse_hls_from / "finn/intermediate_models/step_transpose_decomposition.onnx"
        if prepared["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
            parser.error("The FIFO depths were generated for a different transposed partition")
        if args.target == "Virtex":
            checked = json.loads(args.prepared_fifos.with_name("fifo_check.json").read_text(encoding="utf-8"))
            if (checked["status"] != "passed" or checked["max_abs_error"] != 0
                    or checked["part"] != TARGET_PARTS[args.target]
                    or checked["partition_sha256"] != prepared["sized_partition_sha256"]):
                parser.error("Use a Virtex FIFO graph that passed the capacity and software checks")
    if verification["status"] != "passed" or verification["part"] != TARGET_PARTS["U250"]:
        raise ValueError("A passing Alveo U250 folding verification is required.")
    config = Path(verification["config"]).read_bytes()
    if hashlib.sha256(config).hexdigest() != verification["config_sha256"]:
        raise ValueError("Folding configuration changed after verification.")

    logs = Path(mkdtemp(prefix=f"{model}-preflight-", dir=args.verification.resolve().parent))
    config_path = logs / "checked_folding.json"
    config_path.write_bytes(config)
    targets = (args.target,)
    license_path = args.license or os.environ.get("XILINXD_LICENSE_FILE") or str(Path.home() / ".Xilinx/Xilinx.lic")
    wait_for_preflight_memory()
    env, probes, failures = check_native_targets(logs, targets, license_path)
    if failures:
        raise RuntimeError(failures[args.target])
    env["ISP_FINN_FOLDING_CONFIG"] = str(config_path)
    env["NUM_DEFAULT_WORKERS"] = str(args.workers)
    if model == "YOLOv8n":
        env["ISP_FINN_VERIFIED_FOLD"] = str(args.verification.resolve())
        if args.reuse_hls_from and args.target == "U250":
            env["ISP_FINN_YOLO_REUSE_HLS"] = str((args.reuse_hls_from / "build").resolve(strict=True))
        if args.prepared_fifos:
            env["ISP_FINN_YOLO_PREPARED_FIFOS"] = str(args.prepared_fifos.resolve(strict=True))
    native = prepare_native_runtime(logs, env, probes, runtime=args.runtime)
    build_sequence(license_source=license_path, targets=targets, native=native,
                   models=(model,), yolo_export=args.yolo_export)


if __name__ == "__main__":
    main()
