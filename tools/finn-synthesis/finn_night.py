#!/usr/bin/env python3
"""Install AMD 2026.1 in Ubuntu and optionally synthesize FINN models."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic


WORK = Path.home() / "amd-nightly"
INSTALLER = WORK / "installer" / "xsetup"
CONFIG = WORK / "install_config.txt"
AMD_ROOT = Path.home() / "amd"
AMD_RELEASE = AMD_ROOT / "2026.1"
AMD_CONTAINER_ROOT = f"/amd/{AMD_RELEASE.name}"
PROJECT = Path("/mnt/d/ISP Project")
BIN = Path("/mnt/c/Users/edyar/Downloads/FPGAs_AdaptiveSoCs_Unified_SDI_2026.1_0616_1700_Lin64.bin")
IMAGE = "isp/finn-local:20261117"
AMD_IMAGE = "isp/finn-amd:2026.1"
YOLO_IMAGE = "isp/yolo-finn-probe:20261118"
YOLO_AMD_IMAGE = "isp/yolo-finn-amd:2026.1"
SYNTHESIS_ORDER = ("YOLOv8n", "CNV", "ResNet18")
MODEL_FILES = {
    "YOLOv8n": "models/yolov8/detect/yolov8n-coco-baseline.onnx",
    "CNV": "models/cnv/cnv-2w2a-baseline.onnx",
    "ResNet18": "models/resnet18/resnet18-w4a4-a2q-16b-baseline.onnx",
}
TARGET_PARTS = {
    "U250": "xcu250-figd2104-2-e",
    "U200": "xcu200-fsgd2104-2-e",
    "Virtex": "xcvu9p-flga2104-2-i",
    "Versal": "xcve2302-sfva784-2MP-e-S",
}
PROJECT_TARGETS = ("U250",)
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class NativeBuild:
    python: Path
    env: dict[str, str]
    probes: dict[str, Path]


def run(*command, log=None, cwd=None, env=None):
    if log is None:
        subprocess.run(command, check=True, cwd=cwd, env=env)
        return
    print(f"{command[0]} → {log}", flush=True)
    try:
        with log.open("a", encoding="utf-8") as stream:
            subprocess.run(command, check=True, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                           stdout=stream, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{command[0]} exited with code {error.returncode}. See {log}") from error


def prepare():
    print(f"Free space on D: {shutil.disk_usage('/mnt/d').free / (1024 ** 3):.1f} GiB", flush=True)
    if not INSTALLER.is_file() and not BIN.is_file():
        raise RuntimeError(f"Installer is missing: {BIN}")
    run("sudo", "apt-get", "update")
    run("sudo", "apt-get", "install", "-y", "--no-install-recommends", "ca-certificates",
        "libfontconfig1", "libx11-6", "libxext6", "libxi6", "libxrender1", "libxtst6")
    if not INSTALLER.is_file():
        run("bash", BIN, "--keep", "--noexec", "--target", INSTALLER.parent)
    run(INSTALLER, "-b", "AuthTokenGen", cwd=INSTALLER.parent)
    if not CONFIG.is_file():
        print(f"Select Vitis in ConfigGen. When asked for the config file path, enter:\n{CONFIG}", flush=True)
        run(INSTALLER, "-b", "ConfigGen", cwd=INSTALLER.parent)
        if not CONFIG.is_file():
            raise RuntimeError(f"ConfigGen did not create {CONFIG}")
    print(f"Edit the device and tool selection in {CONFIG}. The installation destination is {AMD_ROOT}.")
    print("Then run this script with run --accept-amd-eula and optionally --synthesize.")


def install(logs, accept_eula):
    vivado = AMD_RELEASE / "Vivado/bin/vivado"
    vitis_run = AMD_RELEASE / "Vitis/bin/vitis-run"
    if vivado.is_file() and vitis_run.is_file():
        print(f"Found existing AMD installation at {AMD_RELEASE}", flush=True)
        return
    if not accept_eula:
        raise RuntimeError("Review the AMD and third-party EULAs and then pass --accept-amd-eula.")
    if not INSTALLER.is_file() or not CONFIG.is_file():
        raise RuntimeError("Run prepare in this Ubuntu session first.")
    config = CONFIG.read_text(encoding="utf-8-sig")
    config, replaced = re.subn(r"^[ \t]*Destination[ \t]*=.*$", lambda _: f"Destination={AMD_ROOT}", config,
                               flags=re.MULTILINE)
    if replaced != 1:
        raise RuntimeError(f"Expected exactly one Destination entry in {CONFIG}")
    batch_config = logs / "install_config.txt"
    batch_config.write_text(config, encoding="utf-8")
    run(INSTALLER, "-b", "Install", "-a", "XilinxEULA,3rdPartyEULA", "-c", batch_config,
        cwd=INSTALLER.parent, log=logs / "amd-install.log")
    if not vivado.is_file() or not vitis_run.is_file():
        raise RuntimeError(f"Installer exited but Vivado or Vitis is missing under {AMD_RELEASE}")


def ensure_image(image, context, logs):
    status = subprocess.run(["docker", "image", "inspect", image],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if status.returncode != 0:
        if not (context / "Dockerfile").is_file():
            raise RuntimeError(f"Cannot build {image}: missing {context / 'Dockerfile'}")
        run("docker", "build", "-t", image, context, log=logs / "finn-image.log")


def resolve_license(source):
    if source and re.fullmatch(r"[0-9]{1,5}@[A-Za-z0-9_.-]+", source):
        return source
    path = Path(source).expanduser().resolve() if source else PROJECT / "tools/licenses/vivado_alveo.lic"
    if not path.is_file():
        raise RuntimeError(f"Vivado license file not found: {path}. Use --license FILE_OR_SERVER.")
    return path


def license_options(source):
    license_file = resolve_license(source)
    if isinstance(license_file, str):
        return ["--env", f"XILINXD_LICENSE_FILE={license_file}"]
    return ["--mount", f"type=bind,source={license_file},target=/fpga.lic,readonly",
            "--env", "XILINXD_LICENSE_FILE=/fpga.lic"]


def native_tool_env(license_source=None):
    vivado = AMD_RELEASE / "Vivado"
    vitis = AMD_RELEASE / "Vitis"
    env = {
        **os.environ,
        "XILINX_VIVADO": str(vivado),
        "XILINX_VITIS": str(vitis),
        "XILINX_HLS": str(vitis),
        "XILINX_LOCAL_USER_DATA": "no",
        "PATH": os.pathsep.join((str(vivado / "bin"), str(vitis / "bin"), os.environ["PATH"])),
    }
    if license_source:
        env["XILINXD_LICENSE_FILE"] = str(resolve_license(license_source))
    return env


def check_native_targets(logs, targets, license_source):
    env = native_tool_env(license_source or str(Path.home() / ".Xilinx/Xilinx.lic"))
    vivado = Path(env["XILINX_VIVADO"])
    probes = {}
    failures = {}
    for target in targets:
        part = TARGET_PARTS[target]
        directory = logs / f"preflight-{target}"
        directory.mkdir()
        log = directory / "target_vivado.log"
        try:
            run(vivado / "bin/vivado", "-mode", "batch", "-notrace", "-nojournal",
                "-source", HERE / "vivado_probe.tcl", "-log", log,
                cwd=directory, env={**env, "ISP_FPGA_PART": part}, log=directory / "console.log")
            if f"TARGET_PREFLIGHT_PASS {part} 2026.1" not in log.read_text(encoding="utf-8", errors="replace"):
                raise RuntimeError(f"Vivado preflight did not pass. See {log}")
        except (OSError, RuntimeError) as error:
            failures[target] = str(error)
            print(f"Vivado {target} failed: {error}", file=sys.stderr, flush=True)
        else:
            probes[target] = log
            print(f"TARGET_PREFLIGHT_PASS {part} 2026.1", flush=True)
    return env, probes, failures


def prepare_native_runtime(logs, env, probes, runtime=None):
    required_headers = (
        Path("/usr/include/features.h"),
        Path("/usr/include/stdlib.h"),
        Path("/usr/include/x86_64-linux-gnu/bits/libc-header-start.h"),
    )
    missing = [str(header) for header in required_headers if not header.is_file()]
    if missing:
        raise RuntimeError(f"Vitis HLS needs Ubuntu libc6-dev headers: {', '.join(missing)}")
    run(Path(env["XILINX_VITIS"]) / "bin/vitis-run", "--version",
        cwd=logs, env=env, log=logs / "vitis-version.log")
    if runtime is None:
        if not shutil.which("docker"):
            raise RuntimeError("Enable Docker Desktop WSL Integration to extract the FINN environment.")
        ensure_image(IMAGE, PROJECT / "tools/runtime-src", logs)
        image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                                           text=True).strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise RuntimeError(f"Unexpected FINN image ID: {image_id}")
        runtime = WORK / "finn-runtime" / image_id.removeprefix("sha256:")
        if not runtime.is_dir():
            runtime.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(prefix="extract-", dir=runtime.parent) as staging:
                path = Path(staging) / "runtime"
                path.mkdir()
                run("docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
                    "--mount", f"type=bind,source={path},target=/native", "--entrypoint", "/bin/sh", image_id,
                    "-c", "cp -a --no-preserve=ownership /usr/local /opt/finn /native",
                    log=logs / "finn-runtime-extract.log")
                path.rename(runtime)
    root = runtime / "finn"
    local = runtime / "local"
    python = local / "bin/python3"
    paths = (root / "src", root / "deps/qonnx/src", root / "deps/brevitas/src", root / "finn_xsi")
    env = {
        **env,
        "FINN_ROOT": str(root),
        "FINN_ROOT_PYTHON": str(root / "src"),
        "FINN_DEPS_DIR": str(root / "deps"),
        "FINN_USE_WINE": "0",
        "PATH": os.pathsep.join((str(local / "bin"), env["PATH"])),
        "PYTHONPATH": os.pathsep.join(map(str, paths)),
        "PYTHONNOUSERSITE": "1",
        "FINN_XELAB_MT": "2",
        "LD_LIBRARY_PATH": os.pathsep.join(filter(None, (str(local / "lib"), env.get("LD_LIBRARY_PATH")))),
    }
    if not (root / "finn_xsi/xsi.so").is_file():
        run(python, "-m", "finn.xsi.setup", cwd=logs, env=env, log=logs / "finn-xsi-setup.log")
    run(python, "-c",
        "import sys, torch; from finn import xsi; assert xsi.is_available(), 'FINN XSI failed to load'; "
        "import finn.builder.build_dataflow; print(sys.version, torch.__version__)",
        cwd=logs, env=env, log=logs / "finn-runtime-check.log")
    return NativeBuild(python, env, probes)


def reuse_yolo_export(previous, destination, reference):
    """Reuse the checked software export across devices, before specialization."""
    report = json.loads((previous / "hardware.json").read_text(encoding="utf-8"))
    reference_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
    if (report.get("model"), report.get("reference_sha256")) != ("YOLOv8n", reference_sha):
        raise RuntimeError(f"YOLOv8n export baseline hash does not match: {previous}")
    candidate = Path("artifacts/layerwise_normalized/brevitas_qonnx.onnx")
    export = json.loads((previous / "evidence/candidate.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((previous / candidate).read_bytes()).hexdigest()
    if export.get("passed") is not True or digest != export.get("sha256"):
        raise RuntimeError(f"Checkpoint has no matching validated YOLOv8n export: {previous}")
    for path in (candidate, Path("evidence/candidate.json")):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous / path, target)
    print(f"Reusing checked YOLOv8n software export from {previous}", flush=True)
    return report


def reuse_yolo_optimized_checkpoint(previous, destination, reference, part):
    """Copy validated target-specific graphs into a new run."""
    report = reuse_yolo_export(previous, destination, reference)
    if (report.get("part"), report.get("clock_ns")) != (part, 10.0):
        raise RuntimeError(f"Checkpoint target or clock does not match: {previous}")
    compiler_input = Path(report["compiler_input"]).relative_to(previous)
    if hashlib.sha256((previous / compiler_input).read_bytes()).hexdigest() != report["compiler_input_sha256"]:
        raise RuntimeError(f"Checkpoint compiler input hash does not match: {previous}")
    snapshots = Path("finn/intermediate_models")
    for path in (compiler_input, snapshots / "step_transpose_decomposition.onnx",
                 snapshots / "step_adapt_streamlined_model.onnx", snapshots / "dataflow_parent.onnx"):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous / path, target)
    print(f"Reusing optimized YOLOv8n graph from {previous}", flush=True)


def build_model(logs, model_name, codegen=False, license_source=None, target="U250", native=None,
                resume_optimized=None, yolo_export=None, prepare_graphs=False):
    part = TARGET_PARTS[target]
    repo = PROJECT / "ai-architect-testing"
    model = repo / MODEL_FILES[model_name]
    is_yolo = model_name == "YOLOv8n"
    generate_yolo_export = is_yolo and not (resume_optimized or yolo_export)
    experiment = repo / "experiments/20261118-yolov8n-brevitas-finn"
    launch_files = [HERE / name for name in ("finn_linux.sh", "finn_build.py", "vivado_probe.tcl")]
    if native:
        launch_files.append(HERE / "finn_post_synth.py")
    if model_name != "CNV":
        launch_files.append(HERE / "finn_adapt.py")
    if is_yolo:
        launch_files.extend(HERE / name for name in ("finn_prepare.py", "finn_yolo_activation.py", "finn_yolo_stitch.py"))
    for path in (model, *launch_files):
        if not path.is_file():
            raise RuntimeError(f"Missing input: {path}")
    if native is None or generate_yolo_export:
        if not shutil.which("docker"):
            raise RuntimeError("Enable Docker Desktop WSL Integration for Ubuntu-24.04.")
        run("docker", "version", log=logs / "docker.log")
        ensure_image(IMAGE, PROJECT / "tools/runtime-src", logs)
    base_image = IMAGE
    amd_image = AMD_IMAGE
    if generate_yolo_export:
        ensure_image(YOLO_IMAGE, experiment / "environment", logs)
        base_image = YOLO_IMAGE
        amd_image = YOLO_AMD_IMAGE

    experiments = WORK / "native-runs" if native else PROJECT / "full_synth_runs"
    experiments.mkdir(exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    output = Path(mkdtemp(prefix=f"{stamp}-finn-{model_name}-{target}-", dir=experiments))
    launch = output / "launch"
    launch.mkdir()
    for path in launch_files:
        (launch / path.name).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    options = [
        "run", "--rm", "--cpus", "2", "--memory", "6g", "--workdir", "/experiment",
        "--mount", f"type=bind,source={AMD_RELEASE},target={AMD_CONTAINER_ROOT},readonly",
        "--mount", f"type=bind,source={repo},target=/repo,readonly",
        "--mount", f"type=bind,source={launch},target=/launch,readonly",
        "--mount", f"type=bind,source={output},target=/experiment",
    ]
    env = {
        "FINN_NUM_DEFAULT_WORKERS": "1", "FINN_BUILD_DIR": "/experiment/build",
        "FINN_HOST_BUILD_DIR": "/experiment/build", "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "2", "ISP_FINN_MODEL": model_name, "ISP_FPGA_PART": part,
        "ISP_CLOCK_NS": "10", "XILINX_LOCAL_USER_DATA": "no",
        "XILINX_VIVADO": f"{AMD_CONTAINER_ROOT}/Vivado", "XILINX_VITIS": f"{AMD_CONTAINER_ROOT}/Vitis",
        "XILINX_HLS": f"{AMD_CONTAINER_ROOT}/Vitis",
    }
    if model_name == "ResNet18":
        env["ISP_RESNET_INPUT_FRAC_BITS"] = "12"
    if is_yolo:
        options.extend(("--mount", f"type=bind,source={experiment},target=/previous,readonly"))
        if native:
            options.extend(("--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp"))
    for name, value in env.items():
        options.extend(("--env", f"{name}={value}"))
    (output / "logs").mkdir()
    print(f"Run directory: {output}", flush=True)
    if resume_optimized:
        reuse_yolo_optimized_checkpoint(resume_optimized, output, model, part)
    elif is_yolo and yolo_export:
        reuse_yolo_export(yolo_export, output, model)
    elif is_yolo:
        run("docker", *options, base_image, "python", "-u", "/launch/finn_prepare.py",
            log=output / "logs/quantize-and-verify.log")
        evidence_path = output / "evidence/candidate.json"
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        if evidence.get("passed") is not True:
            stage = evidence.get("stage", "quantization or export")
            raise RuntimeError(f"YOLOv8n validation failed at {stage}. See {evidence_path}")

    if codegen:
        run("docker", *options, base_image, "python", "-u", "/launch/finn_build.py", "--codegen",
            log=logs / f"codegen-{model_name}.log")
        report = output / "hardware.json"
        hardware = json.loads(report.read_text(encoding="utf-8"))
        if hardware.get("passed") is not True or not hardware.get("layers"):
            raise RuntimeError(f"FINN code generation is incomplete. See {report}.")
        print(f"FINN {model_name} generated hardware source files. Results: {report}", flush=True)
        return report

    if native:
        if not prepare_graphs:
            shutil.copyfile(native.probes[target], output / "logs/target_vivado.log")
        native_env = {
            **native.env,
            **{name: value for name, value in env.items() if not name.startswith("XILINX_")},
            "FINN_BUILD_DIR": str(output / "build"),
            "FINN_HOST_BUILD_DIR": str(output / "build"),
            "PWD": str(output),
            "ISP_FINN_OUTPUT": str(output),
            "ISP_FINN_REPO": str(repo),
        }
        if resume_optimized:
            native_env["ISP_FINN_RESUME_OPTIMIZED"] = str(resume_optimized)
        build_args = ("--prepare-target-graph",) if prepare_graphs else ()
        try:
            run(native.python, "-u", launch / "finn_build.py", *build_args, log=logs / f"finn-{model_name}.log",
                cwd=output, env=native_env)
        except RuntimeError:
            for hls_log in (output / "build").glob("code_gen_ipgen_*/project_*/sol1/sol1.log"):
                if re.search(r"^ERROR:", hls_log.read_text(encoding="utf-8", errors="replace"), re.MULTILINE):
                    shutil.copyfile(hls_log, logs / f"{hls_log.parent.parent.name}-hls.log")
            raise
        finally:
            for detail in ("hardware.json", "adaptation.json", "logs/target_vivado.log", "finn/build_dataflow.log",
                           "finn/report/ooc_synth_and_timing.json", "finn/functional_check.json",
                           "finn/build_milestones.json", "finn/post_synthesis/utilization_routed.rpt",
                           "finn/post_synthesis/timing_routed.rpt", "finn/post_synthesis/power_routed.rpt"):
                artifact = output / detail
                if artifact.is_file():
                    shutil.copyfile(artifact, logs / artifact.name)
        if prepare_graphs:
            report = output / "hardware.json"
            hardware = json.loads(report.read_text(encoding="utf-8"))
            if hardware.get("passed") is not True or not Path(hardware["target_graph"]).is_file():
                raise RuntimeError(f"Target graph is incomplete. See {report}")
            print(f"FINN {model_name} target graph ready: {hardware['target_graph']}", flush=True)
            return report
    else:
        run_docker_synthesis(logs, model_name, base_image, amd_image, options, part, license_source)

    probe = (output / "logs/target_vivado.log").read_text(encoding="utf-8", errors="replace")
    hardware = json.loads((output / "hardware.json").read_text(encoding="utf-8"))
    timing = output / "finn/report/ooc_synth_and_timing.json"
    if f"TARGET_PREFLIGHT_PASS {part} 2026.1" not in probe or hardware.get("passed") is not True or not timing.is_file():
        raise RuntimeError(f"FINN reports are incomplete under {output}")
    print(f"FINN {model_name} finished. Results: {timing}", flush=True)
    return timing


def run_docker_synthesis(logs, model_name, base_image, amd_image, options, part, license_source):
    options.extend(license_options(license_source))
    # Keep AMD runtime libraries in a separate image based on the FINN compiler used for the model.
    context = logs / "docker-runtime"
    context.mkdir()
    (context / "Dockerfile").write_text(
        f"FROM {base_image}\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends "
        "locales libudev1 libncurses5 libtinfo5 libx11-6 libxext6 libxi6 libxrender1 libxtst6 "
        "libxft2 libxss1 libglib2.0-0 libfontconfig1 libnss3 libuuid1 unzip zip "
        "&& localedef -i en_US -f UTF-8 en_US.UTF-8 "
        '&& test "$(LC_ALL=en_US.UTF-8 locale charmap)" = UTF-8 '
        "&& rm -rf /var/lib/apt/lists/*\n"
        "ENV LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8\n", encoding="utf-8")
    run("docker", "build", "-t", amd_image, context, log=logs / "amd-runtime.log")
    run("docker", "image", "inspect", "--format", "{{.Id}}", amd_image, log=logs / "docker.log")
    tool_log = logs / f"finn-{model_name}.log"
    try:
        run("docker", *options, amd_image, "bash", "/launch/finn_linux.sh", log=tool_log)
    except RuntimeError as error:
        if tool_log.is_file() and "valid license was not found" in tool_log.read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError(f"Vivado did not accept the license in this container. "
                               f"Use --license FILE_OR_SERVER with a license covering {part}. See {tool_log}") from error
        raise


def build_sequence(codegen=False, license_source=None, targets=PROJECT_TARGETS, native=None,
                   preflight_failures=None, models=SYNTHESIS_ORDER, resume_optimized=None,
                   yolo_export=None, prepare_graphs=False):
    experiments = PROJECT / "full_synth_runs"
    experiments.mkdir(exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    batch = Path(mkdtemp(prefix=f"{stamp}-finn-sequence-", dir=experiments))
    summary = batch / "sequence.jsonl"
    print(f"Sequence results: {summary}", flush=True)

    def record(model, target, status, **details):
        entry = {"model": model, "target": target, "part": TARGET_PARTS[target], "status": status,
                 "runtime": "wsl" if native or preflight_failures else "docker",
                 "time": datetime.now().astimezone().isoformat(), **details}
        with summary.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    failures = []
    for model_name in models:
        for target in targets:
            model_logs = batch / model_name
            if len(targets) > 1:
                model_logs /= target
            model_logs.mkdir(parents=True)
            label = f"{model_name}/{target}"
            started = monotonic()
            print(f"Starting FINN {label} ({TARGET_PARTS[target]})", flush=True)
            record(model_name, target, "running", logs=str(model_logs))
            try:
                if preflight_failures and target in preflight_failures:
                    raise RuntimeError(preflight_failures[target])
                report = build_model(model_logs, model_name, codegen=codegen, license_source=license_source,
                                     target=target, native=native, resume_optimized=resume_optimized,
                                     yolo_export=yolo_export, prepare_graphs=prepare_graphs)
            except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
                failures.append(label)
                details = {"error": str(error), "logs": str(model_logs), "elapsed_seconds": round(monotonic() - started, 3)}
                if native and not prepare_graphs:
                    details["synthesis"] = (
                        "passed" if (model_logs / "ooc_synth_and_timing.json").is_file() else "failed"
                    )
                    functional = model_logs / "functional_check.json"
                    details["functional"] = (
                        json.loads(functional.read_text(encoding="utf-8"))["status"]
                        if functional.is_file() else "not_run"
                    )
                record(model_name, target, "failed", **details)
                print(f"FINN {label} failed: {error}", file=sys.stderr, flush=True)
            else:
                phase = "target_graph" if prepare_graphs else "codegen" if codegen else "synthesis"
                details = {"phase": phase, "report": str(report), "elapsed_seconds": round(monotonic() - started, 3)}
                if native and not prepare_graphs:
                    functional_path = model_logs / "functional_check.json"
                    functional = json.loads(functional_path.read_text(encoding="utf-8")) if functional_path.is_file() else {}
                    status = functional.get("status", "not_run")
                    details.update(synthesis="passed", functional=status)
                    if status != "passed":
                        failures.append(label)
                        record(model_name, target, "failed", **details)
                        print(f"{label}: synthesis completed, functional verification {status}.", file=sys.stderr, flush=True)
                        continue
                record(model_name, target, "passed", **details)
    if failures:
        raise RuntimeError(f"Failed models: {', '.join(failures)}. Sequence results: {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Extract installer, generate configuration and authenticate")
    overnight = commands.add_parser("run", help="Install AMD and optionally synthesize a model")
    overnight.add_argument("--accept-amd-eula", action="store_true")
    phase = overnight.add_mutually_exclusive_group()
    phase.add_argument("--synthesize", action="store_true")
    phase.add_argument("--codegen", action="store_true", help="Generate hardware sources without invoking AMD tools")
    phase.add_argument("--check-targets", action="store_true", help="Run short Vivado synthesis tests directly in Ubuntu")
    phase.add_argument("--prepare-graphs", action="store_true", help="Specialize models and collect FINN estimates without synthesis")
    overnight.add_argument("--native", action="store_true", help="Run the FINN compiler and AMD tools directly in Ubuntu")
    overnight.add_argument("--wait-for-lock", action="store_true",
                           help="Queue this run behind the active nightly process")
    overnight.add_argument("--resume-optimized-from", type=Path,
                           help="Reuse the optimized graph from a matching native YOLOv8n run")
    overnight.add_argument("--reuse-yolo-export-from", type=Path,
                           help="Reuse a validated YOLOv8n QONNX export and specialize it for the selected target")
    overnight.add_argument("--native-runtime", type=Path,
                           help="Use an already extracted native FINN runtime directory")
    overnight.add_argument("--license", metavar="FILE_OR_SERVER",
                           help="Authorized Vivado .lic file or FlexNet endpoint PORT@HOST")
    overnight.add_argument("--target", choices=tuple(TARGET_PARTS), action="append",
                           help="FPGA target. Repeat for a sequence (default: U250)")
    selection = overnight.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=tuple(MODEL_FILES), action="append",
                           help="Select a model for synthesis or code generation. Repeat to run multiple models.")
    selection.add_argument("--sequence", action="store_true",
                           help="Run YOLOv8n, CNV and ResNet18 in order and record all results")
    args = parser.parse_args()
    if (args.command == "run" and args.native
        and not (args.sequence or args.synthesize or args.check_targets or args.prepare_graphs)):
        parser.error("--native is for synthesis, graph preparation or --check-targets.")
    if args.command == "run":
        if (args.native_runtime or args.prepare_graphs or args.reuse_yolo_export_from) and not args.native:
            parser.error("Cached runtime, graph preparation and export reuse require --native.")
        if args.reuse_yolo_export_from and args.resume_optimized_from:
            parser.error("Select either a software export or an optimized hardware checkpoint.")
        if args.reuse_yolo_export_from:
            args.reuse_yolo_export_from = args.reuse_yolo_export_from.resolve(strict=True)
        if args.native_runtime:
            args.native_runtime = args.native_runtime.resolve(strict=True)
    if args.command == "run" and args.native and args.codegen:
        parser.error("--native cannot be combined with --codegen.")
    if args.command == "run" and args.resume_optimized_from:
        if not (args.native and (args.synthesize or args.prepare_graphs) and args.model == ["YOLOv8n"] and
                args.target and len(args.target) == 1):
            parser.error("--resume-optimized-from requires one native YOLOv8n target and synthesis or graph preparation.")
        args.resume_optimized_from = args.resume_optimized_from.resolve(strict=True)
    if sys.platform != "linux" or os.geteuid() == 0:
        parser.error("Run in Ubuntu WSL as your regular Linux user.")
    os.umask(0o077)
    WORK.mkdir(exist_ok=True)
    import fcntl

    with (WORK / "nightly.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            if not getattr(args, "wait_for_lock", False):
                raise RuntimeError("Another installation or nightly run is already active.") from error
            print("Queued behind the active nightly run. Waiting for its lock.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command == "prepare":
            prepare()
            return
        logs = Path(mkdtemp(prefix="run-", dir=WORK))
        print(f"Nightly logs: {logs}", flush=True)
        install(logs, args.accept_amd_eula)
        print(f"AMD installation found: {AMD_RELEASE}", flush=True)
        license_source = args.license or os.environ.get("XILINXD_LICENSE_FILE")
        targets = tuple(dict.fromkeys(args.target)) if args.target else PROJECT_TARGETS
        models = tuple(dict.fromkeys(args.model)) if args.model else SYNTHESIS_ORDER
        native = None
        failures = None
        if args.prepare_graphs:
            native = prepare_native_runtime(logs, native_tool_env(), {}, runtime=args.native_runtime)
        elif args.check_targets or args.native:
            env, probes, failures = check_native_targets(logs, targets, license_source)
            if args.check_targets:
                if failures:
                    raise RuntimeError(f"Vivado preflight failed for {', '.join(failures)}. See {logs}")
                return
            if probes:
                native = prepare_native_runtime(logs, env, probes, runtime=args.native_runtime)
        run_multiple = len(models) > 1 or len(targets) > 1
        if args.prepare_graphs or args.sequence or ((args.synthesize or args.codegen) and (run_multiple or args.native)):
            build_sequence(codegen=args.codegen, license_source=license_source, targets=targets,
                           native=native, preflight_failures=failures, models=models,
                           resume_optimized=args.resume_optimized_from, yolo_export=args.reuse_yolo_export_from,
                           prepare_graphs=args.prepare_graphs)
        elif args.synthesize or args.codegen:
            target = targets[0]
            if failures and target in failures:
                raise RuntimeError(failures[target])
            build_model(logs, models[0], codegen=args.codegen, license_source=license_source,
                        target=target, native=native)
        print("Nightly run finished.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"{error}\nSee the log path printed above for details.")
