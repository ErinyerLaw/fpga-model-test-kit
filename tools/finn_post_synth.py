"""Compare a full FINN routed netlist against the quantized software graph."""

from copy import deepcopy
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np


def export_functional_netlist(checkpoint, netlist, log_dir):
    tcl = log_dir / "export_netlist.tcl"
    tcl.write_text(
        "set_param general.maxThreads 2\n"
        f"open_checkpoint {{{checkpoint}}}\n"
        "report_utilization -file utilization_routed.rpt\n"
        "report_timing_summary -file timing_routed.rpt\n"
        "report_power -file power_routed.rpt\n"
        f"write_verilog -force -mode funcsim {{{netlist}}}\n"
        "close_design\n",
        encoding="utf-8",
    )
    vivado = Path(os.environ["XILINX_VIVADO"]) / "bin" / "vivado"
    log = log_dir / "export_netlist.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [str(vivado), "-mode", "batch", "-notrace", "-nojournal", "-nolog", "-source", str(tcl)],
            cwd=log_dir, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )
    if result.returncode or not netlist.is_file() or netlist.stat().st_size == 0:
        raise RuntimeError(f"Vivado could not export a functional netlist. See {log}.")

    # Vivado 2026.1 appends its glbl module. The FINN XSI adapter compiles the
    # standard glbl.v itself. Remove only the generated guarded footer.
    with netlist.open("r+b") as stream:
        start = max(0, netlist.stat().st_size - 65536)
        stream.seek(start)
        tail = stream.read()
        footer = re.search(rb"(?m)^`ifndef GLBL\r?\n\x60define GLBL\r?\n", tail)
        if footer is not None and re.search(rb"(?m)^module glbl\s*\(", tail[footer.end():]):
            stream.truncate(start + footer.start())


def verify_routed_model(model, cfg, atol):
    from finn.analysis.fpgadataflow.dataflow_performance import dataflow_performance
    from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
    from finn.util.fpgadataflow import warn_hls_rtl_dsp_conflict

    output = Path(cfg.output_dir)
    test_dir = output / "post_synthesis"
    test_dir.mkdir()
    stitch_project = Path(model.get_metadata_prop("vivado_stitch_proj"))
    checkpoints = sorted(stitch_project.glob("*_routed.dcp"))
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected exactly one routed design checkpoint in {stitch_project}.")
    checkpoint = checkpoints[0]
    result = {"status": "not_run", "scope": "post_route_functional_netlist", "checkpoint": str(checkpoint),
              "atol": atol, "rtol": 1e-5}
    top = Path(model.get_metadata_prop("wrapper_filename")).stem
    netlist = test_dir / f"{top}.v"
    print(f"Exporting the routed design for functional verification: {checkpoint}", flush=True)
    export_functional_netlist(checkpoint, netlist, test_dir)
    if warn_hls_rtl_dsp_conflict(model, "post_synthesis", str(test_dir)):
        return {**result, "status": "skipped", "reason": "Simulator DSP primitive conflict reported by FINN."}
    (test_dir / "all_verilog_srcs.txt").write_text(str(netlist) + "\n", encoding="utf-8")

    rtl_model = deepcopy(model).transform(AnnotateCycles())
    cycles = rtl_model.analysis(dataflow_performance)["critical_path_cycles"]
    rtl_model.set_metadata_prop("rtlsim_liveness_estimate", str(int(cycles * 1.1 + 50)))
    for key, value in (("vivado_stitch_proj", str(test_dir)), ("wrapper_filename", str(netlist)),
                       ("exec_mode", "rtlsim"), ("rtlsim_so", ""), ("rtlsim_behavioral", "0")):
        rtl_model.set_metadata_prop(key, value)
    child = test_dir / "netlist_model.onnx"
    rtl_model.save(str(child))
    return {**result, **simulate_functional_netlist(output, atol, test_dir)}


def simulate_functional_netlist(output, atol, attempt_dir):
    child = output / "post_synthesis" / "netlist_model.onnx"
    parent = output / "intermediate_models" / "dataflow_parent.onnx"
    vectors = output / "functional_reference"
    expected = np.load(vectors / "expected_output.npy")
    actual_file = attempt_dir / "actual.npy"
    vivado = Path(os.environ["XILINX_VIVADO"])
    vivado_lib = vivado / "lib/lnx64.o"
    env = dict(os.environ)
    env.setdefault("FINN_BUILD_DIR", str(attempt_dir / "build"))
    Path(env["FINN_BUILD_DIR"]).mkdir(parents=True, exist_ok=True)
    env["PATH"] = os.pathsep.join((str(vivado / "bin"), env["PATH"]))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(vivado_lib), env.get("LD_LIBRARY_PATH")))
    )
    simulation_log = attempt_dir / "simulate_netlist.log"
    with simulation_log.open("w", encoding="utf-8") as stream:
        simulation = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), str(parent), str(child),
             str(vectors / "input.npy"), str(actual_file)],
            cwd=attempt_dir, env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )
    if simulation.returncode or not actual_file.is_file():
        raise RuntimeError(f"XSI netlist simulation did not produce outputs. See {simulation_log}.")
    actual = np.load(actual_file)

    same_shape = actual.shape == expected.shape
    finite = same_shape and np.isfinite(actual).all()
    matched = int(np.isclose(expected, actual, atol=atol, rtol=1e-5).sum()) if same_shape else 0
    return {
        "status": "passed" if finite and matched == expected.size else "failed",
        "actual_shape": list(actual.shape), "expected_shape": list(expected.shape),
        "matched_values": matched, "values": int(expected.size),
        "max_abs_error": float(np.max(np.abs(actual - expected))) if finite else None,
    }




if __name__ == "__main__":
    if sys.argv[1:2] == ["--retry"]:
        _, _, output_arg, report_arg = sys.argv
        output = Path(output_arg).resolve(strict=True)
        report = Path(report_arg).resolve()
        attempt = Path(mkdtemp(prefix="post-route-retry-", dir=output))
        print(f"Post-route test started. Simulation log: {attempt / 'simulate_netlist.log'}", flush=True)
        result = {"scope": "post_route_functional_netlist", "atol": 1e-3, "rtol": 1e-5,
                  "simulation_log": str(attempt / "simulate_netlist.log")}
        try:
            result.update(simulate_functional_netlist(output, result["atol"], attempt))
        except RuntimeError as error:
            result.update(status="error", error=str(error))
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
        sys.exit(0 if result["status"] == "passed" else 1)

    from finn.util.test import execute_parent
    from qonnx.core.modelwrapper import ModelWrapper

    _, parent, child, input_file, output_file = sys.argv
    if ModelWrapper(child).get_nodes_by_op_type("PWPolyF_hls"):
        from finn_yolo_activation import register_hls_activation

        register_hls_activation()
    np.save(output_file, execute_parent(parent, child, np.load(input_file)))
