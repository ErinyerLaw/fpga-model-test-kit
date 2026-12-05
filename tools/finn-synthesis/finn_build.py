"""Record FINN graph mapping or build the connected design with Linux AMD tools."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

import onnx
from finn.builder import build_dataflow_steps as steps
from finn.builder.build_dataflow_config import (
    DataflowBuildConfig,
    DataflowOutputType,
    default_build_dataflow_steps,
    hw_codegen_dataflow_steps,
)
from finn.transformation.fpgadataflow.set_folding import divisors
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp


MODELS = {
    "CNV": "models/cnv/cnv-2w2a-baseline.onnx",
    "ResNet18": "models/resnet18/resnet18-w4a4-a2q-16b-baseline.onnx",
    "YOLOv8n": "models/yolov8/detect/yolov8n-coco-baseline.onnx",
}
OUTPUT = Path(os.environ.get("ISP_FINN_OUTPUT", "/experiment"))
REPO = Path(os.environ.get("ISP_FINN_REPO", "/repo"))
YOLO_CANDIDATE = "artifacts/layerwise_normalized/brevitas_qonnx.onnx"
QUANTIZATION_OPSETS = {"onnx.brevitas": 1, "qonnx.custom_op.general": 1}
HLS_MVAU_MAX_SYNAPSE_FOLD = 1024
FUNCTIONAL_ATOL = 1e-3


def prepare_compiler_input(source, output):
    """Declare the quantization opsets omitted by the older exports."""
    model = onnx.load(source)
    declared = {opset.domain for opset in model.opset_import}
    used_domains = {node.domain for node in model.graph.node}
    added = sorted((used_domains - declared) & QUANTIZATION_OPSETS.keys())
    for domain in added:
        model.opset_import.append(onnx.helper.make_opsetid(domain, QUANTIZATION_OPSETS[domain]))
    onnx.checker.check_model(model)
    if not added:
        return source, added
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return output, added


def apply_hls_mvau_simd_minimum(model):
    """Keep each HLS MVAU's synapse fold within the backend limit."""
    changes = []
    for node in model.get_nodes_by_op_type("MVAU_hls"):
        instance = getCustomOp(node)
        matrix_width = instance.get_nodeattr("MW")
        original_simd = instance.get_nodeattr("SIMD")
        if matrix_width <= HLS_MVAU_MAX_SYNAPSE_FOLD * original_simd:
            continue
        simd = next(
            factor for factor in divisors(matrix_width)
            if matrix_width <= HLS_MVAU_MAX_SYNAPSE_FOLD * factor
        )
        instance.set_nodeattr("SIMD", simd)
        changes.append({
            "layer": node.name,
            "matrix_width": matrix_width,
            "original_simd": original_simd,
            "simd": simd,
            "synapse_fold": matrix_width // simd,
        })
    return changes


def step_adapt_streamlined_model(model, cfg):
    from finn_adapt import (
        move_resnet_activation_scales,
        move_yolo_spatial_routing_to_nhwc,
        move_yolo_splits_before_activation,
        move_yolo_threshold_before_maxpool,
        move_yolo_thresholds_before_routing,
        prepare_yolo_head_routing,
        use_int16_resnet_input,
    )

    model = steps.step_streamline(model, cfg)
    model_name = os.environ["ISP_FINN_MODEL"]
    evidence = {"model": model_name}
    if model_name == "ResNet18":
        fractional_bits = os.environ.get("ISP_RESNET_INPUT_FRAC_BITS")
        if fractional_bits is not None:
            bits = int(fractional_bits)
            use_int16_resnet_input(model, bits)
            evidence["input"] = {"finn_datatype": "INT16", "fractional_bits": bits, "scale": 2.0 ** -bits}
        model, moved = move_resnet_activation_scales(model)
        evidence["moved_activation_scales"] = moved
    else:
        model, moved = move_yolo_spatial_routing_to_nhwc(model)
        evidence["nhwc_routing_nodes"] = moved
        model, thresholds = move_yolo_thresholds_before_routing(model)
        evidence["moved_routing_thresholds"] = thresholds
        model, splits = move_yolo_splits_before_activation(model)
        evidence["splits_on_integer_accumulators"] = splits
        model, maxpools = move_yolo_threshold_before_maxpool(model)
        evidence["maxpools_on_unsigned_codes"] = maxpools
        model, head = prepare_yolo_head_routing(model)
        evidence["head_routing"] = head
        if thresholds.get("Resize"):
            # The stock conversion phase dispatches InferUpsample only for Upsample.
            model = model.transform(steps.to_hw.InferUpsample())
    (OUTPUT / "adaptation.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return model


def configure_native_hls_headers():
    """Keep the host glibc headers after the Vitis C++ standard library."""
    from finn.custom_op.fpgadataflow import templates

    include_dirs = ("/usr/include/x86_64-linux-gnu", "/usr/include")
    # A previous launcher placed /usr/include in CPLUS_INCLUDE_PATH. That can
    # hide stdlib.h from the GCC cstdlib wrapper's #include_next directive.
    for name in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        value = os.environ.get(name)
        if value:
            paths = [entry for entry in value.split(os.pathsep)
                     if entry.rstrip("/") not in include_dirs]
            if paths:
                os.environ[name] = os.pathsep.join(paths)
            else:
                del os.environ[name]

    anchor = '-I$config_customhlsdir"'
    flags = " ".join(f"-idirafter {path}" for path in include_dirs)
    if templates.ipgentcl_template.count(anchor) != 1:
        raise RuntimeError("Cannot add native HLS system header paths to the FINN IP template.")
    templates.ipgentcl_template = templates.ipgentcl_template.replace(
        anchor, f'{anchor[:-1]} {flags}"', 1
    )
    print(f"Vitis HLS system header flags: {flags}", flush=True)


def prepare_functional_reference(model, cfg, model_name):
    """Run the quantized software graph at the same interface used by stitched RTL."""
    import numpy as np
    from qonnx.core.onnx_exec import execute_onnx

    data = Path(cfg.output_dir) / "functional_reference"
    data.mkdir(parents=True, exist_ok=True)
    input_name = model.get_first_global_in()
    output_name = model.get_first_global_out()
    shape = tuple(model.get_tensor_shape(input_name))
    if shape[0] != 1:
        raise RuntimeError(f"Expected a single-image model input, got {shape}")
    rng = np.random.default_rng(2634)
    sample = rng.uniform(0, 1, size=shape).astype(np.float32)
    if model_name in ("CNV", "ResNet18"):
        sample = sample * 2 - 1
    if model.get_tensor_datatype(input_name).is_integer():
        # ResNet consumes signed fixed-point codes with 12 fractional bits.
        scale = 4096 if model.get_tensor_datatype(input_name).name == "INT16" else 1
        sample = np.rint(sample * scale).astype(np.float32)
    expected = execute_onnx(model, {input_name: sample})[output_name]
    if not np.isfinite(expected).all():
        raise RuntimeError("The software reference contains non-finite values.")
    np.save(data / "input.npy", sample)
    np.save(data / "expected_output.npy", expected)
    (data / "reference.json").write_text(json.dumps({
        "model": model_name, "seed": 2634, "input_shape": list(sample.shape),
        "input_datatype": model.get_tensor_datatype(input_name).name,
        "output_shape": list(expected.shape), "atol": FUNCTIONAL_ATOL, "rtol": 1e-5
    }, indent=2), encoding="utf-8")
    print(f"Software reference ready for {model_name}: {sample.shape} -> {expected.shape}", flush=True)


def main():
    started = monotonic()
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--probe", action="store_true", help="Stop after graph-to-hardware conversion")
    modes.add_argument("--prepare-target-graph", action="store_true",
                       help="Specialize the graph for the selected FPGA and generate estimates without synthesis")
    modes.add_argument("--codegen", action="store_true", help="Generate RTL and HLS inputs without synthesis")
    args = parser.parse_args()
    model_name = os.environ["ISP_FINN_MODEL"]
    saved_yolo_diagnostic = os.environ.get("ISP_SAVED_YOLO_DIAGNOSTIC") == "1"
    if saved_yolo_diagnostic and (model_name != "YOLOv8n" or not args.probe):
        parser.error("The saved YOLOv8n candidate is available only in --probe mode.")
    reference = REPO / MODELS[model_name]
    source = reference
    if model_name == "YOLOv8n":
        source = (Path("/previous") if saved_yolo_diagnostic else OUTPUT) / YOLO_CANDIDATE
    elif model_name == "ResNet18" and os.environ.get("ISP_RESNET_CHANNELS_LAST") == "1":
        source = reference.with_name("resnet18-channels-last-clean.onnx")
    compiler_copy = OUTPUT / "artifacts" / f"{source.stem}-finn-input.onnx"
    source, added_opsets = prepare_compiler_input(source, compiler_copy)
    part = os.environ["ISP_FPGA_PART"]
    clock = float(os.environ["ISP_CLOCK_NS"])
    report = {
        "model": model_name,
        "reference": str(reference),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "compiler_input": str(source),
        "compiler_input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "added_opset_imports": {domain: QUANTIZATION_OPSETS[domain] for domain in added_opsets},
        "part": part,
        "clock_ns": clock,
        "phase": "convert_to_hw" if args.probe else (
            "target_graph" if args.prepare_target_graph else "codegen" if args.codegen else "ooc_synthesis"
        ),
        "completed_steps": [],
        "passed": False,
    }
    if saved_yolo_diagnostic:
        report["numerical_verification"] = "unverified: saved candidate for graph diagnostics only"
    output_products = []
    if args.codegen or args.prepare_target_graph:
        output_products = [DataflowOutputType.ESTIMATE_REPORTS]
    elif not args.probe:
        output_products = [
            DataflowOutputType.ESTIMATE_REPORTS,
            DataflowOutputType.STITCHED_IP,
            DataflowOutputType.OOC_SYNTH,
        ]
        if os.environ.get("ISP_FOLD_RTLSIM") == "1":
            output_products.append(DataflowOutputType.RTLSIM_PERFORMANCE)
    folding_config = os.environ.get("ISP_FINN_FOLDING_CONFIG")
    if folding_config:
        config_path = Path(folding_config).resolve(strict=True)
        report["folding_config"] = str(config_path)
        report["folding_config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()

    cfg = DataflowBuildConfig(
        output_dir=str(OUTPUT / "finn"),
        synth_clk_period_ns=clock,
        fpga_part=part,
        generate_outputs=output_products,
        folding_config_file=report.get("folding_config"),
        enable_build_pdb_debug=False,
    )

    native_synthesis = "ISP_FINN_OUTPUT" in os.environ and not (
        args.codegen or args.probe or args.prepare_target_graph
    )
    if native_synthesis and model_name == "CNV":
        # CNV is a linear pipeline. The functional test checks its static FIFOs.
        cfg.auto_fifo_depths = False
    resume_optimized = os.environ.get("ISP_FINN_RESUME_OPTIMIZED")
    verified_fold = os.environ.get("ISP_FINN_VERIFIED_FOLD")
    if verified_fold and (not native_synthesis or model_name != "YOLOv8n" or resume_optimized):
        raise ValueError("A verified folding checkpoint requires native YOLOv8n synthesis.")
    result_file = Path(cfg.output_dir) / "functional_check.json"

    def step_generate_functional_reference(model, cfg):
        prepare_functional_reference(model, cfg, model_name)
        return model

    def step_verify_post_synthesis(model, cfg):
        from finn_post_synth import verify_routed_model

        output = Path(cfg.output_dir)
        if not (output / "report/ooc_synth_and_timing.json").is_file():
            raise RuntimeError("No complete Vivado implementation report for the functional test.")
        milestones = {
            "elapsed_to_vivado_report_seconds": round(monotonic() - started, 3),
            "resumed_optimized_graph": bool(resume_optimized),
        }
        (output / "build_milestones.json").write_text(json.dumps(milestones, indent=2), encoding="utf-8")
        try:
            result = verify_routed_model(model, cfg, FUNCTIONAL_ATOL)
        except Exception as error:
            result = {"status": "error", "scope": "post_route_functional_netlist",
                      "error": str(error)}
        result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Post-synthesis functional verification: {result['status']}", flush=True)
        return model

    def step_check_hls_folding(model, cfg):
        changes = apply_hls_mvau_simd_minimum(model)
        report["hls_mvau_simd_adjustments"] = changes
        for change in changes:
            print(
                f'{change["layer"]}: SIMD {change["original_simd"]} -> {change["simd"]}, '
                f'MW={change["matrix_width"]}, synapse fold={change["synapse_fold"]}',
                flush=True,
            )
        return model

    cfg.inject_steps_after["step_apply_folding_config"] = [step_check_hls_folding]

    if model_name == "YOLOv8n" and not args.probe:
        from finn.util.basic import is_versal

        if not is_versal(part):
            from finn_yolo_activation import select_hls_activation

            cfg.inject_steps_before["step_specialize_layers"] = [select_hls_activation]

    def step_verify_model_coverage(model, cfg):
        parent_path = Path(cfg.output_dir) / "intermediate_models/dataflow_parent.onnx"
        parent = ModelWrapper(str(parent_path))
        graph = parent.graph
        inputs = {value.name for value in graph.input}
        outputs = {value.name for value in graph.output}
        partitions = [node for node in graph.node if node.op_type == "StreamingDataflowPartition"]
        layout = []
        output_assembly = []
        unsupported = []
        for node in graph.node:
            if node.op_type == "StreamingDataflowPartition":
                continue
            entry = {"name": node.name, "op": node.op_type}
            if node.op_type == "Transpose" and (
                node.input[0] in inputs or node.output[0] in outputs
            ):
                layout.append(entry)
            elif (
                model_name == "YOLOv8n" and node.op_type == "Concat"
                and len(partitions) == 1 and set(node.input) == set(partitions[0].output)
                and len(graph.output) == 1 and list(node.output) == [graph.output[0].name]
                and onnx.helper.get_node_attr_value(node, "axis") == 1
                and [parent.get_tensor_shape(name) for name in node.input] == [
                    [1, 2, 8400], [1, 2, 8400], [1, 80, 8400],
                ]
                and parent.get_tensor_shape(node.output[0]) == [1, 84, 8400]
            ):
                output_assembly.append(entry)
            else:
                unsupported.append(entry)
        report["dataflow_coverage"] = {
            "partitions": len(partitions),
            "hardware_nodes": len(model.graph.node),
            "interface_transposes": layout,
            "output_assembly": output_assembly,
            "outside_dataflow": unsupported,
        }
        if len(partitions) != 1 or not model.graph.node or unsupported:
            raise RuntimeError("FINN did not map the full model computation. See hardware.json.")
        return model

    if not args.probe:
        build_steps = hw_codegen_dataflow_steps if args.codegen else default_build_dataflow_steps
        cfg.steps = [
            step_adapt_streamlined_model if step == "phase_optimize_model" and model_name != "CNV" else step
            for step in build_steps
        ]
        if not args.codegen:
            coverage_index = cfg.steps.index("phase_convert_to_hardware") + 1
            cfg.steps.insert(coverage_index, step_verify_model_coverage)
            if native_synthesis and not (resume_optimized or verified_fold):
                cfg.inject_steps_before["phase_convert_to_hardware"] = [step_generate_functional_reference]
    if args.prepare_target_graph:
        cfg.stop_step = "phase_optimize_hardware"
    if resume_optimized:
        snapshots = Path(cfg.output_dir) / "intermediate_models"
        source_graph = snapshots / "step_transpose_decomposition.onnx"
        from finn.util.basic import is_versal

        if not is_versal(part):
            from finn_yolo_activation import register_hls_activation

            register_hls_activation()
        reference_graph = snapshots / "step_adapt_streamlined_model.onnx"
        parent_path = snapshots / "dataflow_parent.onnx"
        parent = ModelWrapper(str(parent_path))
        partition, = parent.get_nodes_by_op_type("StreamingDataflowPartition")
        getCustomOp(partition).set_nodeattr("model", str(source_graph))
        parent.save(str(parent_path))
        if args.prepare_target_graph:
            cfg.steps = ["step_generate_estimate_reports"]
            cfg.stop_step = None
        else:
            cfg.steps = ["step_set_fifo_depths", "step_generate_estimate_reports", "phase_build_hardware",
                         "phase_generate_outputs"]
        report["resume_optimized_from"] = resume_optimized
        report["resume_checkpoint"] = str(source_graph)
        report["dataflow_coverage"] = json.loads(
            (Path(resume_optimized) / "hardware.json").read_text(encoding="utf-8")
        )["dataflow_coverage"]
    if verified_fold:
        from finn_yolo_activation import register_hls_activation

        register_hls_activation()
        manifest_path = Path(verified_fold).resolve(strict=True)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prepared_fifo_path = os.environ.get("ISP_FINN_YOLO_PREPARED_FIFOS")
        folding_part = manifest.get("part")
        if folding_part != part and not prepared_fifo_path:
            raise ValueError("A different FPGA requires a checked FIFO graph for the build target.")
        if (manifest.get("status"), manifest.get("model"), manifest.get("config_sha256")) != (
            "passed", model_name, report.get("folding_config_sha256"),
        ):
            raise ValueError("Verified folding does not match this build.")
        out = Path(cfg.output_dir)
        snapshots = out / "intermediate_models"
        snapshots.mkdir(parents=True, exist_ok=True)
        source_graph = snapshots / "checked_partition.onnx"

        def copy_checked(source_path, target_path, digest_key):
            content = source_path.read_bytes()
            if hashlib.sha256(content).hexdigest() != manifest[digest_key]:
                raise ValueError(f"Verification hash mismatch for {source_path}")
            target_path.write_bytes(content)

        copy_checked(manifest_path.with_name("checked_partition.onnx"), source_graph, "partition_sha256")
        parent_path = snapshots / "dataflow_parent.onnx"
        copy_checked(Path(manifest["parent"]), parent_path, "parent_sha256")
        parent = ModelWrapper(str(parent_path))
        partition, = parent.get_nodes_by_op_type("StreamingDataflowPartition")
        getCustomOp(partition).set_nodeattr("model", str(source_graph))
        parent.save(str(parent_path))
        vectors = out / "functional_reference"
        vectors.mkdir(exist_ok=True)
        reference = Path(manifest["reference_dir"])
        copy_checked(reference / "input.npy", vectors / "input.npy", "input_sha256")
        copy_checked(manifest_path.with_name("actual_output.npy"), vectors / "expected_output.npy", "output_sha256")
        metadata = json.loads((reference / "reference.json").read_text(encoding="utf-8"))
        metadata.update(oracle="verified_folded_partition_with_polynomial_activation",
                        verification=str(manifest_path))
        (vectors / "reference.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        cfg.steps = [step_verify_model_coverage, "step_minimize_bit_width", "step_transpose_decomposition",
                     "step_set_fifo_depths", "step_generate_estimate_reports", "phase_build_hardware",
                     "phase_generate_outputs"]
        report["verified_folding_checkpoint"] = str(manifest_path)
        if prepared_fifo_path:
            fifo_manifest = Path(prepared_fifo_path).resolve(strict=True)
            fifo_information = json.loads(fifo_manifest.read_text(encoding="utf-8"))
            if fifo_information["part"] != part:
                raise ValueError("Prepared FIFO depths target a different FPGA.")
            prepared = fifo_manifest.with_name("fifo_sized_partition.onnx").read_bytes()
            prepared_digest = hashlib.sha256(prepared).hexdigest()
            if prepared_digest != fifo_information["sized_partition_sha256"]:
                raise ValueError("The prepared FIFO partition changed after sizing.")
            if folding_part != part:
                checked = json.loads(fifo_manifest.with_name("fifo_check.json").read_text(encoding="utf-8"))
                if (checked.get("status"), checked.get("part"), checked.get("partition_sha256"),
                        checked.get("max_abs_error")) != ("passed", part, prepared_digest, 0):
                    raise ValueError("The target FIFO partition requires a passing exact software check.")
            source_graph = snapshots / "fifo_sized_partition.onnx"
            source_graph.write_bytes(prepared)
            cfg.steps = [step_verify_model_coverage, "step_generate_estimate_reports", "phase_build_hardware",
                         "phase_generate_outputs"]
            report["analytical_fifo_manifest"] = str(fifo_manifest)
        print(f"Starting from the verified folded graph: {source_graph}", flush=True)
    if native_synthesis:
        # wsl.exe --exec does not create a shell-provided PWD. CallHLS uses it.
        os.environ["PWD"] = str(Path.cwd())
        wait_group = os.environ.get("ISP_FINN_WAIT_FOR_VIVADO_GROUP")
        if wait_group:
            def wait_for_other_implementation(model, cfg):
                print(f"Waiting for process group {wait_group} before full Vivado implementation", flush=True)
                while True:
                    try:
                        os.killpg(int(wait_group), 0)
                    except ProcessLookupError:
                        break
                    sleep(10)
                # Vivado sub-synthesis jobs can each use several GiB.
                os.environ["NUM_DEFAULT_WORKERS"] = "1"
                return model

            cfg.inject_steps_before["phase_generate_outputs"] = [wait_for_other_implementation]
        cfg.inject_steps_after["phase_generate_outputs"] = [step_verify_post_synthesis]
    Path(os.environ.get("FINN_BUILD_DIR", "/experiment/build")).mkdir(parents=True, exist_ok=True)
    try:
        if args.probe:
            snapshots = OUTPUT / "graph"
            snapshots.mkdir(exist_ok=True)
            model = ModelWrapper(str(source))
            streamline = steps.step_streamline if model_name == "CNV" else step_adapt_streamlined_model
            for step in (steps.step_qonnx_to_finn, steps.step_tidy_up, streamline, steps.step_convert_to_hw):
                report["current_step"] = step.__name__
                print(f"Running {step.__name__}", flush=True)
                model = step(model, cfg)
                model.save(str(snapshots / (step.__name__ + ".onnx")))
                report["completed_steps"].append({
                    "step": step.__name__,
                    "operators": dict(Counter(f"{node.domain}::{node.op_type}" for node in model.graph.node)),
                })
            report["outside_dataflow"] = [
                {"name": node.name, "op": node.op_type}
                for node in model.graph.node
                if not node.domain.startswith("finn.custom_op.fpgadataflow")
            ]
        else:
            from finn.builder.build_dataflow import build_dataflow_cfg

            # The native launcher sets ISP_FINN_OUTPUT. Docker uses /experiment.
            if native_synthesis:
                configure_native_hls_headers()
            if resume_optimized:
                if native_synthesis:
                    step_generate_functional_reference(ModelWrapper(str(reference_graph)), cfg)
                print(f"Continuing after transpose decomposition: {source_graph}", flush=True)
            stitch_context = nullcontext()
            if model_name == "YOLOv8n" and not args.prepare_target_graph:
                from finn_yolo_stitch import stitch_by_operand

                previous_hls = os.environ.get("ISP_FINN_YOLO_REUSE_HLS")
                stitch_context = stitch_by_operand(
                    Path(previous_hls) if previous_hls else None,
                    prepared_fifos=bool(os.environ.get("ISP_FINN_YOLO_PREPARED_FIFOS")),
                )
            with stitch_context:
                if build_dataflow_cfg(str(source_graph if resume_optimized or verified_fold else source), cfg) != 0:
                    raise RuntimeError("FINN build failed. See finn/build_dataflow.log.")
            if args.prepare_target_graph:
                snapshots = OUTPUT / "finn/intermediate_models"
                checkpoint = snapshots / "step_transpose_decomposition.onnx"
                specialized = ModelWrapper(str(checkpoint))
                report["target_graph"] = str(checkpoint)
                report["target_operators"] = dict(Counter(node.op_type for node in specialized.graph.node))
            elif args.codegen:
                generated = ModelWrapper(str(OUTPUT / "finn/intermediate_models/step_hw_codegen.onnx"))
                report["layers"] = []
                for node in generated.graph.node:
                    code_directory = getCustomOp(node).get_nodeattr("code_gen_dir_ipgen")
                    directory = Path(code_directory)
                    if not code_directory or not directory.is_dir() or not any(directory.iterdir()):
                        raise RuntimeError(f"No generated hardware files for {node.name}: {code_directory}")
                    report["layers"].append({"name": node.name, "op": node.op_type, "directory": str(directory)})
                if not report["layers"]:
                    raise RuntimeError("FINN reported code generation for an empty graph.")
            elif not (OUTPUT / "finn/report/ooc_synth_and_timing.json").is_file():
                raise RuntimeError("FINN did not produce an out-of-context synthesis report.")
        report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        if native_synthesis:
            if result_file.is_file():
                report["functional"] = json.loads(result_file.read_text(encoding="utf-8"))
            else:
                report["functional"] = {"status": "not_run", "scope": "post_route_functional_netlist"}
                result_file.parent.mkdir(parents=True, exist_ok=True)
                result_file.write_text(json.dumps(report["functional"], indent=2), encoding="utf-8")
            report["implementation_report_exists"] = (Path(cfg.output_dir) / "report/ooc_synth_and_timing.json").is_file()
        (OUTPUT / "hardware.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
