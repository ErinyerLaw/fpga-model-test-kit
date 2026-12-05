"""Validate a FINN folding configuration without starting synthesis."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from finn.builder.build_dataflow_steps import step_apply_folding_config
from finn.core.onnx_exec import execute_onnx
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from cnv_folding_study import PART
from finn_build import apply_hls_mvau_simd_minimum, prepare_functional_reference


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_streams(model):
    folded = model.transform(InsertDWC()).transform(SpecializeLayers(PART))
    edges = 0
    for node in folded.graph.node:
        instance = getCustomOp(node)
        for index, name in enumerate(node.input):
            predecessor = folded.find_producer(name)
            if predecessor is None:
                continue
            width_out = getCustomOp(predecessor).get_outstream_width(list(predecessor.output).index(name))
            width_in = instance.get_instream_width(index)
            if width_out != width_in:
                raise ValueError(f"{predecessor.name} -> {node.name}: {width_out} != {width_in} bits")
            edges += 1
    return edges


def execute_partition(parent_path, child_path, sample):
    parent = ModelWrapper(str(parent_path))
    partitions = parent.get_nodes_by_op_type("StreamingDataflowPartition")
    if len(partitions) != 1:
        raise ValueError(f"Expected a single FINN partition, found {len(partitions)}")
    getCustomOp(partitions[0]).set_nodeattr("model", str(child_path))
    return execute_onnx(parent, {parent.get_first_global_in(): sample})[parent.get_first_global_out()]


def software_partition(model, path, exact_sigmoid=False):
    model = ModelWrapper(model.model.SerializeToString())
    for node in model.graph.node:
        if exact_sigmoid and node.op_type == "PWPolyF_hls":
            if getCustomOp(node).get_nodeattr("func") != "sigmoid":
                raise ValueError(f"Unexpected activation in {node.name}")
            node.op_type = "Sigmoid"
            node.domain = ""
            del node.attribute[:]
        elif node.op_type.endswith(("_hls", "_rtl")):
            node.op_type = node.op_type.rsplit("_", 1)[0]
            node.domain = "finn.custom_op.fpgadataflow"
    model.save(str(path))
    return path


def verify_polynomial_cpp(model):
    activations = {}
    for node in model.get_nodes_by_op_type("PWPolyF_hls"):
        op = getCustomOp(node)
        settings = tuple(op.get_nodeattr(key) for key in ("func", "K", "degree"))
        activations.setdefault(settings, op)
    if not activations:
        raise ValueError("The checked YOLOv8n graph has no HLS activations.")
    data = np.linspace(-32, 32, 65537, dtype=np.float32)
    vector = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    errors = []
    for op in activations.values():
        with TemporaryDirectory(prefix="finn-activation-check-") as temporary:
            folder = Path(temporary)
            op.generate_params(model, folder)
            source = folder / "test.cpp"
            library = folder / "test.so"
            source.write_text('#include "activation.hpp"\nextern "C" void evaluate(const float* x, float* y, int n) {\n'
                              '    for (int i = 0; i < n; ++i) y[i] = activate(x[i]);\n}\n', encoding="utf-8")
            subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                            str(source), "-o", str(library)], check=True)
            evaluate = ctypes.CDLL(str(library)).evaluate
            evaluate.argtypes = [vector, vector, ctypes.c_int]
            evaluate.restype = None
            output = np.empty_like(data)
            evaluate(data, output, data.size)
            node = op.onnx_node
            ctx = {node.input[0]: data}
            op.execute_node(ctx, model.graph)
            expected = ctx[node.output[0]]
            np.testing.assert_array_equal(output, expected)
            errors.append(float(np.max(np.abs(output - expected))))
    return {"variants": len(activations), "values_per_variant": data.size, "max_abs_error": max(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("CNV", "ResNet18", "YOLOv8n"))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    if args.model == "YOLOv8n":
        from finn_yolo_activation import register_hls_activation

        register_hls_activation()

    checkpoints = args.baseline / "intermediate_models"
    source = checkpoints / "step_specialize_layers.onnx"
    parent = checkpoints / "dataflow_parent.onnx"
    baseline = ModelWrapper(str(source))
    model = step_apply_folding_config(baseline, SimpleNamespace(folding_config_file=str(args.config)))
    if apply_hls_mvau_simd_minimum(model):
        raise ValueError("The candidate requires an additional MVAU SIMD correction.")
    for node in model.graph.node:
        op = getCustomOp(node)
        if node.op_type in ("MVAU_hls", "MVAU_rtl"):
            if op.get_nodeattr("MW") % op.get_nodeattr("SIMD") or op.get_nodeattr("MH") % op.get_nodeattr("PE"):
                raise ValueError(f"Invalid folding in {node.name}")
        if node.op_type == "PWPolyF_hls" and op.get_nodeattr("NumChannels") % op.get_nodeattr("PE"):
            raise ValueError(f"Invalid folding in {node.name}")
    edges = check_streams(model)
    child = args.destination / "checked_partition.onnx"
    model.save(str(child))
    print(f"{args.model}: {edges} matching stream edges, {len(model.graph.node)} hardware nodes", flush=True)

    reference = args.baseline / "functional_reference"
    if not (reference / "reference.json").is_file():
        graph = ModelWrapper(str(checkpoints / "step_adapt_streamlined_model.onnx"))
        prepare_functional_reference(graph, SimpleNamespace(output_dir=args.destination), args.model)
        reference = args.destination / "functional_reference"
    settings = json.loads((reference / "reference.json").read_text(encoding="utf-8"))
    sample = np.load(reference / "input.npy", allow_pickle=False)
    expected = np.load(reference / "expected_output.npy", allow_pickle=False)
    software_child = software_partition(model, args.destination / "checked_partition_software.onnx")
    output = execute_partition(parent, software_child, sample)
    np.save(args.destination / "actual_output.npy", output)
    comparisons = {}
    if args.model == "YOLOv8n":
        exact = software_partition(model, args.destination / "checked_partition_exact_sigmoid.onnx", exact_sigmoid=True)
        exact_output = execute_partition(parent, exact, sample)
        np.testing.assert_allclose(exact_output, expected, rtol=settings["rtol"], atol=settings["atol"])
        before = software_partition(ModelWrapper(str(source)), args.destination / "unfolded_partition_software.onnx")
        before_output = execute_partition(parent, before, sample)
        np.testing.assert_array_equal(output, before_output)
        error = np.abs(output - expected)
        comparisons = {"exact_sigmoid_max_abs_error": float(np.max(np.abs(exact_output - expected))),
                       "folding_max_abs_error": float(np.max(np.abs(output - before_output))),
                       "approximation_bbox_max_abs_error_px": float(np.max(error[:, :4])),
                       "approximation_bbox_mean_abs_error_px": float(np.mean(error[:, :4])),
                       "approximation_score_max_abs_error": float(np.max(error[:, 4:])),
                       "activation_cpp": verify_polynomial_cpp(model)}
    else:
        np.testing.assert_allclose(output, expected, rtol=settings["rtol"], atol=settings["atol"])
    result = {
        "status": "passed", "model": args.model, "part": PART, "scope": "folded_onnx_software_execution",
        "stream_edges": edges, "config": str(args.config.resolve()), "config_sha256": sha256(args.config),
        "partition_sha256": sha256(child), "parent": str(parent.resolve()), "parent_sha256": sha256(parent),
        "reference_dir": str(reference.resolve()), "input_sha256": sha256(reference / "input.npy"),
        "expected_sha256": sha256(reference / "expected_output.npy"), "output_sha256": sha256(args.destination / "actual_output.npy"),
        "values": output.size,
        "max_abs_error": float(np.max(np.abs(output - expected))),
        "atol": settings["atol"], "rtol": settings["rtol"], **comparisons,
    }
    (args.destination / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
