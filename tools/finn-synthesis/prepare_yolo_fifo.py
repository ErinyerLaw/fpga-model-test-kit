"""Estimate YOLOv8n FIFO depths with FINN's upstream analytical sizer."""

import argparse
from collections import Counter
from functools import partial
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import finn.transformation.fpgadataflow as fpgadataflow
import finn.util
import numpy as np
from finn.analysis.fpgadataflow.dataflow_performance import dataflow_performance
from finn.analysis.fpgadataflow.res_estimation import res_estimation
from finn.custom_op.fpgadataflow.outer_shuffle import _NestSim
from finn.transformation.fpgadataflow import derive_characteristic
from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.fpgadataflow import is_hls_node, is_rtl_node
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames

from finn_yolo_activation import register_hls_activation
from finn_yolo_stitch import bypass_yolo_shuffle


PART = "xcu250-figd2104-2-e"


def load_sizer(repo):
    source = repo / "src/finn"
    transformations = source / "transformation/fpgadataflow"
    fpgadataflow.__path__.append(str(transformations))
    finn.util.__path__.append(str(source / "util"))
    spec = importlib.util.spec_from_file_location("upstream_finn_characteristic", transformations / "derive_characteristic.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    derive_characteristic.is_stream_join = upstream.is_stream_join
    from finn.transformation.fpgadataflow.fifo_sizing import derive_fifo_sizes, tav
    from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import get_tree_model

    return upstream, derive_fifo_sizes, tav, get_tree_model


def prepare_shuffle_profile(op, hls_cache):
    name = op.onnx_node.name
    code = next(hls_cache.glob(f"code_gen_ipgen_{name}_*/top_{name}.cpp"))
    parameters = re.search(r"input_gen<([-\d,\s]+)>", code.read_text(encoding="utf-8"))
    if not parameters:
        raise ValueError(f"Could not read the generated loop for {name}")
    _, words, *nest_args = map(int, parameters[1].split(","))
    nest = _NestSim(True, words, *nest_args)
    depth = 1 << (nest.max_rp_retract + 5).bit_length()
    reports = code.parent / f"project_{name}/sol1/syn/report"
    report, = reports.glob("input_gen*_csynth.xml")
    ii = int(ElementTree.parse(report).findtext(".//PipelineInitiationInterval"))
    op.get_buffer_depth = lambda: depth
    op.get_input_gen_ii = lambda: ii
    return words, nest, depth, ii


def finite_shuffle_schedule(parameters, cycles):
    words, nest, depth, ii = parameters
    reads = np.zeros(cycles + 4 * ii, dtype=np.int32)
    writes = np.zeros_like(reads)
    write_ptr = [0] * 4
    read_ptr = free_ptr = 0
    pending = False
    produced = 0
    for cycle in range(0, len(reads), ii):
        write_ptr[1:] = write_ptr[:-1]
        if write_ptr[0] - free_ptr < depth and write_ptr[0] < words:
            write_ptr[0] += 1
            reads[cycle] = 1
        if pending:
            writes[cycle] = 1
            produced += 1
            if produced == words:
                return reads[: cycle + ii], writes[: cycle + ii]
        pending = read_ptr < write_ptr[-1]
        if pending:
            advance_read, advance_free, _ = nest.tick()
            read_ptr += advance_read
            free_ptr += advance_free
    raise ValueError(f"Shuffle schedule produced {produced} of {words} words in {cycles} cycles")


def channel_port_profiles(rows, folds, first_cycle):
    """Expand the cached row for port 0 into the staggered HLS port schedules."""
    words_per_vector = sum(folds)
    if min(folds) <= 0 or rows.shape[1] % (2 * words_per_vector):
        raise ValueError(f"Port profile length does not match channel groups {folds}")
    cycles = np.arange(rows.shape[1], dtype=np.int32)
    expanded = np.empty((len(folds), len(cycles)), dtype=np.int32)
    offset = first_cycle
    for row, words in zip(expanded, folds):
        np.cumsum((cycles - offset) % words_per_vector < words, dtype=np.int32, out=row)
        offset += words
    if not np.array_equal(expanded[0], rows[0]):
        raise ValueError("Port 0 differs from the cached FINN tree profile")
    return expanded


def size_model(source, repo, work, hls_cache, part=PART, join_windows=False):
    from finn_night import native_tool_env

    os.environ.update(native_tool_env())
    register_hls_activation()
    upstream, solver, tav, get_tree_model = load_sizer(repo)
    model = ModelWrapper(str(source)).transform(InsertDWC()).transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames()).transform(AnnotateCycles())
    profiles = {}
    profile_periods = {}
    coverage = Counter()
    missing = Counter()
    period = int(model.analysis(dataflow_performance)["max_cycles"])
    for node in model.graph.node:
        if not (is_hls_node(node) or is_rtl_node(node)):
            continue
        if node.op_type == "DuplicateStreams_hls" or upstream.is_stream_join(node):
            coverage["fork_or_join"] += 1
            continue
        op = getCustomOp(node)
        paths = [work / f"{node.name}_{index}.npy.gz" for index in (0, 1)]
        if all(path.is_file() for path in paths):
            with gzip.open(paths[0], "rb") as stream:
                node_period = int(np.load(stream, allow_pickle=False)[1]) // 2
        else:
            shuffle = None
            identity_shuffle = node.op_type == "OuterShuffle_hls" and bypass_yolo_shuffle(op)
            if node.op_type == "OuterShuffle_hls" and not identity_shuffle:
                shuffle = prepare_shuffle_profile(op, hls_cache)
            if identity_shuffle:
                words = int(np.prod(op.get_folded_input_shape()[:-1]))
                stream = np.ones(words, dtype=np.int32)
                tree = tav.flat_characteristic_leaf(stream, stream, node.name)
            elif node.op_type == "Pool_hls" and "IFMDim" not in op.get_nodeattr_types():
                # The older kernel receives the window as a stream and emits
                # one result after the last word of each window.
                words = int(np.prod(op.get_folded_input_shape()[:-1]))
                window = int(np.prod(op.get_nodeattr("KernelSize")))
                if words != window * int(np.prod(op.get_folded_output_shape()[:-1])):
                    raise ValueError(f"Invalid streaming pool shape in {node.name}")
                reads = np.ones(words, dtype=np.int32)
                writes = np.zeros_like(reads)
                writes[window - 1 :: window] = 1
                tree = tav.flat_characteristic_leaf(reads, writes, node.name)
            else:
                try:
                    tree = get_tree_model(op)
                except AttributeError as error:
                    print(f"No compatible tree for {node.name}: {error}", flush=True)
                    tree = None
            if tree is None and node.op_type == "PWPolyF_hls":
                words = int(op.get_exp_cycles())
                stream = np.ones(words, dtype=np.int32)
                tree = tav.flat_characteristic_leaf(stream, stream, node.name)
            if tree is None and shuffle:
                cycles = int(op.get_nodeattr("cycles_estimate"))
                reads, writes = finite_shuffle_schedule(shuffle, cycles)
                tree = tav.flat_characteristic_leaf(reads, writes, node.name)
            if tree is None:
                missing[node.op_type] += 1
                continue
            cumulative = tree.cumulative(periods=2)
            node_period = cumulative.shape[0] // 2
            for index, path in enumerate(paths):
                tav.save_gaps_npy(np.asarray(cumulative[:, index], dtype=np.int32)[None, :], str(path))
        if node.op_type in ("StreamingConcat_hls", "StreamingSplit_hls"):
            coverage["split_concat_port_profiles"] += 1
        period = max(period, node_period)
        profile_periods[node.name] = node_period
        profiles[node.name] = paths
        coverage["profiled"] += 1
        if coverage["profiled"] % 100 == 0:
            print(f"Analytical profiles computed: {coverage['profiled']}", flush=True)
    print(f"FIFO profiles: {dict(coverage)}, unsupported: {dict(missing)}, period: {period}", flush=True)

    class LazyProfiles:
        def __init__(self, _model, nodes):
            self.nodes = {node.name: node for node in nodes}

        def __getitem__(self, name):
            paths = profiles.get(name)
            if paths is None:
                return None, None, {}, {}
            rows_in, rows_out = (tav.load_tav_npy(path) for path in paths)
            node = self.nodes[name]
            op = getCustomOp(node)
            if node.op_type == "StreamingConcat_hls":
                folds = [op.get_folded_input_shape(index)[-2] for index in range(len(node.input))]
                rows_in = channel_port_profiles(rows_in, folds, first_cycle=3)
            elif node.op_type == "StreamingSplit_hls":
                folds = [op.get_folded_output_shape(index)[-2] for index in range(len(node.output))]
                rows_out = channel_port_profiles(rows_out, folds, first_cycle=4)
            in_curves, out_curves = solver.stream_curves(node, op, rows_in, rows_out)
            return rows_in[0], rows_out[0], in_curves, out_curves

    with patch.object(solver, "read_node_tavs", LazyProfiles), patch.object(
        solver, "node_periods", lambda nodes, _: {node.name: profile_periods[node.name]
                                                   for node in nodes if node.name in profile_periods},
    ):
        if join_windows:
            # Keep the structural join floors, dropping the additional throughput
            # floors from the propagated timelines. This variant needs RTL validation.
            with patch.object(solver, "derive_chained_tav_depths", return_value={}):
                model = model.transform(solver.DeriveFIFOSizes(period=period))
        else:
            model = model.transform(solver.DeriveFIFOSizes(period=period))
    model = model.transform(InsertFIFO(create_shallow_fifos=True)).transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames()).transform(GiveReadableTensorNames())
    return model, dict(coverage), dict(missing), period


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="YOLOv8n step_transpose_decomposition.onnx")
    parser.add_argument("upstream", type=Path, help="Pinned FINN source checkout providing the analytical sizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--hls-cache", required=True, type=Path)
    parser.add_argument("--profiles-cache", type=Path)
    parser.add_argument("--part", default=PART, choices=(PART, "xcvu9p-flga2104-2-i"))
    parser.add_argument("--join-windows", action="store_true", help="Estimate a trial with structural join floors only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_sha256 = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if args.profiles_cache:
        expected = args.profiles_cache / "source_sha256.txt"
        if expected.read_text(encoding="utf-8").strip() != source_sha256:
            raise ValueError("The cached profiles belong to a different source partition.")
        model, coverage, missing, period = size_model(args.source, args.upstream, args.profiles_cache, args.hls_cache,
                                                      args.part, args.join_windows)
    else:
        with TemporaryDirectory(prefix="finn-fifo-tav-", dir=Path.home() / "amd-nightly") as temporary:
            model, coverage, missing, period = size_model(args.source, args.upstream, Path(temporary), args.hls_cache,
                                                          args.part, args.join_windows)
    fifo_nodes = model.get_nodes_by_op_type("StreamingFIFO_rtl")
    resources = model.analysis(partial(res_estimation, fpgapart=args.part))
    fifo_usage = {key: sum(resources[node.name].get(key, 0) for node in fifo_nodes)
                 for key in ("BRAM_18K", "URAM", "LUT")}
    partition = args.output / "fifo_sized_partition.onnx"
    model.save(str(partition))
    report = {"profiles": coverage, "missing_profiles": missing, "period_cycles": period,
              "part": args.part, "method": "join_window_estimate" if args.join_windows else "analytical_fifo_estimate",
              "source": str(args.source.resolve()),
              "source_sha256": source_sha256,
              "sized_partition_sha256": hashlib.sha256(partition.read_bytes()).hexdigest(),
              "fifo_count": len(fifo_nodes), "estimated_fifo_resources": fifo_usage,
              "fifos": {node.name: getCustomOp(node).get_nodeattr("depth") for node in fifo_nodes}}
    (args.output / "fifo_estimate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"FIFO resources: {fifo_usage}; {len(fifo_nodes)} FIFO nodes", flush=True)


if __name__ == "__main__":
    main()
