"""Retain FIFO capacity while storing groups of narrow stream words in UltraRAM."""

import argparse
import hashlib
import json
from pathlib import Path

from onnx import helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn.util.resource_models import _fifo_cost, _resolve


def add_converter(model, name, input_name, output_name, shape, dtype, in_width, out_width):
    domain = "finn.custom_op.fpgadataflow.rtl"
    return helper.make_node("StreamingDataWidthConverter_rtl", [input_name], [output_name], name=name,
                            domain=domain, backend="fpgadataflow", shape=shape, dataType=dtype,
                            inWidth=in_width, outWidth=out_width, inFIFODepths=[2], outFIFODepths=[2])


def new_tensor(model, original, shape, dtype):
    name = model.make_new_valueinfo_name()
    elem = model.get_tensor_valueinfo(original).type.tensor_type.elem_type
    model.graph.value_info.append(helper.make_tensor_value_info(name, elem, shape))
    model.set_tensor_datatype(name, dtype)
    return name


def pack_fifos(model):
    result = []
    nodes = []
    for node in list(model.graph.node):
        if node.op_type != "StreamingFIFO_rtl":
            nodes.append(node)
            continue
        op = getCustomOp(node)
        depth = op.get_nodeattr("depth")
        shape = list(op.get_nodeattr("folded_shape"))
        raw_width, padded_width = op.get_instream_width(), op.get_instream_width_padded()
        if _resolve(depth, padded_width, op.get_nodeattr("ram_style")) != "ultra":
            nodes.append(node)
            continue
        factor = max(p for p in (1, 2, 4, 8) if shape[-2] % p == 0 and raw_width * p <= max(72, raw_width))
        if factor == 1:
            nodes.append(node)
            continue
        packed_width = raw_width * factor
        packed_padded_width = 8 * ((packed_width + 7) // 8)
        packed_depth = (depth + factor - 1) // factor + 1
        # If the high bank picks BRAM, round up to one URAM-backed space.
        if _fifo_cost(packed_depth, packed_padded_width, "ultra").bram:
            packed_depth = (1 << max(packed_depth - 18, 1).bit_length()) + 17
        base_cost = _fifo_cost(depth, padded_width, "ultra")
        cost = _fifo_cost(packed_depth, packed_padded_width, "ultra")
        if cost.uram >= base_cost.uram or cost.bram:
            nodes.append(node)
            continue
        source, sink = node.input[0], node.output[0]
        normal_shape = list(op.get_nodeattr("normal_shape"))
        dtype = op.get_input_datatype()
        packed_in = new_tensor(model, source, normal_shape, dtype)
        packed_out = new_tensor(model, sink, normal_shape, dtype)
        pack = add_converter(model, f"{node.name}_pack", source, packed_in, normal_shape, dtype.name,
                             raw_width, packed_width)
        unpack = add_converter(model, f"{node.name}_unpack", packed_out, sink, normal_shape, dtype.name,
                               packed_width, raw_width)
        node.input[0], node.output[0] = packed_in, packed_out
        op.set_nodeattr("folded_shape", [*shape[:-2], shape[-2] // factor, shape[-1] * factor])
        op.set_nodeattr("depth", packed_depth)
        op.set_nodeattr("ram_style", "ultra")
        assert packed_depth * factor >= depth
        assert tuple(getCustomOp(pack).get_folded_output_shape()) == tuple(op.get_folded_input_shape())
        assert tuple(getCustomOp(unpack).get_folded_input_shape()) == tuple(op.get_folded_output_shape())
        nodes.extend((pack, node, unpack))
        result.append(dict(fifo=node.name, old_depth=depth, packed_depth=packed_depth, factor=factor,
                           old_uram=base_cost.uram, packed_uram=cost.uram))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizing_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.sizing_report.read_text(encoding="utf-8"))
    source = args.sizing_report.with_name("fifo_sized_partition.onnx")
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["sized_partition_sha256"]:
        raise ValueError("FIFO input graph does not match the previous sizing report")
    model = ModelWrapper(str(source))
    packed = pack_fifos(model)
    if not packed:
        raise RuntimeError("No compatible FIFO packing was found")
    args.output.mkdir(parents=True, exist_ok=True)
    graph = args.output / source.name
    model.save(str(graph))
    report.update(method="join_window_estimate_with_packed_fifos", packed_fifos=packed,
                  sized_partition_sha256=hashlib.sha256(graph.read_bytes()).hexdigest())
    report["estimated_fifo_resources_before_packing"] = report.pop("estimated_fifo_resources")
    (args.output / "fifo_estimate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Packed {len(packed)} FIFO channels; saved {sum(x['old_uram'] - x['packed_uram'] for x in packed)} URAM",
          flush=True)


if __name__ == "__main__":
    main()
