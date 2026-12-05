"""Connect FINN elementwise streams by their ONNX operand positions."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import shutil
from unittest.mock import patch

from finn.builder import build_dataflow_steps
from finn.custom_op.fpgadataflow.hls.elementwise_binary_hls import ElementwiseBinaryOperation_hls
from finn.custom_op.fpgadataflow.hls.outer_shuffle_hls import OuterShuffle_hls
from finn.transformation.fpgadataflow import set_fifo_depths
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.util.fpgadataflow import is_hls_node
from qonnx.custom_op.registry import getCustomOp


class StitchByOperand(CreateStitchedIP):
    def apply(self, model):
        get_interfaces = ElementwiseBinaryOperation_hls.get_verilog_top_module_intf_names

        def by_operand_index(op):
            interfaces = get_interfaces(op)
            # FINN indexes s_axis by ONNX input index. A constant left
            # operand has no port, so preserve the right operand's index.
            if op.lhs_style == "const" and op.rhs_style == "input":
                ports = interfaces["s_axis"]
                if len(ports) != 1 or ports[0][0] != "in1_V":
                    raise ValueError(f"Unexpected AXI input ports for {op.onnx_node.name}: {ports}")
                interfaces["s_axis"] = [None, ports[0]]
            return interfaces

        with patch.object(ElementwiseBinaryOperation_hls, "get_verilog_top_module_intf_names", by_operand_index):
            return super().apply(model)


def bypass_yolo_shuffle(op):
    if op.onnx_node.name != "OuterShuffle_hls_125":
        return False
    shape = op.get_nodeattr("transpose_in_shape")
    axes = [index for index, size in enumerate(shape) if size != 1]
    return [index for index in op.get_nodeattr("perm") if shape[index] != 1] == axes


@contextmanager
def stitch_by_operand(previous_build=None, *, prepared_fifos=False):
    synthesize = HLSSynthIP.apply
    shuffle_compute = OuterShuffle_hls.docompute

    def generate_shuffle(op):
        if prepared_fifos and bypass_yolo_shuffle(op):
            op.code_gen_dict["$DOCOMPUTE$"] = ["move(in0_V, out0_V);"]
        else:
            shuffle_compute(op)

    def reuse_then_synthesize(transformation, model):
        if previous_build is not None:
            recovered = restore_matching_hls(model, previous_build)
            print(f"Reused {len(recovered)} matching FINN HLS IPs", flush=True)
        return synthesize(transformation, model)

    with patch.object(set_fifo_depths, "CreateStitchedIP", StitchByOperand), patch.object(
        build_dataflow_steps, "CreateStitchedIP", StitchByOperand,
    ), patch.object(HLSSynthIP, "apply", reuse_then_synthesize), patch.object(
        OuterShuffle_hls, "docompute", generate_shuffle,
    ):
        yield


def hls_inputs(directory):
    inputs = {}
    for path in directory.iterdir():
        if not path.is_file() or path.name == "ipgen.sh" or path.suffix == ".log":
            continue
        content = path.read_bytes()
        if path.suffix == ".tcl":
            content = content.replace(str(directory).encode(), b"$HLS_SOURCE_DIRECTORY")
        inputs[path.name] = hashlib.sha256(content).digest()
    return inputs


def restore_matching_hls(model, previous_build, *, diagnostic=False):
    """Use a prior IP only when its generated inputs and synthesis Tcl match."""
    projects = {}
    for component in previous_build.glob("code_gen_ipgen_*/project_*/sol1/impl/ip/component.xml"):
        project = component.parents[3]
        name = project.name.removeprefix("project_")
        projects.setdefault(name, []).append(project)
    matched = []
    for node in model.graph.node:
        if not is_hls_node(node):
            continue
        op = getCustomOp(node)
        if op.get_nodeattr("ipgen_path"):
            continue
        directory = Path(op.get_nodeattr("code_gen_dir_ipgen"))
        if not (directory / f"hls_syn_{node.name}.tcl").is_file():
            continue
        new_inputs = hls_inputs(directory)
        candidates = [p for p in projects.get(node.name, []) if hls_inputs(p.parent) == new_inputs]
        if len(candidates) != 1:
            continue
        old_project, = candidates
        project = old_project
        ip = Path("sol1/impl/ip")
        reports = Path("sol1/syn/report")
        if not (old_project / reports).is_dir():
            continue
        if not diagnostic:
            project = directory / old_project.name
            shutil.copytree(old_project / ip, project / ip)
            shutil.copytree(old_project / reports, project / reports)
        op.set_nodeattr("ipgen_path", str(project))
        op.set_nodeattr("ip_path", str(project / ip))
        op.set_nodeattr("ip_vlnv", f"xilinx.com:hls:{node.name}:1.0")
        matched.append(node.name)
    return matched
