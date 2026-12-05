"""Adapt the streamlined ResNet-18 and YOLOv8n graphs for FINN."""

from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
from onnx import helper
import qonnx.core.data_layout as DataLayout
from qonnx.core.datatype import DataType
from qonnx.transformation.general import RemoveUnusedTensors
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.remove import RemoveIdentityOps


TO_NHWC = [0, 2, 3, 1]
TO_NCHW = [0, 3, 1, 2]


def tensor_like(model, source, shape=None, datatype=None):
    name = model.make_new_valueinfo_name()
    value_info = deepcopy(model.get_tensor_valueinfo(source))
    value_info.name = name
    model.graph.value_info.append(value_info)
    if shape is not None:
        model.set_tensor_shape(name, shape, value_info.type.tensor_type.elem_type)
    model.set_tensor_datatype(name, datatype or model.get_tensor_datatype(source))
    return name


def producers_in(nodes):
    return {output: node for node in nodes for output in node.output}


def remove_dead_nodes(model):
    live = {value.name for value in model.graph.output}
    for node in reversed(list(model.graph.node)):
        if live.intersection(node.output):
            live.update(node.input)
        else:
            model.graph.node.remove(node)
    return model.transform(RemoveUnusedTensors(), make_deepcopy=False)


def use_int16_resnet_input(model, fractional_bits):
    """Accept preprocessed signed fixed-point samples via the model input."""
    image = model.graph.input[0].name
    dequantized = tensor_like(model, image)
    scale = model.make_new_valueinfo_name()
    model.set_initializer(scale, np.asarray(2.0 ** -fractional_bits, dtype=np.float32))
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name == image:
                node.input[index] = dequantized
    model.set_tensor_datatype(image, DataType["INT16"])
    model.graph.node.insert(0, helper.make_node("Mul", [image, scale], [dequantized], name="ResNet_input_scale"))


def move_resnet_activation_scales(model):
    """Rewrite (s*x)@W as s*(x@W) across transpose and zero-padded Im2Col."""
    original_nodes = list(model.graph.node)
    producers = producers_in(original_nodes)
    updated_nodes = []
    moved = []
    for original in original_nodes:
        node = deepcopy(original)
        if node.op_type != "MatMul" or model.get_initializer(node.input[1]) is None:
            updated_nodes.append(node)
            continue
        source = node.input[0]
        route = []
        while (producer := producers.get(source)) is not None and producer.op_type in {"Transpose", "Im2Col"}:
            attributes = {attr.name: helper.get_attribute_value(attr) for attr in producer.attribute}
            if producer.op_type == "Im2Col" and attributes.get("pad_value", 0) != 0:
                break
            route.append(producer)
            source = producer.input[0]
        if producer is None or producer.op_type != "Mul":
            updated_nodes.append(node)
            continue
        scales = model.get_initializer(producer.input[1])
        int_tensor = producer.input[0]
        int_datatype = model.get_tensor_datatype(int_tensor)
        if scales is None or scales.ndim != 0 or not np.isfinite(scales) or scales <= 0 or not int_datatype.is_integer():
            updated_nodes.append(node)
            continue
        if not model.get_tensor_datatype(node.input[1]).is_integer():
            updated_nodes.append(node)
            continue

        for route_node in reversed(route):
            copy = deepcopy(route_node)
            copy.name += "_before_" + node.name
            copy.input[0] = int_tensor
            int_tensor = tensor_like(model, route_node.output[0], datatype=int_datatype)
            copy.output[0] = int_tensor
            updated_nodes.append(copy)
        original_output = node.output[0]
        node.input[0] = int_tensor
        node.output[0] = tensor_like(model, original_output, datatype=DataType["INT32"])
        updated_nodes.append(node)
        updated_nodes.append(helper.make_node(
            "Mul", [node.output[0], producer.input[1]], [original_output], name=node.name + "_activation_scale"
        ))
        moved.append(node.name)

    del model.graph.node[:]
    model.graph.node.extend(updated_nodes)
    model = remove_dead_nodes(model)
    model = model.transform(InferDataTypes(), make_deepcopy=False)
    return model, moved


def move_yolo_spatial_routing_to_nhwc(model):
    """Convert channel Split/Concat and spatial nearest Resize to NHWC."""
    updated_nodes = []
    moved = Counter()
    for original in list(model.graph.node):
        node = deepcopy(original)
        if node.domain not in ("", "ai.onnx") or node.op_type not in {"Split", "Concat", "Resize"}:
            updated_nodes.append(node)
            continue
        attributes = {attr.name: attr for attr in node.attribute}
        input_names = list(node.input) if node.op_type == "Concat" else [node.input[0]]
        inputs = [model.get_tensor_shape(name) for name in input_names]
        outputs = [model.get_tensor_shape(name) for name in node.output]
        if any(shape is None or len(shape) != 4 or min(shape) <= 0 for shape in inputs + outputs):
            updated_nodes.append(node)
            continue
        if node.op_type == "Resize":
            if (len(node.input) != 3 or node.input[1] or "mode" not in attributes or attributes["mode"].s != b"nearest"):
                updated_nodes.append(node)
                continue
            scales = model.get_initializer(node.input[2])
            if scales is None or scales.shape != (4,) or not np.array_equal(scales[:2], [1.0, 1.0]):
                updated_nodes.append(node)
                continue
            new_scales = model.make_new_valueinfo_name()
            model.set_initializer(new_scales, scales[TO_NHWC])
            node.input[2] = new_scales
        else:
            if "axis" not in attributes or attributes["axis"].i not in (1, -3):
                updated_nodes.append(node)
                continue
            attributes["axis"].i = 3

        for index, (name, shape) in enumerate(zip(input_names, inputs)):
            nhwc = tensor_like(model, name, [shape[axis] for axis in TO_NHWC])
            model.set_tensor_layout(nhwc, DataLayout.NHWC)
            updated_nodes.append(helper.make_node(
                "Transpose", [name], [nhwc], perm=TO_NHWC, name=f"{node.name}_input_{index}_nhwc"
            ))
            node.input[index] = nhwc
        updated_nodes.append(node)
        for index, (name, shape) in enumerate(zip(original.output, outputs)):
            nhwc = tensor_like(model, name, [shape[axis] for axis in TO_NHWC])
            model.set_tensor_layout(nhwc, DataLayout.NHWC)
            node.output[index] = nhwc
            updated_nodes.append(helper.make_node(
                "Transpose", [nhwc], [name], perm=TO_NCHW, name=f"{node.name}_output_{index}_nchw"
            ))
        moved[node.op_type] += 1

    # Eliminate layout round-trips on edges between converted routing operators.
    producers = producers_in(updated_nodes)
    for node in updated_nodes:
        if node.op_type != "Transpose":
            continue
        producer = producers.get(node.input[0])
        if producer is None or producer.op_type != "Transpose":
            continue
        perm = helper.get_node_attr_value(node, "perm")
        previous_perm = helper.get_node_attr_value(producer, "perm")
        if list(perm) == TO_NHWC and list(previous_perm) == TO_NCHW:
            node.op_type = "Identity"
            del node.attribute[:]
            node.input[0] = producer.input[0]

    del model.graph.node[:]
    model.graph.node.extend(updated_nodes)
    model = model.transform(RemoveIdentityOps(), make_deepcopy=False)
    return remove_dead_nodes(model), dict(moved)


def move_yolo_thresholds_before_routing(model):
    """Distribute thresholds over channel concatenation and nearest resize."""
    nodes = list(model.graph.node)
    producers = producers_in(nodes)
    consumers = defaultdict(list)
    for node in nodes:
        for name in node.input:
            consumers[name].append(node)
    replacements = {}
    removed = set()
    counts = Counter()

    def sole_consumer(name, op_type):
        users = consumers[name]
        return users[0] if len(users) == 1 and users[0].op_type == op_type else None

    def nhwc_tensor(source, datatype):
        name = tensor_like(model, source, datatype=datatype)
        model.set_tensor_layout(name, DataLayout.NHWC)
        return name

    for concat in nodes:
        if concat.op_type != "Concat" or model.get_tensor_layout(concat.output[0]) != DataLayout.NHWC:
            continue
        transpose = sole_consumer(concat.output[0], "Transpose")
        if transpose is None or list(helper.get_node_attr_value(transpose, "perm")) != TO_NCHW:
            continue
        threshold = sole_consumer(transpose.output[0], "MultiThreshold")
        if threshold is None:
            continue
        values = model.get_initializer(threshold.input[1])
        dtype = model.get_tensor_datatype(threshold.output[0])
        channels = [model.get_tensor_shape(name)[-1] for name in concat.input]
        if values is None or values.ndim != 2 or values.shape[0] not in (1, sum(channels)) or not dtype.is_integer():
            continue

        branch_nodes = []
        new_concat = deepcopy(concat)
        new_transpose = deepcopy(transpose)
        offset = 0
        for index, (name, width) in enumerate(zip(concat.input, channels)):
            new_threshold = deepcopy(threshold)
            new_threshold.name = f"{threshold.name}_branch_{index}"
            for attribute in list(new_threshold.attribute):
                if attribute.name == "data_layout":
                    new_threshold.attribute.remove(attribute)
            new_threshold.attribute.append(helper.make_attribute("data_layout", "NHWC"))
            if values.shape[0] != 1:
                params = model.make_new_valueinfo_name()
                model.set_initializer(params, values[offset:offset + width])
                new_threshold.input[1] = params
            offset += width

            resize = producers.get(name)
            resize_can_move = False
            if resize is not None and resize.op_type == "Resize" and sole_consumer(name, "Concat") is concat:
                attrs = {attribute.name: helper.get_attribute_value(attribute) for attribute in resize.attribute}
                scales = model.get_initializer(resize.input[2]) if len(resize.input) == 3 else None
                resize_can_move = (
                    attrs.get("mode") == b"nearest" and attrs.get("nearest_mode") == b"floor"
                    and attrs.get("coordinate_transformation_mode") == b"asymmetric"
                    and scales is not None and scales.shape == (4,) and scales[0] == scales[3] == 1
                    and np.all(scales >= 1) and np.all(scales == np.rint(scales))
                )
            threshold_input = resize.input[0] if resize_can_move else name
            new_threshold.input[0] = threshold_input
            new_threshold.output[0] = nhwc_tensor(threshold_input, dtype)
            branch_nodes.append(new_threshold)
            new_concat.input[index] = new_threshold.output[0]
            if resize_can_move:
                new_resize = deepcopy(resize)
                new_resize.input[0] = new_threshold.output[0]
                new_resize.output[0] = nhwc_tensor(name, dtype)
                branch_nodes.append(new_resize)
                new_concat.input[index] = new_resize.output[0]
                removed.add(resize.name)
                counts["Resize"] += 1

        new_concat.output[0] = nhwc_tensor(concat.output[0], dtype)
        new_transpose.input[0] = new_concat.output[0]
        new_transpose.output[0] = threshold.output[0]
        replacements[concat.name] = [*branch_nodes, new_concat, new_transpose]
        removed.update({transpose.name, threshold.name})
        counts["Concat"] += 1

    del model.graph.node[:]
    for node in nodes:
        if node.name not in removed:
            model.graph.node.extend(replacements.get(node.name, [node]))
    return remove_dead_nodes(model), dict(counts)


def move_yolo_splits_before_activation(model):
    """Split integer accumulators before the channelwise affine and SiLU."""
    nodes = list(model.graph.node)
    producers = producers_in(nodes)

    def producer(tensor, op):
        node = producers.get(tensor)
        return node if node is not None and node.op_type == op else None

    def transpose_input(tensor, perm):
        transpose = producer(tensor, "Transpose")
        if transpose is not None and list(helper.get_node_attr_value(transpose, "perm")) == perm:
            return transpose.input[0]
        return None

    def split_accumulators(split):
        shape = model.get_tensor_shape(split.input[0])
        if len(split.input) != 2 or shape is None or len(shape) != 4:
            return None
        axis = next((attribute.i for attribute in split.attribute if attribute.name == "axis"), 0)
        if axis not in (3, -1):
            return None
        widths = model.get_initializer(split.input[1])
        if widths is None or widths.shape != (len(split.output),) or np.any(widths <= 0) or sum(widths) != shape[3]:
            return None
        silu = producer(transpose_input(split.input[0], TO_NHWC), "Mul")
        if silu is None or len(silu.input) != 2:
            return None
        affine = producer(silu.input[0], "Add")
        sigmoid = producer(silu.input[1], "Sigmoid")
        if affine is None or sigmoid is None or sigmoid.input[0] != affine.output[0]:
            return None
        scale_mul = producer(affine.input[0], "Mul")
        if scale_mul is None:
            return None
        accumulator = transpose_input(scale_mul.input[0], TO_NCHW)
        scale = model.get_initializer(scale_mul.input[1])
        bias = model.get_initializer(affine.input[1])
        if (accumulator is None or scale is None or scale.ndim != 0 or bias is None
            or bias.shape != (1, shape[3], 1, 1) or model.get_tensor_shape(accumulator) != shape):
            return None
        dtype = model.get_tensor_datatype(accumulator)
        if not dtype.is_integer():
            return None
        raw = deepcopy(split)
        raw.input[0] = accumulator
        offset = 0
        branches = []
        for index, (width, output) in enumerate(zip(widths.tolist(), split.output)):
            label = f"{split.name}_branch_{index}"
            bias_name = model.make_new_valueinfo_name()
            model.set_initializer(bias_name, bias[:, offset:offset + width].transpose(TO_NHWC))
            offset += width
            raw.output[index] = tensor_like(model, output, datatype=dtype)
            model.set_tensor_layout(raw.output[index], DataLayout.NHWC)
            scaled, shifted, activated = [tensor_like(model, output, datatype=DataType["FLOAT32"]) for _ in range(3)]
            for tensor in (scaled, shifted, activated):
                model.set_tensor_layout(tensor, DataLayout.NHWC)
            branches.extend((
                helper.make_node("Mul", [raw.output[index], scale_mul.input[1]], [scaled], name=label + "_scale"),
                helper.make_node("Add", [scaled, bias_name], [shifted], name=label + "_bias"),
                helper.make_node("Sigmoid", [shifted], [activated], name=label + "_sigmoid"),
                helper.make_node("Mul", [shifted, activated], [output], name=label + "_silu"),
            ))
        return [raw, *branches]

    updated = []
    count = 0
    for node in nodes:
        replacement = split_accumulators(node) if node.op_type == "Split" else None
        updated.extend(replacement or [node])
        count += replacement is not None
    del model.graph.node[:]
    model.graph.node.extend(updated)
    return remove_dead_nodes(model), count


def move_yolo_threshold_before_maxpool(model):
    """Reuse a monotone threshold across the SPPF chain, with unsigned pooling."""
    nodes = list(model.graph.node)
    producers = producers_in(nodes)
    uses = Counter(tensor for node in nodes for tensor in node.input)
    replacements = {}
    removed = set()

    def attributes(node):
        return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}

    for concat in nodes:
        if concat.op_type != "Concat" or len(concat.input) != 4 or attributes(concat).get("axis") != 3:
            continue
        thresholds = [producers.get(name) for name in concat.input]
        if any(node is None or node.op_type != "MultiThreshold" or uses[node.output[0]] != 1 for node in thresholds):
            continue
        first = thresholds[0]
        attrs = attributes(first)
        values = model.get_initializer(first.input[1])
        if (attrs.get("out_dtype") != b"INT8" or attrs.get("data_layout") != b"NHWC"
            or attrs.get("out_scale", 1.0) != 1.0 or attrs.get("out_bias") != -128.0
            or values is None or values.ndim != 2 or values.shape[1] != 255 or not np.isfinite(values).all()):
            continue
        if any(attributes(node) != attrs or not np.array_equal(values, model.get_initializer(node.input[1]))
               for node in thresholds[1:]):
            continue
        transposes = [producers.get(node.input[0]) for node in thresholds]
        if any(node is None or node.op_type != "Transpose" or attributes(node).get("perm") != TO_NHWC
               for node in transposes):
            continue
        chain = [node.input[0] for node in transposes]
        pools = [producers.get(name) for name in chain[1:]]
        pool_attrs = {"kernel_shape": [5, 5], "pads": [2, 2, 2, 2], "strides": [1, 1]}
        if any(
            node is None or node.op_type != "MaxPool" or node.input[0] != previous or len(node.output) != 1
            or uses[node.output[0]] != (2 if index < 2 else 1)
            or any(attributes(node).get(key) != value for key, value in pool_attrs.items())
            or attributes(node).get("dilations", [1, 1]) != [1, 1]
            or attributes(node).get("ceil_mode", 0) != 0
            or attributes(node).get("auto_pad", b"NOTSET") != b"NOTSET"
            for index, (node, previous) in enumerate(zip(pools, chain))
        ):
            continue
        scale = model.make_new_valueinfo_name()
        model.set_initializer(scale, np.asarray([1.0], dtype=np.float32))
        bias = model.make_new_valueinfo_name()
        model.set_initializer(bias, np.asarray([-128.0], dtype=np.float32))
        encoded = deepcopy(first)
        for attribute in encoded.attribute:
            if attribute.name == "out_dtype":
                attribute.s = b"UINT8"
            elif attribute.name == "out_bias":
                attribute.f = 0.0
        previous = None
        updates = []
        streams = []
        for index, threshold in enumerate(thresholds):
            output = threshold.output[0]
            current = tensor_like(model, output, datatype=DataType["UINT8"])
            model.set_tensor_layout(current, DataLayout.NHWC)
            if previous is None:
                encoded.output[0] = current
                updates.append(encoded)
            else:
                updates.append(helper.make_node(
                    "MaxPoolNHWC", [previous], [current], name=pools[index - 1].name,
                    domain="qonnx.custom_op.general", **pool_attrs,
                ))
            streams.append(current)
            previous = current
        joined = deepcopy(concat)
        joined.input[:] = streams
        joined.output[0] = tensor_like(model, concat.output[0], datatype=DataType["UINT8"])
        model.set_tensor_layout(joined.output[0], DataLayout.NHWC)
        shape = model.get_tensor_shape(concat.output[0])
        decode = helper.make_node(
            "Requant", [joined.output[0], scale, bias], list(concat.output),
            name=concat.name + "_signed_codes", domain="finn.custom_op.fpgadataflow", backend="fpgadataflow",
            NumChannels=shape[-1], numInputVectors=shape[:-1], inputDataType="UINT8", outputDataType="INT8",
        )
        replacements[concat.name] = [*updates, joined, decode]
        removed.update(node.name for node in thresholds)
    del model.graph.node[:]
    for node in nodes:
        if node.name not in removed:
            model.graph.node.extend(replacements.get(node.name, [node]))
    if replacements and not any(item.domain == "finn.custom_op.fpgadataflow" for item in model.model.opset_import):
        model.model.opset_import.append(helper.make_opsetid("finn.custom_op.fpgadataflow", 1))
    return remove_dead_nodes(model), 3 * len(replacements)


def prepare_yolo_head_routing(model):
    """Expose integer routing in the detector head and leave output packing last."""
    nodes = list(model.graph.node)
    producers = producers_in(nodes)
    replacements = {}
    counts = Counter()

    # DFL uses one threshold row for every location and distance bin. Compose
    # the permutations before threshold lowering so the RTL sees the same
    # channel order as the following weighted sum.
    for after in nodes:
        if after.op_type != "Transpose" or list(helper.get_node_attr_value(after, "perm")) != [0, 2, 3, 1]:
            continue
        threshold = producers.get(after.input[0])
        if threshold is None or threshold.op_type != "MultiThreshold":
            continue
        before = producers.get(threshold.input[0])
        table = model.get_initializer(threshold.input[1])
        if (before is None or before.op_type != "Transpose"
                or list(helper.get_node_attr_value(before, "perm")) != [0, 3, 2, 1]
                or model.get_tensor_shape(before.input[0]) != [1, 8400, 4, 16]
                or model.get_tensor_shape(after.output[0]) != [1, 4, 8400, 16]
                or table is None or table.shape != (1, 255)
                or sum(threshold.output[0] in node.input for node in nodes) != 1
                or sum(before.output[0] in node.input for node in nodes) != 1):
            continue
        permuted = tensor_like(model, before.input[0], [1, 4, 8400, 16])
        new_before = helper.make_node("Transpose", [before.input[0]], [permuted],
                                      perm=[0, 2, 1, 3], name=before.name)
        new_threshold = deepcopy(threshold)
        new_threshold.input[0] = permuted
        new_threshold.output[0] = after.output[0]
        layout = next((attribute for attribute in new_threshold.attribute if attribute.name == "data_layout"), None)
        if layout is None:
            new_threshold.attribute.append(helper.make_attribute("data_layout", "NHWC"))
        else:
            layout.s = b"NHWC"
        replacements.update({before.name: [new_before], threshold.name: [new_threshold], after.name: []})
        counts["dfl_threshold_layout"] += 1
    model = replace_graph_nodes(model, replacements)
    nodes = list(model.graph.node)
    producers = producers_in(nodes)
    replacements = {}

    def axis(node):
        return next((attribute.i for attribute in node.attribute if attribute.name == "axis"), 0)

    for reshape in nodes:
        if reshape.op_type != "Reshape" or len(reshape.input) != 2:
            continue
        shape = model.get_tensor_shape(reshape.input[0])
        result = model.get_tensor_shape(reshape.output[0])
        if shape is None or len(shape) != 4 or result != [*shape[:2], shape[2] * shape[3]]:
            continue
        add = producers.get(reshape.input[0])
        if add is None or add.op_type != "Add":
            continue
        transpose = producers.get(add.input[0])
        bias = model.get_initializer(add.input[1])
        dtype = model.get_tensor_datatype(add.input[0])
        if (transpose is None or transpose.op_type != "Transpose" or bias is None
            or bias.shape != (1, shape[1], 1, 1) or not dtype.is_integer()):
            continue
        folded = deepcopy(reshape)
        folded.input[0] = add.input[0]
        folded.output[0] = tensor_like(model, reshape.output[0], datatype=dtype)
        bias_name = model.make_new_valueinfo_name()
        model.set_initializer(bias_name, bias.reshape(1, shape[1], 1))
        model.set_tensor_datatype(bias_name, model.get_tensor_datatype(add.input[1]))
        new_add = helper.make_node(
            "Add", [folded.output[0], bias_name], list(reshape.output), name=reshape.name + "_bias"
        )
        replacements[reshape.name] = [folded, new_add]
        counts["Reshape"] += 1
    model = replace_graph_nodes(model, replacements)

    nodes = list(model.graph.node)
    producers = producers_in(nodes)
    replacements = {}
    for concat in nodes:
        if concat.op_type != "Concat" or len(concat.input) != 3 or axis(concat) not in (2, -1):
            continue
        shape = model.get_tensor_shape(concat.output[0])
        if shape not in ([1, 64, 8400], [1, 80, 8400]):
            continue
        scales = [producers.get(name) for name in concat.input]
        if any(node is None or node.op_type != "Mul" for node in scales):
            continue
        operands = [model.get_initializer(node.input[1]) for node in scales]
        streams = [node.input[0] for node in scales]
        if any(value is None or value.ndim != 0 for value in operands):
            continue
        dtype = model.get_tensor_datatype(streams[0])
        if not dtype.is_integer() or any(model.get_tensor_datatype(name) != dtype for name in streams):
            continue
        lengths = [model.get_tensor_shape(name)[2] for name in streams]
        joined = deepcopy(concat)
        joined.input[:] = streams
        joined.output[0] = tensor_like(model, concat.output[0], datatype=dtype)
        scale_name = model.make_new_valueinfo_name()
        model.set_initializer(scale_name, np.repeat(np.asarray(operands, dtype=np.float32), lengths)[None, None, :])
        scale = helper.make_node(
            "Mul", [joined.output[0], scale_name], list(concat.output), name=concat.name + "_scale"
        )
        replacements[concat.name] = [joined, scale]
        counts["Concat"] += 1
    model = replace_graph_nodes(model, replacements)

    nodes = list(model.graph.node)
    producers = producers_in(nodes)
    slices = [node for node in nodes if node.op_type == "Slice"]
    if len(slices) == 2 and slices[0].input[0] == slices[1].input[0]:
        scale = producers.get(slices[0].input[0])
        bounds = [[model.get_initializer(name) for name in node.input[1:]] for node in slices]
        expected = [([0], [2], [1]), ([2], [4], [1])]
        simple_slices = all(
            len(params) == 3 and all(np.array_equal(value, wanted) for value, wanted in zip(params, spec))
            for params, spec in zip(bounds, expected)
        )
        if scale is not None and scale.op_type == "Mul" and simple_slices:
            raw = scale.input[0]
            dtype = model.get_tensor_datatype(raw)
            factor = model.get_initializer(scale.input[1])
            if model.get_tensor_shape(raw) == [1, 4, 8400] and dtype.is_integer() and factor is not None and factor.ndim == 0:
                transposed = tensor_like(model, raw, [1, 8400, 4], dtype)
                widths = model.make_new_valueinfo_name()
                model.set_initializer(widths, np.asarray([2, 2], dtype=np.int64))
                outputs = [tensor_like(model, raw, [1, 8400, 2], dtype) for _ in slices]
                route = [
                    helper.make_node("Transpose", [raw], [transposed], perm=[0, 2, 1], name="YOLO_BoxChannelsLast"),
                    helper.make_node("Split", [transposed, widths], outputs, axis=2, name="YOLO_BoxSplit"),
                ]
                for node, output in zip(slices, outputs):
                    channel_first = tensor_like(model, node.output[0], datatype=dtype)
                    route.extend((
                        helper.make_node("Transpose", [output], [channel_first], perm=[0, 2, 1],
                                         name=node.name + "_channels_first"),
                        helper.make_node("Mul", [channel_first, scale.input[1]], list(node.output),
                                         name=node.name + "_scale"),
                    ))
                model = replace_graph_nodes(model, {slices[0].name: route, slices[1].name: []})
                counts["Slice"] += 2

    producers = producers_in(model.graph.node)
    final = producers.get(model.graph.output[0].name)
    if final is None or final.op_type != "Concat" or len(final.input) != 2 or axis(final) != 1:
        return model, dict(counts)
    scale = producers.get(final.input[0])
    boxes = producers.get(scale.input[0]) if scale is not None and scale.op_type == "Mul" else None
    factor = model.get_initializer(scale.input[1]) if boxes is not None else None
    if (boxes is None or boxes.op_type != "Concat" or len(boxes.input) != 2 or axis(boxes) != 1
        or factor is None or factor.shape != (1, 8400)
        or any(model.get_tensor_shape(name) != [1, 2, 8400] for name in boxes.input)
        or model.get_tensor_shape(final.input[1]) != [1, 80, 8400]):
        return model, dict(counts)
    updates = []
    packed = deepcopy(final)
    packed.name = "YOLO_OutputAssembly"
    for index, value in enumerate(boxes.input):
        scaled = tensor_like(model, value, datatype=DataType["FLOAT32"])
        updates.append(helper.make_node(
            "Mul", [value, scale.input[1]], [scaled], name=f"YOLO_BoxStride_{index}"
        ))
        packed.input[index] = scaled
    packed.input.append(final.input[1])
    counts["output_packing"] = 1
    return replace_graph_nodes(model, {final.name: [*updates, packed]}), dict(counts)


def replace_graph_nodes(model, replacements):
    if not replacements:
        return model
    nodes = list(model.graph.node)
    del model.graph.node[:]
    for node in nodes:
        model.graph.node.extend(replacements.get(node.name, [node]))
    return remove_dead_nodes(model)
