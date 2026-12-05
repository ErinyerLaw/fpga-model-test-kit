"""Reproduce the existing whole-detector Brevitas export and validate it."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
from unittest.mock import patch

import numpy as np

sys.path.insert(0, '/previous/scripts')
import probe


def calibration_samples(path):
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.ndim != 4 or data.shape[1:] != (3, 640, 640) or data.shape[0] == 0:
        raise ValueError('Calibration array must be [N,3,640,640], N >= 1')
    for sample in data:
        sample = sample.astype(np.float32, copy=False)
        if not np.isfinite(sample).all() or sample.min() < 0 or sample.max() > 1:
            raise ValueError('Calibration tensors must contain finite RGB values in [0,1]')
        yield sample[None]


def execute_with_reference_kernels(model, inputs):
    """Use the Brevitas FP32 kernels for standard Conv and Sigmoid nodes."""
    import torch
    from onnx.helper import get_attribute_value
    from qonnx.core import onnx_exec

    execute_node = onnx_exec.execute_node

    def reference_node(node, context, graph, opset, *args):
        if node.domain in ("", "ai.onnx") and node.op_type == "Sigmoid":
            data = torch.from_numpy(context[node.input[0]])
            context[node.output[0]] = torch.sigmoid(data).numpy()
            return
        if node.domain in ("", "ai.onnx") and node.op_type == "Conv":
            attrs = {attr.name: get_attribute_value(attr) for attr in node.attribute}
            pads = attrs.get("pads", [0, 0, 0, 0])
            tensors = [torch.from_numpy(context[name]) for name in node.input if name]
            if len(pads) != 4 or pads[:2] != pads[2:] or attrs.get("auto_pad", b"NOTSET") != b"NOTSET":
                raise ValueError(f"Unsupported Conv padding in the numerical check: {node.name}")
            kernel_shape = list(tensors[1].shape[2:])
            if len(kernel_shape) != 2 or attrs.get("kernel_shape", kernel_shape) != kernel_shape:
                raise ValueError(f"Expected a 2-D Conv in the numerical check: {node.name}")
            context[node.output[0]] = torch.nn.functional.conv2d(
                *tensors, stride=attrs.get("strides", [1, 1]), padding=pads[:2],
                dilation=attrs.get("dilations", [1, 1]), groups=attrs.get("group", 1),
            ).numpy()
            return
        return execute_node(node, context, graph, opset, *args)

    with torch.no_grad(), patch.object(onnx_exec, "execute_node", reference_node):
        return onnx_exec.execute_onnx(model, inputs)


def main():
    metadata = {'passed': False, 'stage': 'reference-import', 'calibration': 'synthetic reproducible samples'}
    report = probe.EVIDENCE / 'candidate.json'
    try:
        path = Path('/calibration.npy')
        if path.is_file():
            probe.samples = lambda: calibration_samples(path)
            metadata['calibration'] = str(path)
        probe.import_probe()
        metadata['stage'] = 'quantization'
        probe.quant_probe('layerwise')
        metadata['stage'] = 'bias-normalization'
        runpy.run_path('/previous/scripts/normalize_qonnx.py', run_name='__main__')
        model_path = probe.ART / 'layerwise_normalized' / 'brevitas_qonnx.onnx'
        metadata['candidate'] = str(model_path.relative_to(probe.ROOT))
        metadata['sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()

        metadata['stage'] = 'export-check'
        use_reference_kernels = False
        try:
            runpy.run_path('/previous/scripts/check_export_execution.py', run_name='__main__')
        except SystemExit as ex:
            if ex.code:
                metadata['export_exit'] = ex.code
                ort_check = json.loads((probe.EVIDENCE / 'export_execution.json').read_text(encoding='utf-8'))
                # Re-run only numerical mismatches. Keep all export integrity checks mandatory.
                valid_export = all(ort_check.get(key) is True for key in (
                    'reexport_bytes_equal', 'brevitas_finite', 'qonnx_finite'
                ))
                if (
                    ort_check.get('active_stage') != 'qonnx_execution'
                    or 'error' in ort_check
                    or not valid_export
                    or ort_check.get('comparison', {}).get('allclose') is not False
                ):
                    return
                use_reference_kernels = True
                metadata['onnxruntime_comparison'] = ort_check['comparison']
        metadata['onnxruntime_passed'] = not use_reference_kernels

        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.core.onnx_exec import execute_onnx
        from qonnx.util.cleanup import cleanup_model

        x = next(probe.samples())
        expected = np.load(probe.ART / 'layerwise' / 'functional_brevitas_output.npy', allow_pickle=False)
        execute = execute_with_reference_kernels if use_reference_kernels else execute_onnx
        metadata['comparison_backend'] = 'qonnx-with-brevitas-conv-and-sigmoid' if use_reference_kernels else 'qonnx'

        def compare(path):
            model = cleanup_model(ModelWrapper(str(path)))
            actual = execute(model, {model.graph.input[0].name: x})[model.graph.output[0].name]
            if actual.shape != (1, 84, 8400) or actual.shape != expected.shape or not np.isfinite(actual).all():
                raise RuntimeError(f'Invalid detector output: {actual.shape}')
            comparison = probe.diff(expected, actual)
            probe.event('export_compare', backend=metadata['comparison_backend'], file=str(path), **comparison)
            return comparison, actual

        if use_reference_kernels:
            metadata['raw_reference_kernel_comparison'], _ = compare(probe.ART / 'layerwise' / 'brevitas_qonnx.onnx')
            if not metadata['raw_reference_kernel_comparison']['allclose']:
                return
        metadata['comparison'], actual = compare(model_path)
        metadata['passed'] = metadata['comparison']['allclose']
        if metadata['passed']:
            np.save(probe.ROOT / 'check_input.npy', x)
            np.save(probe.ROOT / 'check_output.npy', actual)
    except Exception as ex:
        metadata['error'] = repr(ex)
        traceback.print_exc()
    finally:
        metadata['scope'] = 'Numerical export verification on one input. Detector accuracy and hardware equivalence are unmeasured.'
        probe.dump(report, metadata)
        print(report, flush=True)


if __name__ == '__main__':
    main()
