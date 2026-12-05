"""Check the prepared FIFO partition against the U250 budget and software reference."""

import argparse
from collections import Counter
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from finn.analysis.fpgadataflow.res_estimation import res_estimation
from finn.util.fpgadataflow import is_hls_node
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn_folding_verify import execute_partition, sha256, software_partition
from finn_yolo_activation import register_hls_activation


CAPACITIES = {
    "xcu250-figd2104-2-e": {"BRAM_18K": 5376, "URAM": 1280, "LUT": 1728000, "DSP": 12288},
    "xcvu9p-flga2104-2-i": {"BRAM_18K": 4320, "URAM": 960, "LUT": 1182240, "DSP": 6840},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("hls_cache", type=Path)
    parser.add_argument("reference", type=Path, help="Prior verified YOLOv8n folding manifest")
    args = parser.parse_args()
    sizing = json.loads(args.manifest.read_text(encoding="utf-8"))
    capacity = CAPACITIES[sizing["part"]]
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    partition = args.manifest.with_name("fifo_sized_partition.onnx")
    if sizing["sized_partition_sha256"] != sha256(partition):
        raise ValueError("The FIFO partition changed after sizing.")
    if sizing["missing_profiles"]:
        raise ValueError(f"Missing profiles: {sizing['missing_profiles']}")
    register_hls_activation()
    model = ModelWrapper(str(partition))
    estimates = model.analysis(partial(res_estimation, fpgapart=sizing["part"]))
    hls_sources = {}
    for component in args.hls_cache.glob("code_gen_ipgen_*/project_*/sol1/impl/ip/component.xml"):
        name = component.parents[3].name.removeprefix("project_")
        report = component.parents[2] / "syn/report" / f"{name}_csynth.xml"
        if report.is_file():
            hls_sources[name] = report
    resources = Counter()
    measured_hls = 0
    for node in model.graph.node:
        node_estimates = estimates[node.name].copy()
        if is_hls_node(node) and node.name in hls_sources:
            data = ElementTree.parse(hls_sources[node.name]).find(".//AreaEstimates/Resources")
            node_estimates.update({field.tag: int(field.text) for field in data if (field.text or "").isdigit()})
            measured_hls += 1
        if node.op_type == "Thresholding_rtl" and model.get_initializer(node.input[1]).shape[0] == 1:
            op = getCustomOp(deepcopy(node))
            op.set_nodeattr("NumChannels", op.get_nodeattr("PE"))
            node_estimates.update(LUT=op.lut_estimation(sizing["part"]),
                                  BRAM_18K=op.bram_estimation(sizing["part"]), URAM=op.uram_estimation(sizing["part"]))
        resources.update({key: int(node_estimates.get(key, 0)) for key in capacity})
    exceeds = [key for key, limit in capacity.items() if resources[key] > limit]
    result = {"status": "exceeds_estimated_capacity" if exceeds else "capacity_estimate_passed",
              "partition_sha256": sizing["sized_partition_sha256"], "estimated_resources": dict(resources),
              "part": sizing["part"], "capacity": capacity, "measured_hls_reports": measured_hls, "exceeded": exceeds}
    report = args.manifest.with_name("fifo_check.json")
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    if exceeds:
        raise ValueError(f"Estimated design exceeds {sizing['part']} capacity in {', '.join(exceeds)}")

    ref_dir = Path(reference["reference_dir"])
    sample = np.load(ref_dir / "input.npy", allow_pickle=False)
    expected = np.load(args.reference.with_name("actual_output.npy"), allow_pickle=False)
    with TemporaryDirectory(prefix="check-fifo-software-") as temporary:
        child = software_partition(model, Path(temporary) / "partition.onnx")
        output = execute_partition(Path(reference["parent"]), child, sample)
    np.testing.assert_array_equal(output, expected)
    result.update(status="passed", software_output_values=int(output.size), max_abs_error=0.0)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
