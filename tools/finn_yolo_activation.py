"""Vitis HLS implementation of FINN's FP32 piecewise polynomial activation."""

from pathlib import Path

from finn.custom_op.fpgadataflow.hls import custom_op as hls_variants
from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.custom_op.fpgadataflow.pwpolyf import PWPolyF
from finn.custom_op.general.pwpolyfunction import (
    CLAMP_CFG, EXP_BASE, EXP_CLAMP, NUM_OCTAVES, _fit_coefficients,
)
from qonnx.custom_op.registry import add_op_to_domain, getCustomOp


class PWPolyF_hls(PWPolyF, HLSBackend):
    # FINN's resource reporter passes an FPGA part to all estimators.
    # Preserve the inherited estimates until the HLS and Vivado reports exist.
    def bram_estimation(self, fpgapart=None):
        return super().bram_estimation()

    def lut_estimation(self, fpgapart=None):
        return super().lut_estimation()

    def uram_estimation(self, fpgapart=None):
        return super().uram_estimation()

    def get_nodeattr_types(self):
        return {
            **PWPolyF.get_nodeattr_types(self),
            **HLSBackend.get_nodeattr_types(self),
            "cpp_interface": ("s", False, "hls_vector", {"hls_vector"}),
        }

    def generate_params(self, model, path):
        function = self.get_nodeattr("func")
        mantissa_bits = self.get_nodeattr("K")
        degree = self.get_nodeattr("degree")
        settings = CLAMP_CFG[function]
        coeffs = _fit_coefficients(function, mantissa_bits, degree=degree)
        rows = ",\n".join("    {" + ", ".join(f"{float(c):.9e}f" for c in row) + "}" for row in coeffs)
        positive_clamp = "x" if settings["pos_passthrough"] else f'{settings["pos_clamp"]:.9e}f'
        (Path(path) / "activation.hpp").write_text(
            f"""#pragma once
#include <cstdint>
#include <cstring>

static const float coefficients[{len(coeffs)}][{degree + 1}] = {{
{rows}
}};

static inline float activate(float x) {{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const bool negative = (bits >> 31) != 0;
    const unsigned exponent = (bits >> 23) & 255;
    if (exponent >= {EXP_CLAMP})
        return negative ? {settings["neg_clamp"]:.9e}f : {positive_clamp};

    unsigned segment = 0;
    if (exponent >= {EXP_BASE}) {{
        const unsigned sub = (bits >> {23 - mantissa_bits}) & {(1 << mantissa_bits) - 1};
        const unsigned octave = exponent - {EXP_BASE};
        segment = 1 + (octave << {mantissa_bits}) + sub;
        if (negative)
            segment += {NUM_OCTAVES << mantissa_bits};
    }}
    float y = coefficients[segment][{degree}];
    for (int term = {degree - 1}; term >= 0; --term) {{
#pragma HLS UNROLL
        const float product = x * y;
        y = coefficients[segment][term] + product;
    }}
    return y;
}}
""",
            encoding="utf-8",
        )

    def global_includes(self):
        self.code_gen_dict["$GLOBALS$"] = ['#include <hls_vector.h>', '#include "activation.hpp"']

    def defines(self, var):
        self.code_gen_dict["$DEFINES$"] = [
            f'constexpr unsigned LANES = {self.get_nodeattr("PE")};',
            f"constexpr unsigned WORDS = {int(self.get_number_output_values())};",
        ]

    def blackboxfunction(self):
        stream = "hls::stream<hls::vector<float, LANES>>"
        self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
            f"void {self.onnx_node.name}({stream} &in0_V, {stream} &out0_V)"
        ]

    def pragmas(self):
        super().pragmas()
        self.code_gen_dict["$PRAGMAS$"].extend((
            "#pragma HLS aggregate variable=in0_V compact=bit",
            "#pragma HLS aggregate variable=out0_V compact=bit",
        ))

    def docompute(self):
        self.code_gen_dict["$DOCOMPUTE$"] = ["""for (unsigned word = 0; word < WORDS; ++word) {
    #pragma HLS PIPELINE II=1
    const auto input = in0_V.read();
    hls::vector<float, LANES> output;
    for (unsigned lane = 0; lane < LANES; ++lane) {
        #pragma HLS UNROLL
        output[lane] = activate(input[lane]);
    }
    out0_V.write(output);
}"""]


def register_hls_activation():
    add_op_to_domain("finn.custom_op.fpgadataflow.hls", PWPolyF_hls)
    hls_variants["PWPolyF_hls"] = PWPolyF_hls


def select_hls_activation(model, cfg):
    """Select portable FP32 arithmetic on devices that lack DSPFP32."""
    register_hls_activation()
    for node in model.get_nodes_by_op_type("PWPolyF"):
        getCustomOp(node).set_nodeattr("preferred_impl_style", "hls")
    return model
