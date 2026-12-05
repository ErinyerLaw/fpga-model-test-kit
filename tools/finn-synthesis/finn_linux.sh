#!/usr/bin/env bash
set -euo pipefail
vivado_bin="${XILINX_VIVADO:?Set the Linux Vivado installation path}/bin"
vitis_bin="${XILINX_VITIS:?Set the Linux Vitis installation path}/bin"
if [[ ! -x "$vivado_bin/vivado" || ! -x "$vitis_bin/vitis-run" ]]; then
    echo "Vivado or vitis-run is missing. Check the Linux AMD Unified installation mount." >&2
    exit 2
fi
if [[ "${XILINXD_LICENSE_FILE:-}" == /fpga.lic && ! -r /fpga.lic ]]; then
    echo "Vivado license file /fpga.lic is not readable in the container." >&2
    exit 2
fi
# FlexNet can abort when it loads libudev after the Vivado allocator.
# Load the system library first for Vivado and for the tools started by FINN.
udev=/lib/x86_64-linux-gnu/libudev.so.1
if [[ -r "$udev" ]]; then
    export LD_PRELOAD="$udev${LD_PRELOAD:+:$LD_PRELOAD}"
    echo "Preloaded system libudev for AMD licensing: $udev"
else
    echo "System libudev is unavailable. Install libudev1 in the FINN AMD runtime image." >&2
fi
export PATH="$vivado_bin:$vitis_bin:$PATH"
command -v vivado
vivado -version
command -v vitis-run
vitis-run --version
vivado -mode batch -notrace -source /launch/vivado_probe.tcl -log /experiment/logs/target_vivado.log -journal /experiment/logs/target_vivado.jou
python -u /launch/finn_build.py
