set part $::env(ISP_FPGA_PART)
puts "ACTIVE_TIER [get_vivado_tier]"
if {[string match xc7a200t* $part]} {
    puts "ARTIX_200T_MATCHES [get_parts -quiet xc7a200t*]"
}
if {[llength [get_parts -quiet $part]] != 1} {
    error "Target part $part is unavailable in this installation"
}
set_param general.maxThreads 2
set fp [open target_probe.v w]
puts $fp {module target_probe(input a, input b, output y); assign y = a & b; endmodule}
close $fp
read_verilog target_probe.v
synth_design -top target_probe -part $part -mode out_of_context
puts "TARGET_PREFLIGHT_PASS $part [version -short]"
exit
