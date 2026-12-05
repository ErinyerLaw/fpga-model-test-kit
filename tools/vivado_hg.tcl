proc reports {stage clock_ns} {
    report_utilization -file reports/utilization_${stage}.rpt
    report_timing_summary -file reports/timing_${stage}.rpt
    report_power -file reports/power_${stage}.rpt
    set out [open reports/metrics_${stage}.tsv w]
    puts $out "metric\tvalue"
    puts $out "stage\t$stage"
    puts $out "vivado_version\t[version -short]"
    puts $out "part\t[get_property PART [current_design]]"
    puts $out "target_clock_ns\t$clock_ns"
    set paths [get_timing_paths -quiet -max_paths 1 -delay_type max]
    if {[llength $paths] == 1} {
        puts $out "worst_setup_slack_ns\t[get_property SLACK $paths]"
    }
    close $out
}

set clock_ns $::env(ISP_CLOCK_NS)
set_param general.maxThreads $::env(ISP_MAX_THREADS)
file mkdir reports
set rtl_dir [file normalize rtl]
set output_dir [file normalize reports]
set fp [open reports/clock.xdc w]
puts $fp "create_clock -name accelerator_clk -period $clock_ns \[get_ports clk\]"
close $fp
cd $rtl_dir
read_verilog [list BlockSequence.v BlockSequence_bb.v]
read_xdc $output_dir/clock.xdc
synth_design -top BlockSequence -part $::env(ISP_FPGA_PART) -mode out_of_context
if {[llength [get_cells -quiet -hier -filter {IS_BLACKBOX == 1}]] > 0} {
    error {Unresolved black boxes remain after synthesis}
}
cd ..
write_checkpoint -force reports/synth.dcp
reports synth $clock_ns
if {[info exists ::env(ISP_REQUIRE_URAM)] && $::env(ISP_REQUIRE_URAM) eq {1}} {
    set uram_count [llength [get_cells -quiet -hier -filter {REF_NAME =~ URAM288* && IS_PRIMITIVE == 1}]]
    puts "INFERRED_URAM_PRIMITIVES $uram_count"
    if {$uram_count == 0} {
        error {The synthesized design contains no UltraRAM primitives}
    }
}
if {$::env(ISP_IMPLEMENT) eq {1}} {
    opt_design
    place_design
    route_design
    write_checkpoint -force reports/routed.dcp
    report_route_status -file reports/route_status.rpt
    reports routed $clock_ns
}
exit
