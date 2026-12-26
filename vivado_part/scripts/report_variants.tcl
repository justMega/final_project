# Post-route utilization + timing of each DFX variant in slot hier_0 (data_test_raw).
# Batch mode, project need not be open:
#   vivado -mode batch -source vivado_part/scripts/report_variants.tcl
# Writes py_code/results/comparison/hw_reports/<variant>_util.rpt (the reconfigurable module only)
# and <variant>_timing.rpt (full routed design of the run that implemented it).
set here  [file dirname [file normalize [info script]]]
set runs  [file normalize "$here/../project_imu_spi_uart.runs"]
set out   [file normalize "$here/../../py_code/results/comparison/hw_reports"]
file mkdir $out

foreach dcp [glob "$runs/*/data_test_raw_i_hier_0_*_inst_0_routed.dcp"] {
    regexp {hier_0_(.+)_inst_0_routed} [file tail $dcp] -> variant
    set rundir [file dirname $dcp]
    puts "=== $variant  ([file tail $rundir])"
    open_checkpoint $dcp
    report_utilization -file "$out/${variant}_util.rpt"
    close_design
    set full [glob -nocomplain "$rundir/*_timing_summary_routed.rpt"]
    if {[llength $full]} { file copy -force [lindex $full 0] "$out/${variant}_timing.rpt" }
}
puts "reports in $out"
