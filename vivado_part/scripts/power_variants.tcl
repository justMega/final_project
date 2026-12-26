# Vectorless power ESTIMATE (report_power) of each DFX variant, full routed design (static + slot).
# Batch mode, project need not be open:
#   vivado -mode batch -source vivado_part/scripts/power_variants.tcl
# Writes py_code/results/comparison/hw_reports/<variant>_power.rpt (hierarchical, incl. hier_0).
# Default activity: 12.5 % toggle rate on inputs, propagated vectorless. Not a measurement.
set here [file dirname [file normalize [info script]]]
set runs [file normalize "$here/../project_imu_spi_uart.runs"]
set out  [file normalize "$here/../../py_code/results/comparison/hw_reports"]
file mkdir $out

foreach rm [glob "$runs/*/data_test_raw_i_hier_0_*_inst_0_routed.dcp"] {
    regexp {hier_0_(.+)_inst_0_routed} [file tail $rm] -> variant
    set full "[file dirname $rm]/data_test_raw_wrapper_routed.dcp"
    puts "=== $variant"
    open_checkpoint $full
    report_power -hierarchical_depth 4 -file "$out/${variant}_power.rpt"
    close_design
}
puts "reports in $out"
