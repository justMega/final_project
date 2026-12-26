# ---------------------------------------------------------------------------------------------
# live_setup_copy.tcl - copy the project to ../vivado_live (without run results) and set it up
# for the live design: top data_live_wrapper, constraint set constrs_live (pins, clocks, two
# pblocks), DFX configurations for both slots, child runs.
# The original project (data_test_raw DFX build) is not touched.
#
#   slots : data_live_i/hier_0 (NN, 6 RMs)  pblock X1Y2   (same as data_test_raw)
#           data_live_i/filt_0 (filter, 3 RMs) pblock X1Y1
#   configs (filter + matching NN):
#     impl_1          : filt_raw + raw_cnn
#     child_0..4      : fir+fir_cnn, iir+iir_cnn, raw+raw_snn, fir+fir_snn, iir+iir_snn
#
# RUN IN BATCH MODE WITH THE VIVADO GUI CLOSED:
#   vivado -mode batch -source live_setup_copy.tcl
# ---------------------------------------------------------------------------------------------
set_param board.repoPaths [list [file normalize $::env(APPDATA)/Xilinx/Vivado/2026.1/xhub/board_store/xilinx_board_store/XilinxBoardStore/Vivado/2026.1/boards]]
set src_dir  [file normalize [file dirname [info script]]/..]
set live_dir [file normalize $src_dir/../vivado_live]

# 1) copy -------------------------------------------------------------------------------------
if {![file exists $live_dir/project_live.xpr]} {
    open_project $src_dir/project_imu_spi_uart.xpr
    # remember the child-run flow name before the copy
    set ::child_flow [get_property FLOW [get_runs child_0_impl_1]]
    save_project_as -exclude_run_results -force project_live $live_dir
} else {
    open_project $live_dir/project_live.xpr
}
set child_flow [expr {[info exists ::child_flow] ? $::child_flow : ""}]
if {$child_flow eq "" && [llength [get_runs -quiet child_0_impl_1]]} { set child_flow [get_property FLOW [get_runs child_0_impl_1]] }
puts "LIVE project: [get_property DIRECTORY [current_project]]  child flow: $child_flow"
update_ip_catalog -rebuild

# 2) top = data_live_wrapper (regenerated: the old one was made while data_live was empty) ----
set bd [get_files data_live.bd]
open_bd_design $bd
validate_bd_design
save_bd_design
set w [make_wrapper -files $bd -top -force]
if {[llength [get_files -quiet $w]] == 0} { add_files -norecurse $w }
set_property top data_live_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
generate_target all $bd

# 3) constraints ------------------------------------------------------------------------------
set cdir $live_dir/constraints
file mkdir $cdir
set f [open $cdir/live_pins.xdc w]
puts $f {# data_live pins (from const1.xdc) and clocks
set_property -dict {PACKAGE_PIN H16 IOSTANDARD LVCMOS33} [get_ports clk]
set_property -dict {PACKAGE_PIN D19 IOSTANDARD LVCMOS33} [get_ports rst]
set_property -dict {PACKAGE_PIN D20 IOSTANDARD LVCMOS33} [get_ports en]
set_property -dict {PACKAGE_PIN L20 IOSTANDARD LVCMOS33} [get_ports capture]
set_property -dict {PACKAGE_PIN W14 IOSTANDARD LVCMOS33} [get_ports CS]
set_property -dict {PACKAGE_PIN Y14 IOSTANDARD LVCMOS33} [get_ports MISO]
set_property -dict {PACKAGE_PIN T11 IOSTANDARD LVCMOS33} [get_ports MOSI]
set_property -dict {PACKAGE_PIN T10 IOSTANDARD LVCMOS33} [get_ports SCLK]

# 125 MHz board clock; clk_div = clk / 66 (clk_divider toggles every 33 clk cycles)
create_clock -period 8.000 -name sys_clk [get_ports clk]
create_generated_clock -name clk_div -source [get_ports clk] -divide_by 66 \
    [get_pins -hierarchical -filter {NAME =~ *clk_divider*clk_div_sig_reg/Q}]
# PS clock <-> IMU clocks: only BRAM (true dual port), frame_count (GPIO, PS reads it twice)
# and the 1-bit swap level cross -> asynchronous
set_clock_groups -asynchronous -group [get_clocks -include_generated_clocks sys_clk] \
                               -group [get_clocks -of_objects [get_pins -hierarchical -filter {NAME =~ *processing_system7_0*PS7_i/FCLKCLK[0]}]]
set_false_path -from [get_ports {rst en capture}]
}
close $f
set f [open $cdir/live_pblocks.xdc w]
puts $f {# NN slot: clock region X1Y2 (same as data_test_raw)
create_pblock pblock_hier_0
add_cells_to_pblock [get_pblocks pblock_hier_0] [get_cells -quiet [list data_live_i/hier_0]]
resize_pblock [get_pblocks pblock_hier_0] -add {SLICE_X56Y100:SLICE_X109Y149 DSP48_X3Y40:DSP48_X4Y59 RAMB18_X4Y40:RAMB18_X5Y59 RAMB36_X4Y20:RAMB36_X5Y29}
set_property RESET_AFTER_RECONFIG true [get_pblocks pblock_hier_0]
set_property SNAPPING_MODE ON [get_pblocks pblock_hier_0]

# filter slot: clock region X1Y1
create_pblock pblock_filt_0
add_cells_to_pblock [get_pblocks pblock_filt_0] [get_cells -quiet [list data_live_i/filt_0]]
resize_pblock [get_pblocks pblock_filt_0] -add {SLICE_X56Y50:SLICE_X109Y99 DSP48_X3Y20:DSP48_X4Y39 RAMB18_X4Y20:RAMB18_X5Y39 RAMB36_X4Y10:RAMB36_X5Y19}
set_property RESET_AFTER_RECONFIG true [get_pblocks pblock_filt_0]
set_property SNAPPING_MODE ON [get_pblocks pblock_filt_0]
}
close $f
if {[llength [get_filesets -quiet constrs_live]] == 0} { create_fileset -constrset constrs_live }
foreach x {live_pins.xdc live_pblocks.xdc} {
    if {[llength [get_files -quiet -of_objects [get_filesets constrs_live] */$x]] == 0} {
        add_files -fileset constrs_live -norecurse $cdir/$x
    }
}
set_property target_constrs_file $cdir/live_pins.xdc [get_filesets constrs_live]
set_property constrset constrs_live [get_runs synth_1]

# 4) DFX configurations -------------------------------------------------------------------------
# reconfig modules of the two slots (names come from the BDC instances, e.g. raw_cnn_inst_1)
proc rm_for {variant} {
    set m [get_reconfig_modules -quiet -filter "NAME =~ ${variant}_inst_*"]
    # prefer the one that belongs to data_live (partition def of a data_live slot)
    foreach r $m {
        set pd [get_property PARTITION_DEF $r]
        if {[string match -nocase *data_live* $pd] || [string match -nocase *data_live* [get_property NAME $pd]]} { return $r }
    }
    return [lindex [lsort $m] end]
}
puts "PARTITION DEFS:"
foreach pd [get_partition_defs] { puts "   $pd : [get_reconfig_modules -of_objects $pd]" }

# old configurations / child runs of data_test_raw are not valid for this top
foreach r [get_runs -quiet child_*_impl_1] { delete_runs $r }
foreach c [get_pr_configurations -quiet] { if {![string match lc_* $c]} { catch {delete_pr_configurations $c} } }

set configs {
    lc_raw_cnn filt_raw raw_cnn
    lc_fir_cnn filt_fir fir_cnn
    lc_iir_cnn filt_iir iir_cnn
    lc_raw_snn filt_raw raw_snn
    lc_fir_snn filt_fir fir_snn
    lc_iir_snn filt_iir iir_snn
}
foreach {c f n} $configs {
    set rf [rm_for $f]; set rn [rm_for $n]
    if {[llength [get_pr_configurations -quiet $c]] == 0} {
        create_pr_configuration -name $c -partitions [list data_live_i/filt_0:$rf data_live_i/hier_0:$rn]
    }
    puts "CONFIG $c : filt_0=$rf hier_0=$rn"
}
set_property PR_CONFIGURATION lc_raw_cnn [get_runs impl_1]
set_property constrset constrs_live [get_runs impl_1]
set i 0
foreach {c f n} [lrange $configs 3 end] {
    set r child_${i}_impl_1
    if {[llength [get_runs -quiet $r]] == 0} {
        create_run $r -parent_run impl_1 -flow $child_flow -pr_config $c
    }
    set_property PR_CONFIGURATION $c [get_runs $r]
    incr i
}
foreach r [get_runs -filter {NAME == impl_1 || NAME =~ child_*_impl_1}] {
    set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true $r
    puts "RUN $r config=[get_property PR_CONFIGURATION $r] constrset=[get_property CONSTRSET $r]"
}
close_project
puts "live_setup_copy.tcl done"
