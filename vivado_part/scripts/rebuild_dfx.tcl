# ---------------------------------------------------------------------------------------------
# rebuild_dfx.tcl - after HLS kernels were repackaged: upgrade them in the DFX variants of
# data_test_raw, resynthesize, reimplement all 6 configurations and write the bitstreams
# (+ .bin for PCAP), then copy them to vivado_part/bitstreams/.
# RUN IN BATCH MODE WITH THE VIVADO GUI CLOSED:
#   vivado -mode batch -source rebuild_dfx.tcl
# ---------------------------------------------------------------------------------------------
set_param board.repoPaths [list [file normalize $::env(APPDATA)/Xilinx/Vivado/2026.1/xhub/board_store/xilinx_board_store/XilinxBoardStore/Vivado/2026.1/boards]]
set proj_dir [file normalize [file dirname [info script]]/..]
open_project $proj_dir/project_imu_spi_uart.xpr
update_ip_catalog -rebuild

# 1) upgrade the kernels inside the six variants (only those whose IP changed get upgraded)
foreach v {raw_cnn raw_snn fir_cnn iir_cnn fir_snn iir_snn} {
    open_bd_design [get_files $v.bd]
    current_bd_design $v
    catch {upgrade_ip [get_ips -quiet -filter "NAME =~ ${v}_imu_*"]} msg; puts "upgrade $v: $msg"
    validate_bd_design
    save_bd_design
}
open_bd_design [get_files data_test_raw.bd]
current_bd_design data_test_raw
validate_bd_design
save_bd_design

# The slot keeps its own generated copies of the variants (<variant>_inst_0); upgrading the variant
# BDs does not refresh them - regenerate the output products of data_test_raw so they pick up the new IPs.
set bd [get_files data_test_raw.bd]
reset_target all $bd
generate_target all $bd
foreach ip [get_ips -filter {NAME =~ *_inst_0_imu_*}] { puts [format "SLOT COPY %-40s locked=%s rev=%s" $ip [get_property IS_LOCKED $ip] [get_property CORE_REVISION $ip]] }

# 2) synthesis (static + all variants), then all implementation runs to bitstream
set impl [get_runs -filter {NAME == impl_1 || NAME =~ child_*_impl_1}]
reset_run $impl
reset_run synth_1
foreach r [get_runs -quiet -filter {NAME =~ *_inst_0_synth_1 || NAME =~ *_inst_0_imu_*_synth_1}] { reset_run $r }
set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true $impl
launch_runs synth_1 -jobs 2
wait_on_run synth_1
puts "RUN synth_1: [get_property STATUS [get_runs synth_1]]"
launch_runs impl_1 child_0_impl_1 child_1_impl_1 child_2_impl_1 child_3_impl_1 child_4_impl_1 -to_step write_bitstream -jobs 2
foreach r {impl_1 child_0_impl_1 child_1_impl_1 child_2_impl_1 child_3_impl_1 child_4_impl_1} { wait_on_run $r; puts "RUN $r: [get_property STATUS [get_runs $r]]" }

# 3) collect bitstreams
set rd $proj_dir/project_imu_spi_uart.runs
set out $proj_dir/bitstreams
file mkdir $out
file copy -force $rd/impl_1/data_test_raw_wrapper.bit $out/full_raw_cnn.bit
file copy -force $rd/impl_1/data_test_raw_wrapper.bin $out/full_raw_cnn.bin
foreach f [glob $rd/impl_1/data_test_raw_i_hier_0_*_partial.bin $rd/child_*_impl_1/data_test_raw_i_hier_0_*_partial.bin] {
    regexp {hier_0_(.*)_inst_0_partial} [file tail $f] -> v
    file copy -force $f $out/$v.bin
    puts "bitstream $v.bin"
}
close_project
puts "rebuild_dfx.tcl done"
