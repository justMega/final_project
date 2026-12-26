# ---------------------------------------------------------------------------------------------
# live_build.tcl - synthesize and implement all 6 DFX configurations of ../vivado_live
# (made by live_setup_copy.tcl) and collect the bitstreams in ../vivado_live/bitstreams:
#   full_raw_cnn.bit/.bin          full design (filt_raw + raw_cnn)
#   filt_<raw|fir|iir>.bin         filter slot partials
#   nn_<variant>.bin               NN slot partials
# RUN IN BATCH MODE WITH THE VIVADO GUI CLOSED:
#   vivado -mode batch -source live_build.tcl
# ---------------------------------------------------------------------------------------------
set_param board.repoPaths [list [file normalize $::env(APPDATA)/Xilinx/Vivado/2026.1/xhub/board_store/xilinx_board_store/XilinxBoardStore/Vivado/2026.1/boards]]
set live_dir [file normalize [file dirname [info script]]/../../vivado_live]
open_project $live_dir/project_live.xpr
update_ip_catalog -rebuild

foreach ip [get_ips -quiet -filter {NAME =~ *_inst_1_imu_*}] {
    puts [format "SLOT COPY %-40s rev=%s locked=%s" $ip [get_property CORE_REVISION $ip] [get_property IS_LOCKED $ip]]
}

# 1) synthesis (static + every reconfigurable module)
set impl [get_runs -filter {NAME == impl_1 || NAME =~ child_*_impl_1}]
reset_run synth_1
foreach r [get_runs -quiet -filter {NAME =~ *_inst_*_synth_1}] { reset_run $r }
launch_runs synth_1 -jobs 4
wait_on_run synth_1
puts "RUNSTATUS synth_1: [get_property STATUS [get_runs synth_1]]"
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { puts "SYNTH FAILED"; close_project; exit 1 }

# 2) implementation of all configurations
reset_run $impl
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
puts "RUNSTATUS impl_1: [get_property STATUS [get_runs impl_1]]"
set kids [get_runs child_*_impl_1]
launch_runs $kids -to_step write_bitstream -jobs 4
foreach r $kids { wait_on_run $r }
foreach r $impl {
    puts [format "RUNSTATUS %-16s %-40s WNS=%s WHS=%s" $r [get_property STATUS $r] \
          [get_property STATS.WNS $r] [get_property STATS.WHS $r]]
}

# 3) collect bitstreams
set rd  $live_dir/project_live.runs
set out $live_dir/bitstreams
file mkdir $out
foreach e {bit bin} {
    if {[file exists $rd/impl_1/data_live_wrapper.$e]} { file copy -force $rd/impl_1/data_live_wrapper.$e $out/full_raw_cnn.$e }
}
foreach f [glob -nocomplain $rd/impl_1/*_partial.bin $rd/child_*_impl_1/*_partial.bin] {
    set t [file tail $f]
    if {[regexp {filt_0_filt_(\w+?)_inst_\d+_partial} $t -> v]} { set dst filt_$v.bin } \
    elseif {[regexp {hier_0_(\w+?)_inst_\d+_partial} $t -> v]} { set dst nn_$v.bin } \
    else { continue }
    file copy -force $f $out/$dst
    puts "BITSTREAM $dst  <- [file dirname $f]/$t  ([file size $f] bytes)"
}
close_project
puts "live_build.tcl done"
