# ---------------------------------------------------------------------------------------------
# dfx_nn_connect.tcl  -  DFX slot with CNN / SNN variants + DFX Decoupler in data_test_raw
# Run in the Vivado Tcl console with the project open:   source <path>/dfx_nn_connect.tcl
#
#   static  (data_test_raw.bd): PS, SmartConnect, BRAM, reset, dfx_decoupler_0
#   slot    (hier_0 = Block Design Container, DFX on), variants:
#              dfx_nn.bd  -> imu_cnn_0 only     (RM 1, CNN)
#              rm_snn.bd  -> imu_snn_0 only     (RM 2, SNN)
#   addresses (PS): BRAM 0x4000_0000 32K, kernel regs 0x43C0_0000 64K, decoupler 0x43C2_0000 64K
#   kernel gmem   : BRAM 0x4000_0000 32K only
# ---------------------------------------------------------------------------------------------

# 0) DFX for the project (= Tools > Enable Dynamic Function eXchange)
if {![get_property PR_FLOW [current_project]]} { set_property PR_FLOW 1 [current_project] }

# 1) RM 1 = dfx_nn.bd: only the CNN stays inside the slot
open_bd_design [get_files dfx_nn.bd]
current_bd_design dfx_nn
set extra [get_bd_cells -quiet {imu_snn_0 dfx_decoupler_0}]
if {[llength $extra]} { delete_bd_objs $extra }
validate_bd_design
save_bd_design

# 2) RM 2 = rm_snn.bd: same boundary as the slot, with imu_snn inside
open_bd_design [get_files data_test_raw.bd]
current_bd_design data_test_raw
if {[llength [get_files -quiet rm_snn.bd]] == 0} {
    create_bd_design -boundary_from_container [get_bd_cells /hier_0] rm_snn
} else {
    open_bd_design [get_files rm_snn.bd]
}
current_bd_design rm_snn
if {[llength [get_bd_cells -quiet imu_snn_0]] == 0} {
    create_bd_cell -type ip -vlnv xilinx.com:hls:imu_snn:1.0 imu_snn_0
}
foreach {port pin} {s_axi_CTRL imu_snn_0/s_axi_CTRL m_axi_gmem imu_snn_0/m_axi_gmem} {
    if {[llength [get_bd_intf_nets -quiet -of [get_bd_intf_pins $pin]]] == 0} {
        connect_bd_intf_net [get_bd_intf_ports $port] [get_bd_intf_pins $pin]
    }
}
foreach {port pin} {ap_clk imu_snn_0/ap_clk ap_rst_n imu_snn_0/ap_rst_n} {
    if {[llength [get_bd_nets -quiet -of [get_bd_pins $pin]]] == 0} {
        connect_bd_net [get_bd_ports $port] [get_bd_pins $pin]
    }
}
assign_bd_address
# same addresses as in the CNN variant: regs at 0x43C0_0000, BRAM seen by the kernel at 0x4000_0000
foreach seg [get_bd_addr_segs -of [get_bd_addr_spaces /imu_snn_0/Data_m_axi_gmem]] {
    set_property offset 0x40000000 $seg; set_property range 32K $seg
}
foreach seg [get_bd_addr_segs -of [get_bd_addr_spaces -quiet /s_axi_CTRL]] {
    set_property offset 0x43C00000 $seg; set_property range 64K $seg
}
validate_bd_design
save_bd_design

# 3) slot: two variants, DFX on
current_bd_design data_test_raw
set_property -dict [list CONFIG.LIST_SYNTH_BD {dfx_nn.bd:rm_snn.bd} CONFIG.LIST_SIM_BD {dfx_nn.bd:rm_snn.bd} \
                         CONFIG.ACTIVE_SYNTH_BD {dfx_nn.bd} CONFIG.ACTIVE_SIM_BD {dfx_nn.bd}] [get_bd_cells /hier_0]
set_property CONFIG.ENABLE_DFX true [get_bd_cells /hier_0]

# 4) DFX Decoupler between SmartConnect and the slot (static side)
set dec [get_bd_cells -quiet /dfx_decoupler_0]
if {[llength $dec] == 0} { set dec [create_bd_cell -type ip -vlnv xilinx.com:ip:dfx_decoupler:1.0 dfx_decoupler_0] }
set g {}
foreach {s w} {ARID 1 AWID 1 RID 1 BID 1 ARADDR 64 AWADDR 64 WDATA 32 RDATA 32 WSTRB 4 ARLOCK 1 AWLOCK 1
               ARCACHE 4 AWCACHE 4 ARPROT 3 AWPROT 3 ARQOS 4 AWQOS 4 ARREGION 4 AWREGION 4
               ARUSER 1 AWUSER 1 WUSER 1 RUSER 1 BUSER 1 WLAST 1 RLAST 1} { lappend g $s [list PRESENT 1 WIDTH $w] }
set c {}
foreach {s w} {ARADDR 7 AWADDR 7 WDATA 32 RDATA 32 WSTRB 4} { lappend c $s [list PRESENT 1 WIDTH $w] }
lappend c ARPROT {PRESENT 0} AWPROT {PRESENT 0}
# (no reset interface: a reset routed through the decoupler is seen as asynchronous by Vivado;
#  RESET_AFTER_RECONFIG on the pblock initialises the slot after loading instead)
set_property CONFIG.ALL_PARAMS [list HAS_AXI_LITE 1 HAS_SIGNAL_CONTROL 0 HAS_SIGNAL_STATUS 1 INTF [list \
    ctrl [list ID 0 VLNV xilinx.com:interface:aximm_rtl:1.0 PROTOCOL axi4lite MODE slave  SIGNALS $c] \
    gmem [list ID 1 VLNV xilinx.com:interface:aximm_rtl:1.0 PROTOCOL axi4     MODE master SIGNALS $g]]] $dec

# SmartConnect: S00 = PS, S01 = slot gmem ; M00 = BRAM, M01 = slot regs, M02 = decoupler regs
set_property -dict [list CONFIG.NUM_SI 2 CONFIG.NUM_MI 3] [get_bd_cells /smartconnect_0]

# remove the direct connections SmartConnect <-> slot and reset -> slot
foreach p {hier_0/m_axi_gmem hier_0/s_axi_CTRL} {
    set n [get_bd_intf_nets -quiet -of [get_bd_intf_pins $p]]
    if {[llength $n]} { delete_bd_objs $n }
}

# new connections through the decoupler
connect_bd_intf_net [get_bd_intf_pins /smartconnect_0/M01_AXI]   [get_bd_intf_pins $dec/s_ctrl]
connect_bd_intf_net [get_bd_intf_pins $dec/rp_ctrl]              [get_bd_intf_pins /hier_0/s_axi_CTRL]
connect_bd_intf_net [get_bd_intf_pins /hier_0/m_axi_gmem]        [get_bd_intf_pins $dec/rp_gmem]
connect_bd_intf_net [get_bd_intf_pins $dec/s_gmem]               [get_bd_intf_pins /smartconnect_0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins /smartconnect_0/M02_AXI]   [get_bd_intf_pins $dec/s_axi_reg]
# decoupler clocks/resets (the per-interface ones appear only after a validation, see below)
proc connect_dec_clocks {dec} {
    foreach pin {aclk ctrl_aclk gmem_aclk} {
        set p [get_bd_pins -quiet $dec/$pin]
        if {[llength $p] && [llength [get_bd_nets -quiet -of $p]] == 0} { connect_bd_net [get_bd_pins /processing_system7_0/FCLK_CLK0] $p }
    }
    foreach pin {s_axi_reg_aresetn ctrl_arstn gmem_arstn} {
        set p [get_bd_pins -quiet $dec/$pin]
        if {[llength $p] && [llength [get_bd_nets -quiet -of $p]] == 0} { connect_bd_net [get_bd_pins /proc_sys_reset_0/peripheral_aresetn] $p }
    }
}
connect_dec_clocks $dec

# 5) addresses
assign_bd_address
foreach seg [get_bd_addr_segs -of [get_bd_addr_spaces /processing_system7_0/Data]] {
    set tgt [get_property NAME [get_bd_addr_segs -of $seg]]
    set path [get_bd_addr_segs -of $seg]
    if {[string match *imu_*_0/s_axi_CTRL* $path]}   { set_property offset 0x43C00000 $seg; set_property range 64K $seg }
    if {[string match *dfx_decoupler_0/s_axi_reg* $path]} { set_property offset 0x43C20000 $seg; set_property range 64K $seg }
}
# kernel gmem may only see the BRAM
foreach sp [get_bd_addr_spaces -quiet -of [get_bd_cells -hier -filter {VLNV =~ xilinx.com:hls:*}] ] {}
foreach seg [get_bd_addr_segs -quiet /hier_0/*/Data_m_axi_gmem/*] {
    if {![string match *axi_bram_ctrl_0* [get_bd_addr_segs -of $seg]]} { exclude_bd_addr_seg $seg }
}

# fixed apertures on the slot boundary (the same for every variant), then let Vivado fit each variant into them
set_property APERTURES {{0x43C0_0000 64K}} [get_bd_intf_pins /hier_0/s_axi_CTRL]
set_property APERTURES {{0x4000_0000 32K}} [get_bd_intf_pins /hier_0/m_axi_gmem]
validate_bd_design -assign_dfx_addressing
validate_bd_design -quiet          ;# first pass: Vivado enables the decoupler's per-interface clock/reset pins
connect_dec_clocks $dec
validate_bd_design
save_bd_design
puts "==== address map ===="
foreach seg [get_bd_addr_segs -hier -filter {NAME =~ SEG_*}] {
    puts [format "%-60s %-40s 0x%08X %s %s" $seg [get_bd_addr_segs -of $seg] [get_property OFFSET $seg] [get_property RANGE $seg] [get_property -quiet EXCLUDED $seg]]
}
foreach v {dfx_nn rm_snn} {
    open_bd_design [get_files $v.bd]
    foreach seg [get_bd_addr_segs -hier -filter {NAME =~ SEG_*}] { puts [format "%-8s %-50s 0x%08X %s %s" $v $seg [get_property OFFSET $seg] [get_property RANGE $seg] [get_property -quiet EXCLUDED $seg]] }
}
current_bd_design data_test_raw
puts "dfx_nn_connect.tcl done"
