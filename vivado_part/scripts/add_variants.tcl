# ---------------------------------------------------------------------------------------------
# add_variants.tcl - add the FIR/IIR kernels as DFX variants of the slot hier_0 in data_test_raw
#   fir_cnn.bd -> imu_cnn_fir   iir_cnn.bd -> imu_cnn_iir   fir_snn.bd -> imu_snn_fir   iir_snn.bd -> imu_snn_iir
# and upgrade imu_cnn / imu_snn in raw_cnn / raw_snn (repackaged with the new weights).
# RUN IN BATCH MODE WITH THE VIVADO GUI CLOSED (the GUI crashes on BD create/close scripts):
#   vivado -mode batch -source add_variants.tcl -tclargs <path to project_imu_spi_uart.xpr>
# ---------------------------------------------------------------------------------------------
if {[llength [get_projects -quiet]] == 0} { open_project [lindex $argv 0] }
update_ip_catalog -rebuild

set variants {fir_cnn imu_cnn_fir iir_cnn imu_cnn_iir fir_snn imu_snn_fir iir_snn imu_snn_iir}

# 1) raw variants: upgrade the repackaged kernels
foreach v {raw_cnn raw_snn} {
    open_bd_design [get_files $v.bd]
    current_bd_design $v
    set ips [get_ips -quiet -filter "NAME =~ ${v}_imu_*"]
    if {[llength $ips]} { upgrade_ip $ips }
    validate_bd_design
    save_bd_design
}

# 2) new variants, each with the same boundary as the slot
foreach {v ip} $variants {
    open_bd_design [get_files data_test_raw.bd]
    current_bd_design data_test_raw
    if {[llength [get_files -quiet $v.bd]] == 0} {
        create_bd_design -boundary_from_container [get_bd_cells /hier_0] $v
    } else {
        open_bd_design [get_files $v.bd]
    }
    current_bd_design $v
    if {[llength [get_bd_cells -quiet ${ip}_0]] == 0} {
        create_bd_cell -type ip -vlnv xilinx.com:hls:${ip}:1.0 ${ip}_0
    }
    foreach {port pin} [list s_axi_CTRL ${ip}_0/s_axi_CTRL m_axi_gmem ${ip}_0/m_axi_gmem] {
        if {[llength [get_bd_intf_nets -quiet -of [get_bd_intf_pins $pin]]] == 0} {
            connect_bd_intf_net [get_bd_intf_ports $port] [get_bd_intf_pins $pin]
        }
    }
    foreach {port pin} [list ap_clk ${ip}_0/ap_clk ap_rst_n ${ip}_0/ap_rst_n] {
        if {[llength [get_bd_nets -quiet -of [get_bd_pins $pin]]] == 0} {
            connect_bd_net [get_bd_ports $port] [get_bd_pins $pin]
        }
    }
    assign_bd_address
    # same addresses as raw_cnn / raw_snn: registers at 0x43C0_0000, BRAM seen by the kernel at 0x4000_0000
    foreach seg [get_bd_addr_segs -of [get_bd_addr_spaces /${ip}_0/Data_m_axi_gmem]] {
        set_property offset 0x40000000 $seg; set_property range 32K $seg
    }
    foreach seg [get_bd_addr_segs -of [get_bd_addr_spaces -quiet /s_axi_CTRL]] {
        set_property offset 0x43C00000 $seg; set_property range 64K $seg
    }
    validate_bd_design
    save_bd_design
}

# 3) slot: all six variants, raw_cnn active
open_bd_design [get_files data_test_raw.bd]
current_bd_design data_test_raw
set list [join {raw_cnn.bd raw_snn.bd fir_cnn.bd iir_cnn.bd fir_snn.bd iir_snn.bd} :]
set_property -dict [list CONFIG.LIST_SYNTH_BD $list CONFIG.LIST_SIM_BD $list \
                         CONFIG.ACTIVE_SYNTH_BD {raw_cnn.bd} CONFIG.ACTIVE_SIM_BD {raw_cnn.bd}] [get_bd_cells /hier_0]
foreach sp [get_bd_addr_spaces -quiet /hier_0/*/Data_m_axi_gmem] {
    foreach seg [get_bd_addr_segs -quiet {/hier_0/*/s_axi_CTRL/Reg /dfx_decoupler_0/s_axi_reg/Reg}] {
        catch {exclude_bd_addr_seg -target_address_space $sp $seg}
    }
}
validate_bd_design
save_bd_design

# 4) report
puts "variants of hier_0: [get_property CONFIG.LIST_SYNTH_BD [get_bd_cells /hier_0]]  (active: [get_property CONFIG.ACTIVE_SYNTH_BD [get_bd_cells /hier_0]])"
foreach v {raw_cnn raw_snn fir_cnn iir_cnn fir_snn iir_snn} {
    open_bd_design [get_files $v.bd]
    current_bd_design $v
    set c [get_bd_cells]
    puts "$v: $c [get_property VLNV $c]"
    foreach seg [get_bd_addr_segs -hier -filter {NAME =~ SEG_*}] { puts [format "   %-52s 0x%08X %s" $seg [get_property OFFSET $seg] [get_property RANGE $seg]] }
}
puts "IP status:"
foreach ip [get_ips -filter {NAME =~ *imu_*}] { puts [format "   %-40s upgrade needed: %s  locked: %s" $ip [get_property UPGRADE_VERSIONS $ip] [get_property IS_LOCKED $ip]] }
current_bd_design data_test_raw
puts "add_variants.tcl done"
