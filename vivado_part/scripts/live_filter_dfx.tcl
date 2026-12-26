# ---------------------------------------------------------------------------------------------
# live_filter_dfx.tcl - data_live: finish the static part and add a second DFX slot for the filter
#
#   IMU_LH_combine --din/din_valid--> filt_0 (raw | fir | iir) --dout/dout_valid--> BRAM_IMU_ring
#
#   filt_0 = Block Design Container, DFX on, variants:
#       filt_raw.bd : din -> dout (wires only)
#       filt_fir.bd : fir_compiler (settings of fir_tb_ref.xci) -> fir_sat16
#       filt_iir.bd : iir_filter (HLS, vitis_part/iir_filter), out TREADY tied to 1
#   boundary: clk, rst_n, din[15:0], din_valid, dout[15:0], dout_valid
#
#   Ring reset ("swap" bit): axi_gpio_0 channel 2 (1 bit, PS output)
#       ring rst  = rst OR swap        filter rst_n = NOT(rst OR swap)
#     PS: swap=1 -> load filter partial -> swap=0. The ring re-aligns on the next frame and
#     frame_count restarts at 0; classify again once frame_count >= 256.
#     (No proc_sys_reset: clk_divider stops clk_div while rst is held, so a reset block
#      clocked by clk_div would miss the button. The swap bit is held for ms -> the
#      unsynchronised OR is sampled safely by the 1.9 MHz clk_div logic.)
#
#   Static fixes: clk_div through a BUFG (clock enters a DFX slot), axi_gpio_0 back
#   (ch1 = frame_count 32-bit in, ch2 = swap bit), decoupler s_axi_reg_aresetn, addresses:
#       BRAM 0x4000_0000 32K | GPIO 0x4120_0000 | kernel regs 0x43C0_0000 | decoupler 0x43C2_0000
#       kernel gmem -> BRAM 0x4000_0000 only
#
# Does NOT touch the project top, pblocks or DFX configurations.
# RUN IN BATCH MODE WITH THE VIVADO GUI CLOSED:
#   vivado -mode batch -source live_filter_dfx.tcl
# ---------------------------------------------------------------------------------------------
set_param board.repoPaths [list [file normalize $::env(APPDATA)/Xilinx/Vivado/2026.1/xhub/board_store/xilinx_board_store/XilinxBoardStore/Vivado/2026.1/boards]]
set proj_dir [file normalize [file dirname [info script]]/..]
set coe      [file normalize $proj_dir/../py_code/final_project_fir_norm.coe]
open_project $proj_dir/project_imu_spi_uart.xpr
update_ip_catalog -rebuild
if {![get_property PR_FLOW [current_project]]} { set_property PR_FLOW 1 [current_project] }

proc net_of {pin} { return [get_bd_nets -quiet -of_objects [get_bd_pins $pin]] }

# =============================================================================================
# 1) filt_raw.bd : the boundary + a straight wire
# =============================================================================================
if {[llength [get_files -quiet filt_raw.bd]] == 0} {
    create_bd_design filt_raw
    current_bd_design filt_raw
    create_bd_port -dir I -type clk clk
    create_bd_port -dir I -type rst rst_n
    set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports rst_n]
    set_property CONFIG.ASSOCIATED_RESET rst_n [get_bd_ports clk]
    create_bd_port -dir I -from 15 -to 0 din
    create_bd_port -dir I din_valid
    create_bd_port -dir O -from 15 -to 0 dout
    create_bd_port -dir O dout_valid
    connect_bd_net [get_bd_ports din]       [get_bd_ports dout]
    connect_bd_net [get_bd_ports din_valid] [get_bd_ports dout_valid]
    validate_bd_design
    save_bd_design
}
# clk_div = 125 MHz / 66 (clk_divider toggles every 33 clk cycles)
open_bd_design [get_files filt_raw.bd]
current_bd_design filt_raw
set_property CONFIG.FREQ_HZ 1893939 [get_bd_ports clk]
validate_bd_design
save_bd_design

# =============================================================================================
# 2) data_live : static fixes + container filt_0
# =============================================================================================
open_bd_design [get_files data_live.bd]
current_bd_design data_live

# --- 2a) BUFG on clk_div ------------------------------------------------------------------
if {[llength [get_bd_cells -quiet clk_bufg]] == 0} {
    set sinks [get_bd_pins -of_objects [net_of clk_divider/clk_div] -filter {DIR == I}]
    delete_bd_objs [net_of clk_divider/clk_div]
    create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf clk_bufg
    set_property CONFIG.C_BUF_TYPE BUFG [get_bd_cells clk_bufg]
    connect_bd_net [get_bd_pins clk_divider/clk_div] [get_bd_pins clk_bufg/BUFG_I]
    connect_bd_net [get_bd_pins clk_bufg/BUFG_O] [get_bd_pins $sinks]
}

# --- 2b) AXI GPIO: ch1 frame_count (in), ch2 swap bit (out) -----------------------------------
if {[llength [get_bd_cells -quiet axi_gpio_0]] == 0} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio axi_gpio_0
    set_property -dict [list CONFIG.C_IS_DUAL 1 \
        CONFIG.C_ALL_INPUTS 1   CONFIG.C_GPIO_WIDTH 32 \
        CONFIG.C_ALL_OUTPUTS_2 1 CONFIG.C_GPIO2_WIDTH 1 CONFIG.C_DOUT_DEFAULT_2 0x00000000] [get_bd_cells axi_gpio_0]
    set_property CONFIG.NUM_MI 4 [get_bd_cells smartconnect_0]
    connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M03_AXI] [get_bd_intf_pins axi_gpio_0/S_AXI]
    connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins axi_gpio_0/s_axi_aclk]
    connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] [get_bd_pins axi_gpio_0/s_axi_aresetn]
    connect_bd_net [get_bd_pins BRAM_IMU_ring_0/frame_count] [get_bd_pins axi_gpio_0/gpio_io_i]
}

# --- 2c) decoupler register-interface reset (as in data_test_raw) ---------------------------
set p [get_bd_pins -quiet dfx_decoupler_0/s_axi_reg_aresetn]
if {[llength $p] && [llength [net_of $p]] == 0} {
    connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] $p
}

# --- 2d) ring / filter reset = rst OR swap ---------------------------------------------------
# the IMU RTL resets on rst = '1'; without this the BD assumes ACTIVE_LOW and swap_rst would
# treat (rst OR swap) = 0 as "in reset"
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
if {[llength [get_bd_cells -quiet swap_or]] == 0} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic swap_or
    set_property -dict [list CONFIG.C_OPERATION or  CONFIG.C_SIZE 1] [get_bd_cells swap_or]
    disconnect_bd_net [net_of BRAM_IMU_ring_0/rst] [get_bd_pins BRAM_IMU_ring_0/rst]
    connect_bd_net [get_bd_ports rst]                 [get_bd_pins swap_or/Op1]
    connect_bd_net [get_bd_pins axi_gpio_0/gpio2_io_o] [get_bd_pins swap_or/Op2]
    connect_bd_net [get_bd_pins swap_or/Res] [get_bd_pins BRAM_IMU_ring_0/rst]
}
# filter reset: proc_sys_reset on clk_div (a real reset source, so rst_n gets ACTIVE_LOW polarity;
# logic gates pass the polarity of their input through). The swap bit is held while clk_div runs.
if {[llength [get_bd_cells -quiet swap_not]]} { delete_bd_objs [get_bd_cells swap_not] }
if {[llength [get_bd_cells -quiet swap_rst]] == 0} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset swap_rst
    connect_bd_net [get_bd_pins clk_bufg/BUFG_O] [get_bd_pins swap_rst/slowest_sync_clk]
    connect_bd_net [get_bd_pins swap_or/Res]     [get_bd_pins swap_rst/ext_reset_in]
}

# --- 2e) container filt_0 between IMU_LH_combine and the ring --------------------------------
if {[llength [get_bd_cells -quiet filt_0]] == 0} {
    foreach n {IMU_LH_combine_0_data_dout IMU_LH_combine_0_data_finished} {
        if {[llength [get_bd_nets -quiet $n]]} { delete_bd_objs [get_bd_nets $n] }
    }
    create_bd_cell -type container -reference filt_raw filt_0
    connect_bd_net [get_bd_pins IMU_LH_combine_0/data_dout]     [get_bd_pins filt_0/din]
    connect_bd_net [get_bd_pins IMU_LH_combine_0/data_finished] [get_bd_pins filt_0/din_valid]
    connect_bd_net [get_bd_pins filt_0/dout]       [get_bd_pins BRAM_IMU_ring_0/data_in]
    connect_bd_net [get_bd_pins filt_0/dout_valid] [get_bd_pins BRAM_IMU_ring_0/new_data]
    connect_bd_net [get_bd_pins clk_bufg/BUFG_O]   [get_bd_pins filt_0/clk]
}
set n [net_of filt_0/rst_n]
if {[llength $n] == 0 || [lsearch [get_bd_pins -of_objects $n] /swap_rst/peripheral_aresetn] < 0} {
    if {[llength $n]} { delete_bd_objs $n }
    connect_bd_net [get_bd_pins swap_rst/peripheral_aresetn] [get_bd_pins filt_0/rst_n]
}
save_bd_design

# =============================================================================================
# 3) filt_fir.bd / filt_iir.bd with the same boundary as filt_0
# =============================================================================================
foreach v {filt_fir filt_iir} {
    current_bd_design data_live
    if {[llength [get_files -quiet $v.bd]] == 0} {
        create_bd_design -boundary_from_container [get_bd_cells /filt_0] $v
    } else {
        open_bd_design [get_files $v.bd]
    }
    current_bd_design $v
    if {$v eq "filt_fir" && [llength [get_bd_cells -quiet fir_sat16_0]] == 0} {
        if {[llength [get_files -quiet -of_objects [get_filesets sources_1] */fir_sat16.vhd]] == 0} {
            add_files -fileset sources_1 -norecurse $proj_dir/project_imu_spi_uart.srcs/sources_1/new/fir_sat16.vhd
            update_compile_order -fileset sources_1
        }
        if {[llength [get_bd_cells -quiet fir_compiler_0]]} { delete_bd_objs [get_bd_cells fir_compiler_0] }
        create_bd_cell -type ip -vlnv xilinx.com:ip:fir_compiler:7.2 fir_compiler_0
        set_property -dict [list \
            CONFIG.CoefficientSource COE_File CONFIG.Coefficient_File $coe CONFIG.Coefficient_Sets 1 \
            CONFIG.Filter_Type Single_Rate CONFIG.Number_Channels 6 \
            CONFIG.RateSpecification Input_Sample_Period CONFIG.SamplePeriod 16 \
            CONFIG.Coefficient_Sign Signed CONFIG.Quantization Integer_Coefficients \
            CONFIG.Coefficient_Width 16 CONFIG.Coefficient_Fractional_Bits 0 CONFIG.Coefficient_Structure Inferred \
            CONFIG.Data_Sign Signed CONFIG.Data_Width 16 CONFIG.Data_Fractional_Bits 0 \
            CONFIG.Output_Rounding_Mode Symmetric_Rounding_to_Infinity CONFIG.Output_Width 17 \
            CONFIG.Filter_Architecture Systolic_Multiply_Accumulate \
            CONFIG.DATA_Has_TLAST Not_Required CONFIG.S_DATA_Has_TUSER Not_Required \
            CONFIG.M_DATA_Has_TUSER Not_Required CONFIG.Has_ARESETn false] [get_bd_cells fir_compiler_0]
        create_bd_cell -type module -reference fir_sat16 fir_sat16_0
        connect_bd_net [get_bd_ports clk]       [get_bd_pins fir_compiler_0/aclk]
        connect_bd_net [get_bd_ports din]       [get_bd_pins fir_compiler_0/s_axis_data_tdata]
        connect_bd_net [get_bd_ports din_valid] [get_bd_pins fir_compiler_0/s_axis_data_tvalid]
        connect_bd_net [get_bd_pins fir_compiler_0/m_axis_data_tdata] [get_bd_pins fir_sat16_0/din]
        connect_bd_net [get_bd_pins fir_sat16_0/dout] [get_bd_ports dout]
        connect_bd_net [get_bd_pins fir_compiler_0/m_axis_data_tvalid] [get_bd_ports dout_valid]
    }
    if {$v eq "filt_iir" && [llength [get_bd_cells -quiet iir_filter_0]] == 0} {
        create_bd_cell -type ip -vlnv xilinx.com:hls:iir_filter:1.0 iir_filter_0
        create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant one
        connect_bd_net [get_bd_ports clk]       [get_bd_pins iir_filter_0/ap_clk]
        connect_bd_net [get_bd_ports rst_n]     [get_bd_pins iir_filter_0/ap_rst_n]
        connect_bd_net [get_bd_ports din]       [get_bd_pins iir_filter_0/in_r_TDATA]
        connect_bd_net [get_bd_ports din_valid] [get_bd_pins iir_filter_0/in_r_TVALID]
        connect_bd_net [get_bd_pins iir_filter_0/out_r_TDATA]  [get_bd_ports dout]
        connect_bd_net [get_bd_pins iir_filter_0/out_r_TVALID] [get_bd_ports dout_valid]
        connect_bd_net [get_bd_pins one/dout] [get_bd_pins iir_filter_0/out_r_TREADY]
    }
    # undo an earlier workaround (AND gate in front of ap_rst_n) if present
    if {$v eq "filt_iir" && [llength [get_bd_cells -quiet rst_buf]]} {
        delete_bd_objs [get_bd_nets -of_objects [get_bd_pins rst_buf/Op1]] [get_bd_nets -of_objects [get_bd_pins rst_buf/Res]]
        disconnect_bd_net [get_bd_nets -of_objects [get_bd_pins rst_buf/Op2]] [get_bd_pins rst_buf/Op2]
        delete_bd_objs [get_bd_cells rst_buf]
        connect_bd_net [get_bd_ports rst_n] [get_bd_pins iir_filter_0/ap_rst_n]
    }
    validate_bd_design
    save_bd_design
}

# =============================================================================================
# 4) slot list, DFX on, addresses
# =============================================================================================
current_bd_design data_live
set list filt_raw.bd:filt_fir.bd:filt_iir.bd
set_property -dict [list CONFIG.LIST_SYNTH_BD $list CONFIG.LIST_SIM_BD $list \
                         CONFIG.ACTIVE_SYNTH_BD filt_raw.bd CONFIG.ACTIVE_SIM_BD filt_raw.bd] [get_bd_cells /filt_0]
set_property CONFIG.ENABLE_DFX true [get_bd_cells /filt_0]

# clear the PS and kernel address maps (assigned + excluded), then assign explicitly
set ps [get_bd_addr_spaces /processing_system7_0/Data]
set gm [get_bd_addr_spaces /hier_0/*/Data_m_axi_gmem]
foreach sp [list $ps $gm] {
    set segs [concat [get_bd_addr_segs -quiet -of_objects $sp] [get_bd_addr_segs -quiet -excluded -of_objects $sp]]
    if {[llength $segs]} { delete_bd_objs $segs }
}
assign_bd_address -target_address_space $ps -offset 0x40000000 -range 32K [get_bd_addr_segs /axi_bram_ctrl_0/S_AXI/Mem0]
assign_bd_address -target_address_space $ps -offset 0x41200000 -range 64K [get_bd_addr_segs /axi_gpio_0/S_AXI/Reg]
assign_bd_address -target_address_space $ps -offset 0x43C20000 -range 64K [get_bd_addr_segs /dfx_decoupler_0/s_axi_reg/Reg]
assign_bd_address -target_address_space $ps -offset 0x43C00000 -range 64K [get_bd_addr_segs /hier_0/*/s_axi_CTRL/Reg]
assign_bd_address -target_address_space $gm -offset 0x40000000 -range 32K [get_bd_addr_segs /axi_bram_ctrl_0/S_AXI/Mem0]
# the kernel may only reach the BRAM
foreach s {/axi_gpio_0/S_AXI/Reg /dfx_decoupler_0/s_axi_reg/Reg /hier_0/*/s_axi_CTRL/Reg} {
    catch {exclude_bd_addr_seg -target_address_space $gm [get_bd_addr_segs $s]} msg; puts "exclude $s: $msg"
}
validate_bd_design
save_bd_design

# =============================================================================================
# 5) report
# =============================================================================================
puts "filt_0 variants: [get_property CONFIG.LIST_SYNTH_BD [get_bd_cells /filt_0]]  DFX=[get_property CONFIG.ENABLE_DFX [get_bd_cells /filt_0]]"
puts "hier_0 variants: [get_property CONFIG.LIST_SYNTH_BD [get_bd_cells /hier_0]]  DFX=[get_property CONFIG.ENABLE_DFX [get_bd_cells /hier_0]]"
foreach sp [concat [get_bd_addr_spaces /processing_system7_0/Data] [get_bd_addr_spaces -quiet /hier_0/*/Data_m_axi_gmem]] {
    puts "ADDR space $sp"
    foreach seg [get_bd_addr_segs -of_objects $sp] {
        puts [format "   %-50s 0x%08X %-5s excluded=%s" [get_property PATH [get_bd_addr_segs -of_objects $seg]] \
              [get_property OFFSET $seg] [get_property RANGE $seg] [get_property EXCLUDED $seg]]
    }
}
# C_EXT_RESET_HIGH is derived from the polarity of swap_or/Res (rst is active high)
puts "RESETCHECK swap_rst C_EXT_RESET_HIGH = [get_property CONFIG.C_EXT_RESET_HIGH [get_bd_cells swap_rst]]"
puts "RESETCHECK filt_0/rst_n net pins = [get_bd_pins -of_objects [get_bd_nets -of_objects [get_bd_pins filt_0/rst_n]]]"
close_project
puts "live_filter_dfx.tcl done"
