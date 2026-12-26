# ---------------------------------------------------------------------------------------------
# rename_variants.tcl - rename the DFX slot variants:  dfx_nn -> raw_cnn ,  rm_snn -> raw_snn
# Run in the Vivado Tcl console with the project open (all block designs saved).
# Vivado has no "rename" for block designs: save a copy under the new name, point the slot
# (hier_0 in data_test_raw) at the copies, then remove the old ones from the project.
# ---------------------------------------------------------------------------------------------
set renames {dfx_nn raw_cnn rm_snn raw_snn}

foreach {old new} $renames {
    if {[llength [get_files -quiet $new.bd]]} { puts "$new.bd already exists, skipping"; continue }
    open_bd_design [get_files $old.bd]
    current_bd_design $old
    save_bd_design_as -force $new   ;# -force: overwrite a leftover copy from an earlier, interrupted run
    foreach d [get_bd_designs -quiet] { catch {close_bd_design $d} }
    set newf [file join [file dirname [file dirname [get_property NAME [get_files $old.bd]]]] $new $new.bd]
    if {[llength [get_files -quiet $new.bd]] == 0} { add_files -norecurse $newf }
}

# point the slot at the new variants (raw_cnn active)
open_bd_design [get_files data_test_raw.bd]
current_bd_design data_test_raw
set_property -dict [list CONFIG.LIST_SYNTH_BD {raw_cnn.bd:raw_snn.bd} CONFIG.LIST_SIM_BD {raw_cnn.bd:raw_snn.bd} \
                         CONFIG.ACTIVE_SYNTH_BD {raw_cnn.bd} CONFIG.ACTIVE_SIM_BD {raw_cnn.bd}] [get_bd_cells /hier_0]
# the kernel's gmem may only see the BRAM (exclusions are lost when the variant list changes)
foreach sp [get_bd_addr_spaces -quiet /hier_0/*/Data_m_axi_gmem] {
    foreach seg [get_bd_addr_segs -quiet {/hier_0/*/s_axi_CTRL/Reg /dfx_decoupler_0/s_axi_reg/Reg}] {
        catch {exclude_bd_addr_seg -target_address_space $sp $seg}
    }
}
validate_bd_design
save_bd_design

# remove the old block designs from the project and from disk
foreach {old new} $renames {
    set f [get_files -quiet $old.bd]
    if {[llength $f]} {
        set d [file dirname [get_property NAME $f]]
        remove_files $f
        file delete -force $d
        puts "removed $old.bd"
    }
}
# generated copies of the old variants (filesets <old>_inst_0) are no longer used
foreach {old new} $renames {
    set fs [get_filesets -quiet ${old}_inst_0]
    if {[llength $fs]} {
        set d [file dirname [get_property NAME [lindex [get_files -quiet -of $fs *.bd] 0]]]
        delete_fileset $fs
        catch {file delete -force $d}
        puts "removed fileset ${old}_inst_0"
    }
}
puts "variants of hier_0: [get_property CONFIG.LIST_SYNTH_BD [get_bd_cells /hier_0]]  (active: [get_property CONFIG.ACTIVE_SYNTH_BD [get_bd_cells /hier_0]])"
foreach v {raw_cnn raw_snn} {
    open_bd_design [get_files $v.bd]
    puts "$v cells: [get_bd_cells]"
    foreach seg [get_bd_addr_segs -hier -filter {NAME =~ SEG_*}] { puts [format "  %-50s 0x%08X %s" $seg [get_property OFFSET $seg] [get_property RANGE $seg]] }
}
current_bd_design data_test_raw
puts "rename_variants.tcl done"
