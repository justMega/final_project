# Program the PYNQ-Z2 and start nn_tet_app without the Vitis launcher
# (Vitis 2026.1 keeps picking the HLS driver file imu_cnn.tcl instead of ps7_init.tcl).
#
#   C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat run_on_board.tcl      (from vitis_part\nn_tet_app)
#
# Same steps as Run in the IDE: reset, full bitstream (static part + raw_cnn), PS init, download, run.
set here [file dirname [file normalize [info script]]]
set hw   [file normalize $here/../nn_test/export/nn_test/hw]
# full bitstream from the latest DFX build (static part + raw_cnn); the platform copy may be older
set bit  [file normalize $here/../../vivado_part/bitstreams/full_raw_cnn.bit]
set init $hw/ps7_init.tcl
set elf  $here/build/nn_tet_app.elf
foreach f [list $bit $init $elf] { if {![file exists $f]} { error "missing $f (build nn_tet_app / the platform first)" } }

connect
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 2000
targets -set -nocase -filter {name =~ "xc7z020*"}
puts "programming $bit"
fpga -file $bit
targets -set -nocase -filter {name =~ "APU*"}
source $init
ps7_init
ps7_post_config
targets -set -nocase -filter {name =~ "*A9*#0"}
rst -processor
puts "downloading $elf"
dow $elf
con
puts "nn_tet_app is running - now start py_code/fpga_test.py"
disconnect
