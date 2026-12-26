# Program the PYNQ-Z2 with the live design and start imu_live_app (no Vitis launcher).
#
#   C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat run_on_board.tcl      (from vitis_part\imu_live_src)
#
# Full bitstream = static part + filt_raw + raw_cnn; the PC script loads the other variants.
set here [file dirname [file normalize [info script]]]
set bit  [file normalize $here/../../vivado_live/bitstreams/full_raw_cnn.bit]
set init [file normalize $here/../live_platform/export/live_platform/hw/sdt/ps7_init.tcl]
set elf  [file normalize $here/../imu_live_app/build/imu_live_app.elf]
foreach f [list $bit $init $elf] { if {![file exists $f]} { error "missing $f (build the live design / imu_live_app first)" } }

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
puts "imu_live_app is running - now start py_code/fpga_live.py"
disconnect
