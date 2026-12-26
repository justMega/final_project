# data_live pins (from const1.xdc) and clocks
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
create_generated_clock -name clk_div -source [get_ports clk] -divide_by 66  [get_pins -hierarchical -filter {NAME =~ *clk_divider*clk_div_sig_reg/Q}]
# PS clock <-> IMU clocks: only BRAM (true dual port), frame_count (GPIO, PS reads it twice)
# and the 1-bit swap level cross -> asynchronous
set_clock_groups -asynchronous -group [get_clocks -include_generated_clocks sys_clk]  -group [get_clocks -of_objects [get_pins -hierarchical -filter {NAME =~ *processing_system7_0*PS7_i/FCLKCLK[0]}]]
set_false_path -from [get_ports {rst en capture}]

