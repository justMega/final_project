create_pblock pblock_hier_0
add_cells_to_pblock [get_pblocks pblock_hier_0] [get_cells -quiet [list data_test_raw_i/hier_0]]
resize_pblock [get_pblocks pblock_hier_0] -add {SLICE_X56Y100:SLICE_X109Y149 \
                                                DSP48_X3Y40:DSP48_X4Y59 \
                                                RAMB18_X4Y40:RAMB18_X5Y59 \
                                                RAMB36_X4Y20:RAMB36_X5Y29 \
}
set_property RESET_AFTER_RECONFIG true [get_pblocks pblock_hier_0]
set_property SNAPPING_MODE ON [get_pblocks pblock_hier_0]
