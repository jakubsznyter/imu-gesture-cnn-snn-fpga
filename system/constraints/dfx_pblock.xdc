# dfx_pblock.xdc - reconfigurable partition for the CNN / SNN accelerators (DFX project vivado_dfx only).
# Right part of the xc7z020, full height (clock regions X1Y0-X1Y2).
#   SLICE_X80..X113 : ~5100 slices (~20k LUT)  CNN needs 6.1k LUT, SNN 3.6k
#   DSP48 columns 3-4 : 120 DSP                CNN needs 101
#   RAMB36 columns 4-5 : 60 RAMB36 (120 RAMB18) CNN needs 20 RAMB36 + 31 RAMB18 (~36 RAMB36)
# Full clock-region height -> no partial frames shared with static logic (7-series requirement).
# The IMU SPI pins (bank 34, right edge) stay static; their routes may cross the partition.
create_pblock pblock_nn_rp
add_cells_to_pblock [get_pblocks pblock_nn_rp] [get_cells -quiet [list mainBlockDesign_i/nn_rp]]
resize_pblock [get_pblocks pblock_nn_rp] -add {SLICE_X80Y0:SLICE_X113Y149 \
                                              DSP48_X3Y0:DSP48_X4Y59 \
                                              RAMB18_X4Y0:RAMB18_X5Y59 \
                                              RAMB36_X4Y0:RAMB36_X5Y29}
set_property RESET_AFTER_RECONFIG true [get_pblocks pblock_nn_rp]
set_property SNAPPING_MODE ROUTING [get_pblocks pblock_nn_rp]
