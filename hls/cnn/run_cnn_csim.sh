#!/usr/bin/env bash
# run_cnn_csim.sh - quick C-simulation of the CNN accelerator with g++ against the Python fixed-point reference.
# ap_fixed.h is taken from a Vitis installation; without Vitis use the open-source headers:
#   git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types
#   APINC=/path/to/HLS_arbitrary_Precision_Types/include bash run_cnn_csim.sh
set -e
cd "$(dirname "$0")"
if [ -z "$APINC" ]; then
    APINC=$(dirname "$(find ${XILINX_VITIS:-/tools} -path '*/include/ap_fixed.h' 2>/dev/null | head -1)")
fi
if [ ! -f "$APINC/ap_fixed.h" ]; then echo "ap_fixed.h not found - set APINC=..."; exit 1; fi
if [ ! -f ../data/formats.h ]; then echo "../data/formats.h missing - run models/export_hls.py first"; exit 1; fi
g++ -O2 -std=c++14 -I"$APINC" -I../data cnn.cpp tb_cnn.cpp -o tb_cnn
./tb_cnn "$@"
