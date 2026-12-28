#!/usr/bin/env bash
# run_filt_csim.sh - quick C-simulation of the PL filter with g++ (no Vitis needed):
#   PL code (filt.cpp) and PS code (filters/imu_filters.c) against the Python reference.
#   Test vectors first:  python3 make_tv_filt.py
set -e
cd "$(dirname "$0")"
F=../../filters
gcc -O2 -c -I$F $F/imu_filters.c -o imu_filters.o
g++ -O2 -std=c++14 -I$F filt.cpp tb_filt.cpp imu_filters.o -o tb_filt
./tb_filt "$@"
