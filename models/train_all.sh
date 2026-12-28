#!/usr/bin/env bash
# Trains every model of the filter comparison: raw / FIR / IIR, seeds 0-2.
#   mixed: test recordings from both sessions      cross: train on s01, test on the whole s02
set -e
cd "$(dirname "$0")"
for split in mixed cross; do
  for filt in raw fir iir8; do
    for seed in 0 1 2; do
      SPLIT=$split python3 train_cnn.py $filt $seed
      SPLIT=$split python3 train_snn.py $filt $seed 0.15 60
    done
  done
done
