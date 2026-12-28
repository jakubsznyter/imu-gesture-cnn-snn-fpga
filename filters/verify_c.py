#!/usr/bin/env python3
"""verify_c.py - checks that the C filters (imu_filters.c) give EXACTLY the
same numbers as the bit-accurate Python model, on every recording.
Usage: gcc -O2 -o test_filters test_filters.c imu_filters.c && python3 verify_c.py"""
import glob, os, subprocess, sys
import numpy as np
from design_filters import design_float, quantize_fir, quantize_iir, fir_fixed, iir_fixed, HERE

data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "dataset", "data")
b, sos = design_float(); q = quantize_fir(b); qb, qa = quantize_iir(sos)
files = sorted(glob.glob(os.path.join(data, "*", "*.csv")))
bad = 0
for f in files:
    out = subprocess.run([os.path.join(HERE, "test_filters"), f], capture_output=True, text=True, check=True).stdout
    c = np.array([[int(t) for t in l.split()] for l in out.strip().splitlines()])
    d = np.loadtxt(f, delimiter=",", comments="#", skiprows=4).astype(np.int64)
    for ch in range(6):
        x = d[:, 2 + ch]
        if not (np.array_equal(c[:, 3*ch + 1], fir_fixed(x, q)) and np.array_equal(c[:, 3*ch + 2], iir_fixed(x, qb, qa))):
            bad += 1
print(f"{len(files)} recordings x 6 channels: {bad} mismatches between C and Python")
