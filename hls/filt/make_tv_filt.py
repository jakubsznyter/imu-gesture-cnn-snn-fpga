#!/usr/bin/env python3
"""make_tv_filt.py - test vectors for the PL filter (filt_top) from the Python fixed-point reference.

Fragments (364 samples x 6 channels, layout [t][c] = the same as frag[][] in live_gesture):
  * all held-out TEST recordings of the main split (split_mixed.json) - real IMU data;
  * 4 synthetic full-scale fragments to check accumulator range, rounding and saturation:
      0 alternating +32767 / -32768 every sample  (Nyquist, max |input| on every tap)
      1 steps -32768 -> +32767 -> -32768          (IIR overshoot -> saturation)
      2 8 Hz sine with amplitude 32767            (pass band, overshoot of the FIR ripple)
      3 random uniform int16                      (everything at once)
Output (one fragment per line, 2184 integers):
  ../data/tv_filt_raw.txt  ../data/tv_filt_fir.txt  ../data/tv_filt_iir.txt
Also prints the largest |accumulator| of both filters (must stay below 2^31 for the int32 C / HLS code).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, os.path.join(ROOT, "filters"))
from data_prep import load_recordings, Q_FIR, Q_IIR_B, Q_IIR_A      # noqa: E402
from design_filters import fir_fixed, iir_fixed                      # noqa: E402

FRAG, NCH = 364, 6
OUT = os.path.join(HERE, "..", "data")

split = json.load(open(os.path.join(ROOT, "models", "split_mixed.json")))
recs = {r["file"]: r for r in load_recordings()}
frags = []
for f in split["test"]:
    x = recs[f]["x"]
    assert x.shape == (FRAG, NCH), (f, x.shape)
    frags.append(x)

t = np.arange(FRAG)
rng = np.random.default_rng(1)
alt = np.where(t % 2 == 0, 32767, -32768)
step = np.where((t >= 100) & (t < 250), 32767, -32768)
sine = np.round(32767 * np.sin(2 * np.pi * 8.0 * t / 104.0)).astype(np.int64)
for sig in (alt, step, sine):
    frags.append(np.stack([sig if c % 2 == 0 else -np.clip(sig, -32767, 32767) for c in range(NCH)], 1))
frags.append(rng.integers(-32768, 32768, size=(FRAG, NCH)))

stats = {}
with open(os.path.join(OUT, "tv_filt_raw.txt"), "w") as fr, \
     open(os.path.join(OUT, "tv_filt_fir.txt"), "w") as ff, \
     open(os.path.join(OUT, "tv_filt_iir.txt"), "w") as fi:
    for x in frags:
        x = x.astype(np.int64)
        fir = np.stack([fir_fixed(x[:, c], Q_FIR, stats) for c in range(NCH)], 1)
        iir = np.stack([iir_fixed(x[:, c], Q_IIR_B, Q_IIR_A, stats) for c in range(NCH)], 1)
        fr.write(" ".join(map(str, x.ravel())) + "\n")
        ff.write(" ".join(map(str, fir.ravel())) + "\n")
        fi.write(" ".join(map(str, iir.ravel())) + "\n")

print(f"{len(frags)} fragments ({len(split['test'])} test recordings + 4 synthetic) -> {os.path.normpath(OUT)}")
for k in ("fir_acc", "iir_acc"):
    print(f"max |{k}| = {stats[k]}  ({np.log2(stats[k]):.2f} bits, int32 limit 2^31)")
