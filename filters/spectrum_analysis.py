#!/usr/bin/env python3
"""spectrum_analysis.py - justification of the cut-off frequency and evaluation of the FIR / IIR filters
on TRAIN + VAL recordings only (main split models/split_mixed.json; the test recordings are never read).

No noise-free reference is assumed:
  * gesture signal : Welch PSD of the 4 gesture classes, per-recording mean removed (gravity / offset)
  * sensor noise   : the first 0.35 s of every recording (pre-trigger part, board still at rest)
  * bands          : signal band = where 95 / 99 % of the gesture (AC) power lies,
                     noise band  = above the frequency where the gesture PSD falls to the rest-noise PSD
Filter evaluation (fixed-point filters exactly as deployed):
  * noise attenuation  : rest-segment power above fc, raw vs filtered
  * signal preservation: gesture power below the 95 % band edge, filtered / raw
  * distortion         : residual between the filtered and the delay-aligned raw gesture, in the signal band
  * delay              : cross-correlation lag raw -> filtered on the gestures (vs theoretical group delay)
Outputs: spectrum_report.txt, figures/spectrum_psd.png, figures/spectrum_filters.png
"""
import json, os, sys
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from data_prep import load_recordings, apply_filter, CLASSES      # noqa: E402
from design_filters import FS, FC                                  # noqa: E402

GESTURES = [0, 1, 2, 3]                       # circle square triangle stroke (4 = idle)
REST = 36                                     # 0.35 s pre-trigger samples (trigger at sample 42)
CH = ["ax", "ay", "az", "gx", "gy", "gz"]
NPERSEG = 128                                 # 1.23 s -> 0.81 Hz resolution for gestures

split = json.load(open(os.path.join(HERE, "..", "models", "split_mixed.json")))
use = set(split["train"]) | set(split["val"])
recs = [r for r in load_recordings() if r["file"] in use]
assert not any(r["file"] in split["test"] for r in recs)
ges = [r for r in recs if r["label"] in GESTURES]
print(f"train+val recordings: {len(recs)} (gestures {len(ges)}), test recordings not used")


def psd_group(segs, nperseg):
    """mean Welch PSD over segments, per channel; mean removed per segment"""
    P = []
    for x in segs:
        f, p = signal.welch(x - x.mean(0), fs=FS, nperseg=min(nperseg, len(x)), axis=0)
        P.append(p)
    return f, np.mean(P, 0)


f_g, P_g = psd_group([r["x"].astype(float) for r in ges], NPERSEG)
f_n, P_n = psd_group([r["x"][:REST].astype(float) for r in recs], REST)
P_n_i = np.stack([np.interp(f_g, f_n, P_n[:, c]) for c in range(6)], 1)   # noise PSD on the gesture grid

L = [f"Spectrum analysis on TRAIN+VAL only ({len(recs)} recordings, {len(ges)} gestures), fs = {FS} Hz, "
     f"deployed fc = {FC} Hz", ""]
L.append("Gesture band (AC power, mean removed per recording) vs rest (pre-trigger, board held still):")
L.append("  ch   f50%   f95%   f99%   P(0.5-5 Hz)  peak 5-15 Hz   SNR<2 above 12 Hz from   SNR at 30 Hz")
snr_edges = []
for c in range(6):
    p = P_g[:, c]
    cum = np.cumsum(p[1:]) / p[1:].sum()
    fq = [f_g[1:][np.searchsorted(cum, q)] for q in (0.5, 0.95, 0.99)]
    band = lambda lo, hi: p[(f_g >= lo) & (f_g <= hi)].sum() / p[f_g >= 0.5].sum()
    m = (f_g >= 5) & (f_g <= 15)
    fpk = f_g[m][np.argmax(p[m])]
    snr = p / np.maximum(P_n_i[:, c], 1e-12)
    low = np.where((snr < 2) & (f_g > 12))[0]
    fsnr = f_g[low[0]] if len(low) else float("nan")
    snr_edges.append(fsnr)
    s30 = snr[np.argmin(abs(f_g - 30))]
    L.append(f"  {CH[c]}  {fq[0]:5.1f}  {fq[1]:5.1f}  {fq[2]:5.1f}     {100 * band(0.5, 5):5.1f} %     {fpk:5.1f} Hz"
             f"     {fsnr:6.1f} Hz     {s30:5.1f}")
f95 = 5.0                                   # signal band for the filter evaluation: main gesture motion
L.append("  (SNR = gesture PSD / rest PSD; 'SNR<2 from' = first frequency above 12 Hz (above the 8-11 Hz hump)")
L.append("   where the gestures carry less than 2x (3 dB) the power of the board held still; nan = never.")
L.append("   The rest segments are short (36 samples, 2.9 Hz resolution): below ~10 Hz their PSD contains")
L.append("   leakage of the slow hand drift, so the SNR is only meaningful above the hump.)")
L.append("")
# ------------------------------------------------------------------- filters ----
def band_power(x, lo, hi, nperseg):
    f, p = signal.welch(x - x.mean(0), fs=FS, nperseg=min(nperseg, len(x)), axis=0)
    m = (f >= lo) & (f <= hi)
    return p[m].sum(0)


def delay_samples(raw, flt, maxlag=30):
    """lag (samples) that maximises the cross-correlation raw -> filtered (gyro, AC)"""
    best = []
    for c in range(3, 6):
        a, b = raw[:, c] - raw[:, c].mean(), flt[:, c] - flt[:, c].mean()
        cc = [np.dot(a[: len(a) - k], b[k:]) for k in range(maxlag)]
        best.append(int(np.argmax(cc)))
    return np.median(best)


L.append("Filter evaluation (deployed fixed-point filters, train+val):")
L.append(f"  noise band = {FC + 5:.0f}..52 Hz on the rest segments, signal band = 0.5..{f95:.1f} Hz (main gesture motion)")
L.append("  filter  noise atten. [dB] (acc / gyro)   signal kept [%] (acc / gyro)   residual in signal band [%]   delay [ms]")
res = {}
for kind in ("fir", "iir", "iir8"):
    na, sk, rr, dl = [], [], [], []
    for r in recs:                                           # noise: rest part after filtering the whole recording
        x = r["x"]
        y = apply_filter(x, kind)
        pn_raw = band_power(x[:REST].astype(float), FC + 5, 52, REST)
        pn_f = band_power(y[:REST].astype(float), FC + 5, 52, REST)
        na.append(10 * np.log10(pn_f / np.maximum(pn_raw, 1e-9)))
    for r in ges:
        x = r["x"]
        y = apply_filter(x, kind)
        d = int(round(delay_samples(x.astype(float), y.astype(float))))
        dl.append(d)
        xs = x.astype(float)[: len(x) - d] if d else x.astype(float)
        ys = y.astype(float)[d:]
        ps_raw = band_power(xs, 0.5, f95, NPERSEG)
        ps_f = band_power(ys, 0.5, f95, NPERSEG)
        sk.append(100 * ps_f / ps_raw)
        rr.append(100 * band_power(ys - xs, 0.5, f95, NPERSEG) / ps_raw)
    na, sk, rr = np.median(na, 0), np.median(sk, 0), np.median(rr, 0)
    res[kind] = dict(na=na, sk=sk, rr=rr, dl=np.median(dl))
    L.append(f"  {kind.upper():4s}    {na[:3].mean():6.1f} / {na[3:].mean():6.1f}"
             f"                  {sk[:3].mean():5.1f} / {sk[3:].mean():5.1f}"
             f"                   {rr.mean():5.1f}                    {np.median(dl) / FS * 1000:5.0f}")
L.append("  (medians over recordings; noise attenuation = 10 log10(P_filtered / P_raw) of the rest part;")
L.append("   residual = power of (filtered - delay-aligned raw) in the signal band / raw signal power;")
L.append("   delay = cross-correlation lag on the gyro channels, theory: FIR 144 ms, IIR 4th order ~41 ms at 2 Hz)")
text = "\n".join(L)
open(os.path.join(HERE, "spectrum_report.txt"), "w").write(text + "\n")
print(text)

# ------------------------------------------------------------------- figures ----
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for k, (grp, name) in enumerate(((range(3), "accelerometer"), (range(3, 6), "gyroscope"))):
    ax = axs[k]
    for c in grp:
        ax.semilogy(f_g, P_g[:, c], label=f"{CH[c]} gestures")
        ax.semilogy(f_n, P_n[:, c], "--", color=ax.lines[-1].get_color(), alpha=0.6, label=f"{CH[c]} rest noise")
    ax.axvline(FC, color="k", lw=1)
    ax.text(FC + 0.5, ax.get_ylim()[1] / 3, f"fc {FC:.0f} Hz", fontsize=8)
    ax.set_title(f"{name}: PSD, train+val (gestures vs pre-trigger rest)")
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("PSD [LSB$^2$/Hz]")
    ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "spectrum_psd.png"), dpi=150)

b_fir, sos = None, None
from design_filters import design_float                         # noqa: E402
b_fir, sos = design_float()
w, h_fir = signal.freqz(b_fir, worN=1024, fs=FS)
_, h_iir = signal.sosfreqz(sos, worN=1024, fs=FS)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(w, 20 * np.log10(np.abs(h_fir) + 1e-12), label="FIR 31 taps (Hamming)")
ax.plot(w, 20 * np.log10(np.abs(h_iir) + 1e-12), label="IIR Butterworth 4th order")
ax2 = ax.twinx()
ax2.semilogy(f_g, P_g[:, 3:].mean(1), color="gray", alpha=0.5, label="gesture PSD (gyro)")
ax2.semilogy(f_n, P_n[:, 3:].mean(1), color="gray", ls="--", alpha=0.5, label="rest noise PSD (gyro)")
ax2.set_ylabel("PSD [LSB$^2$/Hz]")
ax.axvline(FC, color="k", lw=1)
ax.set_ylim(-80, 5); ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("gain [dB]")
ax.set_title("filter responses vs gesture / noise spectra (train+val)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "spectrum_filters.png"), dpi=150)
print("figures: figures/spectrum_psd.png, figures/spectrum_filters.png")
