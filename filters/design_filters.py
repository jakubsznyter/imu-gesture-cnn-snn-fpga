#!/usr/bin/env python3
"""
design_filters.py - design the FIR and IIR low-pass filters, convert them to
fixed point, check them and write the C header used on the board.

  FIR : N taps, Hamming window, fc            -> Q1.15 coefficients (int16)
  IIR : Butterworth order M as M/2 biquads     -> Q2.14 coefficients (int16)

Outputs (folder of this script):
  filter_coeffs.h          coefficients for C / HLS
  figures/*.png            float vs fixed responses, poles, errors
  report.txt               numbers for the report (gains, delay, errors, ranges)

Usage:  python3 design_filters.py [--data ../dataset/data]
"""
import argparse, glob, os
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------ parameters ----
FS        = 104.0      # sampling frequency [Hz]
FC        = 10.0       # cut-off frequency [Hz]
FIR_TAPS  = 31         # FIR length (odd -> symmetric, delay (N-1)/2 samples)
IIR_ORDER = 4          # Butterworth order (even) -> IIR_ORDER/2 biquads
FIR_FRAC  = 15         # FIR coefficients Q1.15  (value = int / 2^15)
IIR_FRAC  = 14         # IIR coefficients Q2.14  (value = int / 2^14), |a1| < 2
INT16_MIN, INT16_MAX = -32768, 32767

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- design ----
def design_float():
    b_fir = signal.firwin(FIR_TAPS, FC, fs=FS, window="hamming")
    sos = signal.butter(IIR_ORDER, FC, fs=FS, output="sos")
    # give every biquad a DC gain of exactly 1 (keeps all numbers in range)
    for s in sos:
        s[:3] *= (1 + s[4] + s[5]) / s[:3].sum()
    return b_fir, sos


def quantize_fir(b):
    q = np.round(b * 2**FIR_FRAC).astype(np.int64)
    q[FIR_TAPS // 2] += 2**FIR_FRAC - q.sum()          # DC gain exactly 1
    return q


def quantize_iir(sos):
    """Q2.14, then correct b1 so that every section has DC gain exactly 1:
       b0 + b1 + b2 = 1 + a1 + a2   (in integers)."""
    qb, qa = [], []
    for s in sos:
        b = np.round(s[:3] * 2**IIR_FRAC).astype(np.int64)
        a = np.round(s[4:] * 2**IIR_FRAC).astype(np.int64)
        b[1] = (2**IIR_FRAC + a[0] + a[1]) - b[0] - b[2]
        qb.append(b); qa.append(a)
    return np.array(qb), np.array(qa)


# ------------------------------------------------- bit-accurate models ------
def round_shift(acc, sh):
    """round to nearest (half up) and shift right - same as C: (acc + 2^(sh-1)) >> sh"""
    return (acc + (1 << (sh - 1))) >> sh


def sat16(v):
    return np.clip(v, INT16_MIN, INT16_MAX)


def fir_fixed(x, q, stats=None):
    """x: int array of one channel. State initialised with the first sample."""
    hist = np.full(FIR_TAPS, x[0], dtype=np.int64)
    y = np.empty_like(x)
    for n, v in enumerate(x):
        hist = np.roll(hist, 1); hist[0] = v
        acc = int(np.dot(hist, q))
        if stats is not None:
            stats["fir_acc"] = max(stats.get("fir_acc", 0), abs(acc))
        y[n] = sat16(round_shift(acc, FIR_FRAC))
    return y


def iir_fixed(x, qb, qa, stats=None):
    """Direct form I biquads in series, 16-bit state, init with the first sample."""
    out = x.astype(np.int64)
    for b, a in zip(qb, qa):
        x1 = x2 = y1 = y2 = int(out[0])
        y = np.empty_like(out)
        for n, v in enumerate(out):
            v = int(v)
            acc = b[0]*v + b[1]*x1 + b[2]*x2 - a[0]*y1 - a[1]*y2
            if stats is not None:
                stats["iir_acc"] = max(stats.get("iir_acc", 0), abs(int(acc)))
            yn = int(sat16(round_shift(int(acc), IIR_FRAC)))
            x2, x1, y2, y1 = x1, v, y1, yn
            y[n] = yn
        out = y
    return out


def fir_float(x, b):
    zi = signal.lfilter_zi(b, 1) * x[0]
    return signal.lfilter(b, 1, x, zi=zi)[0]


def iir_float(x, sos):
    zi = signal.sosfilt_zi(sos) * x[0]
    return signal.sosfilt(sos, x, zi=zi)[0]


# ------------------------------------------------------------------ main ----
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(HERE, "..", "dataset", "data"))
    a = p.parse_args()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    R = []
    def rep(s=""):
        print(s); R.append(s)

    b_fir, sos = design_float()
    q_fir = quantize_fir(b_fir)
    qb, qa = quantize_iir(sos)
    b_firq = q_fir / 2**FIR_FRAC
    sosq = np.hstack([qb / 2**IIR_FRAC, np.ones((len(qb), 1)), qa / 2**IIR_FRAC])

    rep(f"fs = {FS} Hz, fc = {FC} Hz")
    rep(f"FIR: {FIR_TAPS} taps, Hamming, Q1.{FIR_FRAC}, delay {(FIR_TAPS-1)//2} samples "
        f"= {1000*(FIR_TAPS-1)/2/FS:.1f} ms, sum of coefficients = {q_fir.sum()} (= 2^{FIR_FRAC})")
    rep(f"IIR: Butterworth order {IIR_ORDER} = {len(qb)} biquads, Q2.{IIR_FRAC}")
    for i, (b, aa) in enumerate(zip(qb, qa)):
        rep(f"  section {i}: b = {b.tolist()}  a1,a2 = {aa.tolist()}")

    # --- stability: poles of the QUANTISED IIR
    rep("\nIIR stability (poles of the quantised filter, must be < 1):")
    for i, (b, aa) in enumerate(zip(qb, qa)):
        poles = np.roots([1, aa[0] / 2**IIR_FRAC, aa[1] / 2**IIR_FRAC])
        rep(f"  section {i}: |p| = {np.round(np.abs(poles), 5).tolist()}")
    assert all(np.all(np.abs(np.roots([1, aa[0]/2**IIR_FRAC, aa[1]/2**IIR_FRAC])) < 1) for aa in qa)

    # --- frequency responses float vs fixed
    w, hf = signal.freqz(b_fir, 1, worN=4096, fs=FS)
    _, hfq = signal.freqz(b_firq, 1, worN=4096, fs=FS)
    _, hi = signal.sosfreqz(sos, worN=4096, fs=FS)
    _, hiq = signal.sosfreqz(sosq, worN=4096, fs=FS)
    db = lambda h: 20*np.log10(np.maximum(np.abs(h), 1e-7))
    _, gd_i = signal.group_delay(signal.sos2tf(sos), w=w, fs=FS)
    rep("\n          gain@2Hz  gain@10Hz  gain@20Hz  gain@30Hz   delay@2Hz")
    for name, h in [("FIR float", hf), ("FIR fixed", hfq), ("IIR float", hi), ("IIR fixed", hiq)]:
        g = lambda f: db(h)[np.argmin(abs(w - f))]
        d = (FIR_TAPS-1)/2 if "FIR" in name else gd_i[np.argmin(abs(w - 2))]
        rep(f"{name:10s} {g(2):7.2f}   {g(10):7.2f}   {g(20):7.1f}   {g(30):7.1f}  {1000*d/FS:7.1f} ms")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].plot(w, db(hf), "C0", label="FIR float"); ax[0].plot(w, db(hfq), "C0--", label="FIR fixed Q1.15")
    ax[0].plot(w, db(hi), "C2", label="IIR float"); ax[0].plot(w, db(hiq), "C2--", label="IIR fixed Q2.14")
    ax[0].set_ylim(-100, 5); ax[0].axvline(FC, color="k", ls=":"); ax[0].grid(alpha=.3); ax[0].legend()
    ax[0].set_xlabel("frequency [Hz]"); ax[0].set_ylabel("[dB]"); ax[0].set_title("Float vs fixed-point")
    th = np.linspace(0, 2*np.pi, 400); ax[1].plot(np.cos(th), np.sin(th), "k", lw=.8)
    for i, (s, aa) in enumerate(zip(sos, qa)):
        pf = np.roots([1, s[4], s[5]]); pq = np.roots([1, aa[0]/2**IIR_FRAC, aa[1]/2**IIR_FRAC])
        ax[1].plot(pf.real, pf.imag, "o", mfc="none", ms=10, label=f"poles float, section {i}")
        ax[1].plot(pq.real, pq.imag, "x", ms=8, label=f"poles fixed, section {i}")
    ax[1].plot([-1], [0], "o", color="C3", ms=5, label="zeros (z = -1)")
    ax[1].set_aspect("equal"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8, loc="lower left")
    ax[1].set_title("IIR: poles inside the unit circle = stable")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fixed_vs_float.png"), dpi=110)

    # --- run on the recordings: fixed vs float, accumulator ranges
    files = sorted(glob.glob(os.path.join(a.data, "*", "*.csv")))
    stats, err_fir, err_iir = {}, [], []
    for f in files:
        d = np.loadtxt(f, delimiter=",", comments="#", skiprows=4).astype(np.int64)
        for k in range(2, 8):
            x = d[:, k]
            err_fir.append(fir_fixed(x, q_fir, stats) - fir_float(x.astype(float), b_fir))
            err_iir.append(iir_fixed(x, qb, qa, stats) - iir_float(x.astype(float), sos))
    ef, ei = np.concatenate(err_fir), np.concatenate(err_iir)
    rep(f"\nFixed vs float on {len(files)} recordings x 6 channels ({ef.size} samples):")
    rep(f"  FIR error [LSB]: max |e| = {np.abs(ef).max():.2f}, RMS = {np.sqrt(np.mean(ef**2)):.3f}")
    rep(f"  IIR error [LSB]: max |e| = {np.abs(ei).max():.2f}, RMS = {np.sqrt(np.mean(ei**2)):.3f}")
    rep(f"  (1 LSB = 0.122 mg accel / 8.75 mdps gyro; sensor noise at rest ~ tens of LSB)")
    worst_fir = 32768 * np.abs(q_fir).sum()
    rep("\nAccumulator range (overflow check):")
    rep(f"  FIR: max seen {stats['fir_acc']:.3e} = 2^{np.log2(stats['fir_acc']):.1f}, worst case "
        f"32768*sum|b| = {worst_fir:.3e} = 2^{np.log2(worst_fir):.1f} -> needs {int(np.ceil(np.log2(worst_fir)))+1} bit signed")
    rep(f"  IIR: max seen {stats['iir_acc']:.3e} = 2^{np.log2(stats['iir_acc']):.1f} -> 32-bit accumulator is enough")

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].hist(ef, bins=60, color="C0"); ax[0].set_title("FIR: fixed − float [LSB]")
    ax[1].hist(ei, bins=60, color="C2"); ax[1].set_title("IIR: fixed − float [LSB]")
    for x_ in ax: x_.grid(alpha=.3); x_.set_xlabel("error [LSB]")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fixed_error.png"), dpi=110)

    # --- C header
    with open(os.path.join(HERE, "filter_coeffs.h"), "w") as h:
        h.write("/* Generated by design_filters.py - do not edit by hand */\n")
        h.write("#ifndef FILTER_COEFFS_H\n#define FILTER_COEFFS_H\n#include <stdint.h>\n\n")
        h.write(f"/* fs = {FS} Hz, fc = {FC} Hz */\n")
        h.write(f"#define FIR_TAPS   {FIR_TAPS}\n#define FIR_FRAC   {FIR_FRAC}   /* Q1.{FIR_FRAC} */\n")
        h.write("static const int16_t FIR_COEF[FIR_TAPS] = {\n    " +
                ", ".join(str(int(v)) for v in q_fir) + "\n};\n\n")
        h.write(f"#define IIR_SECTIONS {len(qb)}\n#define IIR_FRAC     {IIR_FRAC}   /* Q2.{IIR_FRAC} */\n")
        h.write("/* per section: b0 b1 b2 a1 a2 ;  y = b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2 */\n")
        h.write("static const int16_t IIR_COEF[IIR_SECTIONS][5] = {\n" +
                ",\n".join("    {" + ", ".join(str(int(v)) for v in list(b) + list(aa)) + "}"
                           for b, aa in zip(qb, qa)) + "\n};\n\n#endif\n")
    with open(os.path.join(HERE, "report.txt"), "w") as f:
        f.write("\n".join(R) + "\n")
    print("\nwritten: filter_coeffs.h, report.txt, figures/")


if __name__ == "__main__":
    main()
