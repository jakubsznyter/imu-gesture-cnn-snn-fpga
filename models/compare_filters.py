"""Comparison raw / FIR / IIR (8th order): accuracy, SNN spike counts and filter parameters.
Loads the saved models (3 seeds) and evaluates everything on the TEST set."""
import numpy as np, torch
from data_prep import load_recordings, make_split, build, _b, _sos8, SPLIT
from models import CNN1D, SNN, delta_encode

FS, THETA, TAG, SEEDS = 104, 0.15, SPLIT + "_aug", (0, 1, 2)     # SPLIT=cross python3 compare_filters.py
KINDS = ("raw", "fir", "iir8")
recs = load_recordings(); split = make_split(recs, mode=SPLIT)


def rec_acc(logits, y, rid):
    """Accuracy per RECORDING: decision = mean over the windows of one recording."""
    ids = np.unique(rid)
    pred = np.array([logits[rid == r].mean(0).argmax().item() for r in ids])
    true = np.array([y[rid == r][0] for r in ids])
    return (pred == true).mean()


res = {}
for kind in KINDS:
    data, _, _ = build(recs, split, kind)
    X = torch.tensor(data["test"][0]); y, rid = data["test"][1], data["test"][2]
    S = delta_encode(X, THETA)
    cnn, snn, hid = [], [], []
    for s in SEEDS:
        m = CNN1D(); m.load_state_dict(torch.load(f"weights/cnn_{kind}_s{s}_{TAG}.pt")); m.eval()
        with torch.no_grad():
            cnn.append(rec_acc(m(X), y, rid))
        m = SNN(); m.load_state_dict(torch.load(f"weights/snn_{kind}_s{s}_{TAG}.pt")); m.eval()
        with torch.no_grad():
            lg, n_spk = m(S, return_spikes=True)
        snn.append(rec_acc(lg, y, rid)); hid.append(n_spk.float().mean().item())
    res[kind] = dict(cnn=cnn, snn=snn, spk_in=S.sum((1, 2)).mean().item(), spk_hid=np.mean(hid))


# --- filter parameters (from the same coefficients as in data_prep) ---
def iir_impulse(sos, n=1024):
    """Impulse response of a biquad cascade (float)."""
    x = np.zeros(n); x[0] = 1.0
    for b0, b1, b2, a0, a1, a2 in np.asarray(sos, float):
        y = np.zeros(n); x1 = x2 = y1 = y2 = 0.0
        for i in range(n):
            y[i] = (b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0
            x2, x1, y2, y1 = x1, x[i], y1, y[i]
        x = y
    return x


gd = lambda h: (np.arange(len(h)) * h).sum() / h.sum()     # group delay at 0 Hz [samples]
n_fir = len(_b)
delay = {"raw": "0 ms", "fir": f"{gd(np.asarray(_b, float)) / FS * 1e3:.0f} ms"}
stab = {"raw": "-", "fir": "always (no feedback)"}
mults = {"raw": "0", "fir": f"{(n_fir + 1) // 2} ({n_fir} taps, symmetry)"}
for k, sos in (("iir8", np.asarray(_sos8, float)),):
    delay[k] = f"{gd(iir_impulse(sos)) / FS * 1e3:.0f} ms"
    pole = max(np.abs(np.roots([1, a1 / a0, a2 / a0])).max() for _, _, _, a0, a1, a2 in sos)
    stab[k] = f"max |pole| = {pole:.3f}"
    mults[k] = f"{5 * len(sos)} ({len(sos)} biquads)"

f = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
pct = lambda k, key: f"{res[k][key]:.0f}" + ("" if k == "raw" else f" ({(res[k][key] / res['raw'][key] - 1) * 100:+.0f}%)")
rows = [
    ("CNN: test (recordings)", *(f(res[k]["cnn"]) for k in KINDS)),
    (f"SNN: test (theta={THETA})", *(f(res[k]["snn"]) for k in KINDS)),
    ("SNN: input spikes / window", *(pct(k, "spk_in") for k in KINDS)),
    ("SNN: hidden spikes / window", *(pct(k, "spk_hid") for k in KINDS)),
    ("filter delay at 0 Hz", *(delay[k] for k in KINDS)),
    ("phase", "-", "linear", "non-linear"),
    ("stability", *(stab[k] for k in KINDS)),
    ("multiplications/sample/axis", *(mults[k] for k in KINDS)),
]
W = [29, 17, 25, 21]
line = "+" + "+".join("-" * w for w in W) + "+"
print(f"\nFilter comparison [{SPLIT}] | test: {len(split['test'])} recordings, window 338 samples (3.25 s), "
      f"{len(SEEDS)} seeds, mean ± std\n{line}")
print("|" + "|".join(f" {h:<{w-1}}" for h, w in zip(("", "raw", "FIR", "IIR"), W)) + "|\n" + line)
for r in rows:
    print("|" + "|".join(f" {c:<{w-1}}" for c, w in zip(r, W)) + "|")
print(line)
