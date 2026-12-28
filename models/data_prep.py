import glob, os, sys
import numpy as np
from scipy import signal as _sg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "filters"))      # for design_filters.py
from design_filters import design_float, quantize_fir, quantize_iir, fir_fixed, iir_fixed

CLASSES = ["circle", "square", "triangle", "stroke", "idle"]
DATA_DIR = os.path.join(HERE, "..", "dataset", "data")
FILTERS = ["raw", "fir", "iir"]

# fixed-point coefficients - the same ones as on the board
_b, _sos = design_float()
Q_FIR = quantize_fir(_b)
Q_IIR_B, Q_IIR_A = quantize_iir(_sos)

# IIR variants evaluated offline only: 8th-order Butterworth (4 biquads, Q2.14)
_sos8 = _sg.butter(8, 10.0, fs=104.0, output="sos")
for _s in _sos8:
    _s[:3] *= (1 + _s[4] + _s[5]) / _s[:3].sum()
Q_IIR8_B, Q_IIR8_A = quantize_iir(_sos8)


def load_recordings(data_dir=DATA_DIR):
    """Returns the list of recordings: dict(file, label, x), where x has the shape (samples, 6)."""
    recs = []
    for label, name in enumerate(CLASSES):
        for f in sorted(glob.glob(os.path.join(data_dir, name, "*.csv"))):
            d = np.loadtxt(f, delimiter=",", comments="#", skiprows=4)
            recs.append({"file": os.path.relpath(f, data_dir),
                         "label": label,
                         "x": d[:, 2:8].astype(np.int64)})
    return recs


def apply_filter(x, kind):
    """Filters ONE whole recording (samples, 6), every axis separately.
    kind: 'raw' (no filter), 'fir', 'iir' (4th order, as in the PL) or 'iir8'
    (8th order, offline). The filter state is re-initialised at every call (= for every recording)."""
    if kind == "raw":
        return x.copy()
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        if kind == "fir":
            out[:, ch] = fir_fixed(x[:, ch], Q_FIR)
        elif kind == "iir8":                        # 8th-order Butterworth, one pass
            out[:, ch] = iir_fixed(x[:, ch], Q_IIR8_B, Q_IIR8_A)
        else:
            out[:, ch] = iir_fixed(x[:, ch], Q_IIR_B, Q_IIR_A)
    return out


SPLIT = os.environ.get("SPLIT", "mixed")      # "mixed" or "cross"


def session_of(file):
    """'circle/kuba_s01_board_circle_001.csv' -> 's01'"""
    return os.path.basename(file).split("_")[1]


def make_split(recs, mode=SPLIT, n_val=4, n_test=4, seed=0):
    """Splits WHOLE recordings into train/val/test (stratified by class).
    mode='mixed': in EVERY session and class separately: n_test -> test, n_val -> val, the rest -> train
    mode='cross': train+val only from s01, test = the whole s02 (test on a new session)
    The result is saved in split_<mode>.json; later calls only read that file."""
    import json
    path = os.path.join(HERE, f"split_{mode}.json")
    if os.path.exists(path):
        return json.load(open(path))
    rng = np.random.default_rng(seed)                 # fixed seed = repeatable split
    split = {"train": [], "val": [], "test": []}
    for label in range(len(CLASSES)):
        for ses in sorted({session_of(r["file"]) for r in recs}):
            files = sorted(r["file"] for r in recs
                           if r["label"] == label and session_of(r["file"]) == ses)
            rng.shuffle(files)
            if mode == "cross" and ses != "s01":
                split["test"] += files                # the whole s02 -> test
                continue
            nt = 0 if mode == "cross" else n_test
            split["test"]  += files[:nt]
            split["val"]   += files[nt:nt + n_val]
            split["train"] += files[nt + n_val:]
    json.dump(split, open(path, "w"), indent=1)
    return split


WIN = 338       # window length = 3.25 s (the slowest gestures take about 3.3 s)
STRIDE = 13     # window stride = 125 ms


def windows(x, win=WIN, stride=STRIDE):
    """Cuts one recording (samples, 6) into overlapping windows -> (n_windows, win, 6)."""
    starts = range(0, x.shape[0] - win + 1, stride)
    return np.stack([x[s:s + win] for s in starts])


def build(recs, split, kind):
    """For one filter ('raw'/'fir'/'iir'/'iir8') returns:
       data[part] = (X, y, rec_id)  for part in train/val/test
         X: (N, 6, WIN) float32, normalised;  y: labels;  rec_id: which recording a window comes from
       mean, std: normalisation (computed on train ONLY)."""
    by_file = {r["file"]: r for r in recs}
    data = {}
    for part in ["train", "val", "test"]:
        X, y, rid = [], [], []
        for i, f in enumerate(split[part]):
            w = windows(apply_filter(by_file[f]["x"], kind))    # first the filter, then the windows
            X.append(w)
            y += [by_file[f]["label"]] * len(w)
            rid += [i] * len(w)
        data[part] = [np.concatenate(X).astype(np.float32), np.array(y), np.array(rid)]
    mean = data["train"][0].mean(axis=(0, 1))                    # over windows and time -> 6 numbers
    std = data["train"][0].std(axis=(0, 1)) + 1e-6
    for part in data:
        data[part][0] = ((data[part][0] - mean) / std).transpose(0, 2, 1)   # -> (N, 6, WIN)
    return data, mean, std
