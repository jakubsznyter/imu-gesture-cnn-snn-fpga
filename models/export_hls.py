"""export_hls.py - export of the final models to HLS.
Writes to ../hls/data/:
  formats.h      - fixed-point types (single source of truth for HLS)
  norm.h         - input normalisation: mean (LSB) and 1/std
  cnn_weights.h  - CNN weights, already quantised
  snn_weights.h  - SNN weights + beta and threshold theta, already quantised
  tv_*.txt       - test vectors: inputs and EXPECTED outputs of the fixed-point reference (bit-exact)
"""
import os, numpy as np, torch, torch.nn.functional as F
from data_prep import load_recordings, make_split, build, apply_filter, windows, CLASSES, HERE
from models import CNN1D, SNN, delta_encode

KIND, SEED, THETA, TAG = "fir", 1, 0.15, "mixed_aug"
OUT = os.path.join(HERE, "..", "hls", "data"); os.makedirs(OUT, exist_ok=True)
W = 16
I = dict(x=5, cnn_w=1, c1=6, c2=7, c3=9, gap=8, logit=8, snn_w=2, u1=6, u2=7)   # integer bits
ACC_W, ACC_I = 32, 14                                                          # sum of U2 in the SNN


def ibits(v):
    return int(np.floor(np.log2(abs(v)))) + 2


def q(x, i, w=W):
    """ap_fixed<w,i>, AP_RND_CONV (half to even) + AP_SAT. Works on numpy and torch."""
    s = 2.0 ** (w - i); lo, hi = -2 ** (w - 1), 2 ** (w - 1) - 1
    if isinstance(x, torch.Tensor):
        return torch.clamp(torch.round(x * s), lo, hi) / s
    return np.clip(np.round(np.asarray(x, float) * s), lo, hi) / s


def raw(x, i, w=W):
    """Fixed-point value -> its integer (what is stored in the bits)."""
    return np.round(np.asarray(x, float) * 2.0 ** (w - i)).astype(np.int64)


# ---------------- data and normalisation ----------------
recs = load_recordings(); split = make_split(recs, mode="mixed")
data, mean, std = build(recs, split, KIND)
MEAN = np.round(mean).astype(np.int64)                     # mean in LSB, integer
I_ISTD = ibits((1 / std).max()); ISTD = q(1 / std, I_ISTD)


def normalize(xint):
    """(T,6) filtered integers -> normalised, on the ap_fixed<16,5> grid."""
    return q((xint - MEAN) * ISTD, I["x"])


by_file = {r["file"]: r for r in recs}
Xf, Xn, lab, rid = [], [], [], []
for k, f in enumerate(split["test"]):
    wf = windows(apply_filter(by_file[f]["x"], KIND))      # (n, 338, 6) int, after the FIR filter
    Xf.append(wf); Xn.append(normalize(wf)); lab += [by_file[f]["label"]] * len(wf); rid += [k] * len(wf)
Xf = np.concatenate(Xf); Xn = np.concatenate(Xn); lab = np.array(lab); rid = np.array(rid)
X = torch.tensor(Xn.transpose(0, 2, 1))                    # (N, 6, 338) float64 on the <16,5> grid
T = X.shape[2]

# ---------------- CNN: fixed-point reference ----------------
cnn = CNN1D(); cnn.load_state_dict(torch.load(f"weights/cnn_{KIND}_s{SEED}_{TAG}.pt")); cnn.eval()
P = {k: v.double() for k, v in cnn.state_dict().items()}
Wc = {k: q(v, I["cnn_w"]) for k, v in P.items()}
L3 = (T // 2) // 2                                         # length after 2 x MaxPool (338 -> 169 -> 84)
I_R = ibits(1 / L3); R = float(q(1 / L3, I_R))             # 1/84 as a fixed-point constant


def cnn_ref(x):
    x = q(F.conv1d(x, Wc["net.0.weight"], Wc["net.0.bias"], padding=2), I["c1"])
    x = F.max_pool1d(F.relu(x), 2)
    x = q(F.conv1d(x, Wc["net.3.weight"], Wc["net.3.bias"], padding=2), I["c2"])
    x = F.max_pool1d(F.relu(x), 2)
    x = q(F.conv1d(x, Wc["net.6.weight"], Wc["net.6.bias"], padding=2), I["c3"])
    x = q(F.relu(x).sum(2) * R, I["gap"])                  # mean = sum x (1/84)
    return q(x @ Wc["net.10.weight"].T + Wc["net.10.bias"], I["logit"])


# ---------------- SNN: fixed-point reference ----------------
snn = SNN(); snn.load_state_dict(torch.load(f"weights/snn_{KIND}_s{SEED}_{TAG}.pt")); snn.eval()
W1, B1, W2, B2 = (q(p.detach().double(), I["snn_w"]) for p in (snn.fc1.weight, snn.fc1.bias, snn.fc2.weight, snn.fc2.bias))
I_BETA = ibits(snn.beta); BETA = float(q(snn.beta, I_BETA))
TH = float(q(THETA, I["x"]))                               # threshold on the input grid
THR = snn.thr                                              # neuron threshold = 1.0 (exact)


def snn_ref(x):
    S = delta_encode(x, TH).double()                       # (N, 12, T)
    B = x.shape[0]
    u1 = torch.zeros(B, 64, dtype=torch.float64); s1 = torch.zeros_like(u1)
    u2 = torch.zeros(B, 5, dtype=torch.float64); acc = torch.zeros_like(u2); nh = torch.zeros(B)
    for t in range(T):
        u1 = q(BETA * u1 + S[:, :, t] @ W1.T + B1 - s1 * THR, I["u1"])
        s1 = (u1 > THR).double()
        u2 = q(BETA * u2 + s1 @ W2.T + B2, I["u2"])
        acc = q(acc + u2, ACC_I, ACC_W)
        nh += s1.sum(1)
    return acc, S.sum((1, 2)), nh


with torch.no_grad():
    lc = cnn_ref(X); acc, nin, nhid = snn_ref(X)
    # float reference: exactly as in training (float normalisation, PyTorch models)
    Xflt = torch.tensor(data["test"][0])
    lc_f = cnn(Xflt); ls_f = snn(delta_encode(Xflt, THETA))

ids = np.unique(rid); true = np.array([lab[rid == r][0] for r in ids])
dec = lambda o: np.array([o[rid == r].mean(0).argmax().item() for r in ids])
for name, o_q, o_f in (("CNN", lc, lc_f), ("SNN", acc, ls_f)):
    pq, pf = dec(o_q), dec(o_f)
    print(f"{name}: test float {np.mean(pf == true):.3f} | fixed-point {np.mean(pq == true):.3f} | "
          f"same decision {np.mean(pq == pf) * 100:.1f}% (recordings), "
          f"{np.mean(o_q.argmax(1).numpy() == o_f.argmax(1).numpy()) * 100:.1f}% (windows)")


# ---------------- write the headers ----------------
def arr(a):
    a = np.asarray(a, float)
    if a.ndim == 1:
        return "{" + ", ".join(repr(float(v)) for v in a) + "}"
    return "{\n  " + ",\n  ".join(arr(r) for r in a) + "}"


def typ(name, w, i):
    return f"typedef ap_fixed<{w}, {i}, AP_RND_CONV, AP_SAT> {name};\n"


hdr = "// GENERATED by models/export_hls.py - do not edit by hand\n"
with open(os.path.join(OUT, "formats.h"), "w") as h:
    h.write(hdr + "#pragma once\n#include <ap_fixed.h>\n\n")
    h.write(f"#define T_WIN {T}\n#define N_CH 6\n#define N_CLS 5\n#define L1 {T}\n#define L2 {T // 2}\n#define L3 {L3}\n\n")
    h.write(typ("x_t", W, I["x"]) + typ("istd_t", W, I_ISTD))
    h.write(typ("cnn_w_t", W, I["cnn_w"]) + typ("c1_t", W, I["c1"]) + typ("c2_t", W, I["c2"]) + typ("c3_t", W, I["c3"]))
    h.write(typ("recip_t", W, I_R) + typ("gap_t", W, I["gap"]) + typ("logit_t", W, I["logit"]))
    h.write(typ("snn_w_t", W, I["snn_w"]) + typ("beta_t", W, I_BETA) + typ("u1_t", W, I["u1"]) + typ("u2_t", W, I["u2"]))
    h.write(typ("acc_t", ACC_W, ACC_I))
with open(os.path.join(OUT, "norm.h"), "w") as h:
    h.write(hdr + "#pragma once\n#include \"formats.h\"\n\n")
    h.write(f"// x_norm = (x_filt - MEAN) * ISTD, result in x_t\nstatic const int MEAN[N_CH] = {{{', '.join(map(str, MEAN))}}};\n")
    h.write(f"static const istd_t ISTD[N_CH] = {arr(ISTD)};\n")
with open(os.path.join(OUT, "cnn_weights.h"), "w") as h:
    h.write(hdr + f"#pragma once\n#include \"formats.h\"\n// model: cnn_{KIND}_s{SEED}_{TAG}.pt\n\n")
    for name, key in (("C1_W", "net.0.weight"), ("C1_B", "net.0.bias"), ("C2_W", "net.3.weight"), ("C2_B", "net.3.bias"),
                      ("C3_W", "net.6.weight"), ("C3_B", "net.6.bias"), ("FC_W", "net.10.weight"), ("FC_B", "net.10.bias")):
        a = Wc[key].numpy(); dims = "".join(f"[{d}]" for d in a.shape)
        body = arr(a) if a.ndim < 3 else "{\n" + ",\n".join(arr(m) for m in a) + "}"
        h.write(f"static const cnn_w_t {name}{dims} = {body};\n\n")
    h.write(f"static const recip_t RECIP_L3 = {R!r};   // 1/{L3}\n")
with open(os.path.join(OUT, "snn_weights.h"), "w") as h:
    h.write(hdr + f"#pragma once\n#include \"formats.h\"\n// model: snn_{KIND}_s{SEED}_{TAG}.pt, theta {THETA}\n\n")
    for name, a in (("W1", W1), ("B1", B1), ("W2", W2), ("B2", B2)):
        a = a.numpy(); dims = "".join(f"[{d}]" for d in a.shape)
        h.write(f"static const snn_w_t {name}{dims} = {arr(a)};\n\n")
    h.write(f"static const beta_t BETA = {BETA!r};\nstatic const x_t THETA = {TH!r};\nstatic const u1_t THR = {THR!r};\n")

# ---------------- test vectors (integers = bits) ----------------
N = X.shape[0]
np.savetxt(os.path.join(OUT, "tv_input.txt"), raw(Xn.transpose(0, 2, 1).reshape(N, -1), I["x"]), fmt="%d")
np.savetxt(os.path.join(OUT, "tv_cnn_expected.txt"),
           np.c_[raw(lc.numpy(), I["logit"]), lc.argmax(1).numpy()], fmt="%d")
np.savetxt(os.path.join(OUT, "tv_snn_expected.txt"),
           np.c_[raw(acc.numpy(), ACC_I, ACC_W), nin.numpy(), nhid.numpy(), acc.argmax(1).numpy()], fmt="%d")
print(f"\nwritten to {os.path.normpath(OUT)}: {N} test windows ({len(ids)} recordings)")
print(f"formats: istd ap_fixed<16,{I_ISTD}>, 1/{L3} ap_fixed<16,{I_R}>, beta ap_fixed<16,{I_BETA}> = {BETA}, theta = {TH}")
