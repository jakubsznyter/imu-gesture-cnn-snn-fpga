import sys, numpy as np, torch
from data_prep import load_recordings, make_split, build, CLASSES, SPLIT
from models import CNN1D
import os
AUG = os.environ.get("AUG", "1") == "1"
TAG = SPLIT + ("_aug" if AUG else "")

kind = sys.argv[1] if len(sys.argv) > 1 else "raw"
recs = load_recordings(); split = make_split(recs)
data, mean, std = build(recs, split, kind)
X, y, rid = torch.tensor(data["test"][0]), data["test"][1], data["test"][2]

K = len(CLASSES); cm = np.zeros((K, K), int); wrong = []
for seed in (0, 1, 2):
    model = CNN1D()
    model.load_state_dict(torch.load(f"weights/cnn_{kind}_s{seed}_{TAG}.pt")); model.eval()
    with torch.no_grad():
        logits = model(X)
    for r in np.unique(rid):                         # decision per recording = mean of its windows
        pred = logits[rid == r].mean(0).argmax().item(); true = y[rid == r][0]
        cm[true, pred] += 1
        if pred != true:
            wrong.append((seed, split["test"][r], CLASSES[pred]))

print(f"Confusion matrix: CNN {kind}, {TAG}, sum of 3 seeds (row = truth, column = prediction)")
print(" " * 10 + "".join(f"{c[:7]:>9s}" for c in CLASSES))
for i, c in enumerate(CLASSES):
    print(f"{c:10s}" + "".join(f"{v:9d}" for v in cm[i]))
prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
print()
for i, c in enumerate(CLASSES):
    print(f"{c:10s} precision {prec[i]:.2f}   recall {rec[i]:.2f}")
print("\nWrong recordings:")
for s, f, p in wrong:
    print(f"  seed {s}: {f:45s} -> {p}")
