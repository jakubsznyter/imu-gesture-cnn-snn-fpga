import sys, time
import numpy as np
import torch, torch.nn as nn
from data_prep import load_recordings, make_split, build, CLASSES, SPLIT
from models import SNN, delta_encode
from augment import augment
import os
AUG = os.environ.get("AUG", "1") == "1"     # AUG=0 switches the augmentation off
TAG = SPLIT + ("_aug" if AUG else "")

kind = sys.argv[1] if len(sys.argv) > 1 else "raw"       # raw / fir / iir
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
THETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2  # delta-encoding threshold
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 60
BATCH, LR = 32, 2e-3

torch.manual_seed(seed)
recs = load_recordings(); split = make_split(recs)
data, mean, std = build(recs, split, kind)                # the same windows as for the CNN

# windows -> spikes (once, before training)
enc = lambda part: delta_encode(torch.tensor(data[part][0]), THETA)
Str, Sva, Ste = enc("train"), enc("val"), enc("test")
Xtr = torch.tensor(data["train"][0])                    # windows BEFORE encoding (for the augmentation)
ytr, yva, yte = (torch.tensor(data[p][1]) for p in ("train", "val", "test"))
rid_te = data["test"][2]

model = SNN()
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()


@torch.no_grad()
def accuracy(S, y):
    model.eval()
    logits, n_spk = model(S, return_spikes=True)
    return (logits.argmax(1) == y).float().mean().item(), logits, n_spk


best_val, t0 = -1, time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Str))
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        opt.zero_grad()
        loss = loss_fn(model(delta_encode(augment(Xtr[idx]), THETA) if AUG else Str[idx]), ytr[idx])
        loss.backward()                                   # the surrogate gradient is used here
        opt.step()
    val_acc, _, _ = accuracy(Sva, yva)
    if val_acc > best_val:
        best_val, best_epoch = val_acc, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.3f}  val {val_acc:.3f}  ({time.time()-t0:.0f} s)")

model.load_state_dict(best_state)
test_acc, logits, n_spk = accuracy(Ste, yte)              # TEST - only once
rec_pred = [logits[rid_te == r].mean(0).argmax().item() for r in np.unique(rid_te)]
rec_true = [yte[rid_te == r][0].item() for r in np.unique(rid_te)]
rec_acc = np.mean(np.array(rec_pred) == np.array(rec_true))
print(f"\n[SNN {kind}, {TAG}, seed {seed}, theta {THETA}] best epoch {best_epoch} (val {best_val:.3f}) | "
      f"TEST windows {test_acc:.3f} | TEST recordings {rec_acc:.3f} | "
      f"spikes/window: input {Ste.sum((1,2)).mean():.0f}, hidden {n_spk.mean():.0f} | {time.time()-t0:.0f} s")
torch.save(model.state_dict(), f"weights/snn_{kind}_s{seed}_{TAG}.pt")
