import sys, time
import numpy as np
import torch, torch.nn as nn
from data_prep import load_recordings, make_split, build, CLASSES, SPLIT
from models import CNN1D
from augment import augment
import os
AUG = os.environ.get("AUG", "1") == "1"     # AUG=0 switches the augmentation off
TAG = SPLIT + ("_aug" if AUG else "")

kind = sys.argv[1] if len(sys.argv) > 1 else "raw"      # raw / fir / iir
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EPOCHS, BATCH, LR = 120, 32, 1e-3

torch.manual_seed(seed)
recs = load_recordings(); split = make_split(recs)
data, mean, std = build(recs, split, kind)
Xtr, ytr = torch.tensor(data["train"][0]), torch.tensor(data["train"][1])
Xva, yva = torch.tensor(data["val"][0]),   torch.tensor(data["val"][1])
Xte, yte, rid_te = torch.tensor(data["test"][0]), torch.tensor(data["test"][1]), data["test"][2]

model = CNN1D()
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()


@torch.no_grad()
def accuracy(X, y):
    model.eval()                                  # evaluation mode (no training)
    logits = model(X)
    return (logits.argmax(1) == y).float().mean().item(), logits


best_val, best_state, t0 = -1, None, time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()                                 # training mode
    perm = torch.randperm(len(Xtr))               # random window order in every epoch
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        opt.zero_grad()                           # clear the old gradients
        loss = loss_fn(model(augment(Xtr[idx]) if AUG else Xtr[idx]), ytr[idx]) # 1-3: predict and compute the loss
        loss.backward()                           # 4: gradients (backpropagation)
        opt.step()                                # 5: optimiser step
    val_acc, _ = accuracy(Xva, yva)
    if val_acc > best_val:                        # keep the epoch that is best on VAL
        best_val, best_epoch = val_acc, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.3f}  val {val_acc:.3f}")

model.load_state_dict(best_state)                 # back to the best epoch
test_acc, logits = accuracy(Xte, yte)             # TEST - the first and only time
rec_pred = [logits[rid_te == r].mean(0).argmax().item() for r in np.unique(rid_te)]
rec_true = [yte[rid_te == r][0].item() for r in np.unique(rid_te)]
rec_acc = np.mean(np.array(rec_pred) == np.array(rec_true))
print(f"\n[{kind}, {TAG}, seed {seed}] best epoch {best_epoch} (val {best_val:.3f}) | "
      f"TEST windows {test_acc:.3f} | TEST recordings {rec_acc:.3f} | {time.time()-t0:.0f} s")
torch.save(model.state_dict(), f"weights/cnn_{kind}_s{seed}_{TAG}.pt")
