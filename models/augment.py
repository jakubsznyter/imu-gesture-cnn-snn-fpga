import torch
import torch.nn.functional as F


def augment(x, scale=(0.7, 1.3), speed=(0.85, 1.15), noise=0.0):
    """Random variants of the TRAINING windows. x: (B, 6, T), already normalised.
    Every window gets its own amplitude scale, tempo and noise."""
    B, C, T = x.shape
    out = torch.empty_like(x)
    s = torch.empty(B, 1, 1).uniform_(*scale)          # amplitude: small / large gesture
    r = torch.empty(B).uniform_(*speed)                # tempo: >1 faster, <1 slower
    for i in range(B):
        n = max(2, round(T / r[i].item()))             # new length after the tempo change
        y = F.interpolate(x[i:i + 1], size=n, mode="linear", align_corners=True)[0]
        if n >= T:
            y = y[:, :T]                               # slower -> longer -> cut the end
        else:
            y = torch.cat([y, y[:, -1:].expand(C, T - n)], 1)   # faster -> pad the end
        out[i] = y
    return out * s + noise * torch.randn_like(out)     # + slight noise
