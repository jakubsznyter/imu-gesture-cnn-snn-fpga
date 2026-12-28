import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """Small 1D network: 3 convolutions over time + global average pooling + linear layer."""

    def __init__(self, n_ch=6, n_cls=5, c1=16, c2=32, c3=32, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, c1, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2),   # 338 -> 169
            nn.Conv1d(c1, c2, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2),     # 169 -> 84
            nn.Conv1d(c2, c3, k, padding=k // 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),            # mean over time -> (B, c3, 1)
            nn.Flatten(),                       # -> (B, c3)
            nn.Linear(c3, n_cls))               # -> (B, 5)

    def forward(self, x):                       # x: (B, 6, 338)
        return self.net(x)


def delta_encode(x, theta):
    """Signed delta encoding.
    x: (B, C, T) normalised signal.  Returns (B, 2C, T) of zeros and ones:
    channels 0..C-1 = 'up' spikes, channels C..2C-1 = 'down' spikes."""
    B, C, T = x.shape
    ref = x[:, :, 0].clone()                       # the reference level starts at the first sample
    up = torch.zeros_like(x)
    dn = torch.zeros_like(x)
    for t in range(1, T):
        d = x[:, :, t] - ref
        u = (d >= theta).float()                   # threshold crossed upwards
        v = (d <= -theta).float()                  # threshold crossed downwards
        up[:, :, t], dn[:, :, t] = u, v
        ref = ref + theta * (u - v)                # move the level by one step
    return torch.cat([up, dn], dim=1)


class SpikeFn(torch.autograd.Function):
    """Spike: step function (0/1) forward, smooth surrogate gradient backward (fast sigmoid)."""
    slope = 25.0                                   # steepness k of the surrogate gradient

    @staticmethod
    def forward(ctx, v):                           # v = U - threshold
        ctx.save_for_backward(v)
        return (v > 0).float()                     # the real step: 1 when U > threshold

    @staticmethod
    def backward(ctx, grad):
        v, = ctx.saved_tensors
        return grad / (SpikeFn.slope * v.abs() + 1.0) ** 2   # surrogate derivative


class SNN(nn.Module):
    """12 spike channels -> 64 LIF neurons -> 5 integrating outputs (no spikes).
    Class = largest mean output potential over all time steps."""

    def __init__(self, n_in=12, n_hid=64, n_cls=5, beta=0.9, thr=1.0):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hid)          # weights W1 (12 -> 64)
        self.fc2 = nn.Linear(n_hid, n_cls)         # weights W2 (64 -> 5)
        self.beta, self.thr = beta, thr            # leak and threshold (constants)

    def forward(self, s, return_spikes=False):     # s: (B, 12, T)
        B, _, T = s.shape
        u1 = torch.zeros(B, self.fc1.out_features) # potential of the 64 hidden neurons
        s1 = torch.zeros_like(u1)                  # their spikes from the previous step
        u2 = torch.zeros(B, self.fc2.out_features) # potential of the 5 output neurons
        acc = torch.zeros_like(u2)                 # sum of the output potential
        n_spk = torch.zeros(B)                     # hidden spike counter
        for t in range(T):
            u1 = self.beta * u1 + self.fc1(s[:, :, t]) - s1 * self.thr   # leak + input - reset
            s1 = SpikeFn.apply(u1 - self.thr)                            # spike when U > threshold
            u2 = self.beta * u2 + self.fc2(s1)
            acc = acc + u2
            n_spk = n_spk + s1.sum(1)
        out = acc / T
        return (out, n_spk) if return_spikes else out
