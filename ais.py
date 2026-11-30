"""Approximate information state (AIS) model: GRU encoder, observation head, latent model."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def featurize(events):
    dt, dur, r = events[:, 0], events[:, 1], events[:, 2].astype(int)
    cont = np.stack([np.log1p(dt), np.log1p(dur / 1000)], 1)
    return torch.tensor(np.concatenate([cont, np.eye(4)[r - 1]], 1), dtype=torch.float32)


class AIS(nn.Module):
    def __init__(self, mean, std, z=32, h=64, n_users=0, d_u=0, layers=1, ln=False):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.d_u = d_u
        self.ln = ln
        if d_u:
            self.user = nn.Embedding(n_users, d_u)
            nn.init.normal_(self.user.weight, std=0.1)
        self.gru = nn.GRU(6 + d_u, z, batch_first=True)
        if layers > 1:
            self.gru_up = nn.ModuleList(nn.GRU(z, z, batch_first=True) for _ in range(layers - 1))
        zs = z * layers
        self.obs = nn.Sequential(nn.Linear(zs + 1, h), nn.ReLU(), nn.Linear(h, 2))
        self.lat = nn.Sequential(nn.Linear(zs + 1, h), nn.ReLU(), nn.Linear(h, zs))

    def norm(self, x):
        x = x.clone()
        x[..., :2] = (x[..., :2] - self.mean) / self.std
        return x

    def encode(self, x, u=None):
        x = self.norm(x)
        if self.d_u:
            x = torch.cat([x, self.user(u)[:, None].expand(-1, x.shape[1], -1)], -1)
        hs = [self.gru(x)[0]]
        for g in getattr(self, "gru_up", []):
            hs.append(g(hs[-1])[0])
        return self.norm_z(torch.cat(hs, -1))

    def norm_z(self, z):
        return F.layer_norm(z, z.shape[-1:]) if self.ln else z

    def heads(self, z, a):
        za = torch.cat([z, a], -1)
        return self.obs(za), self.norm_z(z + self.lat(za))


def losses(model, target, x, u=None):
    z_all = model.encode(x, u)
    out, z_hat = model.heads(z_all[:, :-1], model.norm(x)[:, 1:, :1])
    y_t = (x[:, 1:, 2:].argmax(-1) > 0).float()
    logdur_t = model.norm(x)[:, 1:, 1]
    with torch.no_grad():
        z_tgt = target.encode(x, u)[:, 1:]
    bce = F.binary_cross_entropy_with_logits(out[..., 0], y_t, reduction="none")
    mse = (out[..., 1] - logdur_t) ** 2
    zp = ((z_hat - z_tgt) ** 2).sum(-1)
    return bce, mse, zp


def make_batches(items, bs, device=None):
    items = sorted(items, key=lambda d: len(d[0]))
    batches = [tuple(pad_sequence(list(col), batch_first=True) for col in zip(*items[i:i + bs]))
               for i in range(0, len(items), bs)]
    if device is not None:
        batches = [tuple(t.to(device) for t in b) for b in batches]
    return batches


def ema_update(target, model, tau):
    with torch.no_grad():
        for pt, p in zip(target.parameters(), model.parameters()):
            pt.mul_(tau).add_((1 - tau) * p)
