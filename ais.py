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


ACTS = {"relu": nn.ReLU, "silu": nn.SiLU}


class AIS(nn.Module):
    def __init__(self, mean, std, z=32, h=64, n_users=0, d_u=0, layers=1, ln=False,
                 pre_norm=False, act="relu", head_ln=False, gru_init=False, u_heads=False):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.d_u = d_u
        self.ln = ln
        self.pre_norm = pre_norm
        self.u_heads = bool(u_heads and d_u)
        act_cls = ACTS[act]
        if d_u:
            self.user = nn.Embedding(n_users, d_u)
            nn.init.normal_(self.user.weight, std=0.1)
        in_dim = 6 + d_u
        if pre_norm:
            self.in_proj = nn.Sequential(nn.Linear(in_dim, z), act_cls(), nn.LayerNorm(z))
            in_dim = z
        self.gru = nn.GRU(in_dim, z, batch_first=True)
        if layers > 1:
            self.gru_up = nn.ModuleList(nn.GRU(z, z, batch_first=True) for _ in range(layers - 1))
            if pre_norm:
                self.inter_ln = nn.ModuleList(nn.LayerNorm(z) for _ in range(layers - 1))
        if gru_init:
            for g in [self.gru, *getattr(self, "gru_up", [])]:
                nn.init.orthogonal_(g.weight_ih_l0)
                for k in range(3):
                    nn.init.orthogonal_(g.weight_hh_l0[k * z:(k + 1) * z])
                g.bias_ih_l0.data[z:2 * z].fill_(1.0)
        zs = z * layers
        head_in = zs + 1 + (d_u if self.u_heads else 0)

        def mlp(out_dim):
            if head_ln:
                return nn.Sequential(nn.Linear(head_in, h), nn.LayerNorm(h), act_cls(), nn.Linear(h, out_dim))
            return nn.Sequential(nn.Linear(head_in, h), act_cls(), nn.Linear(h, out_dim))

        self.obs = mlp(2)
        self.lat = mlp(zs)

    def norm(self, x):
        x = x.clone()
        x[..., :2] = (x[..., :2] - self.mean) / self.std
        return x

    def encode(self, x, u=None):
        x = self.norm(x)
        if self.d_u:
            x = torch.cat([x, self.user(u)[:, None].expand(-1, x.shape[1], -1)], -1)
        if self.pre_norm:
            x = self.in_proj(x)
        hs = [self.gru(x)[0]]
        for k, g in enumerate(getattr(self, "gru_up", [])):
            inp = self.inter_ln[k](hs[-1]) if self.pre_norm else hs[-1]
            hs.append(g(inp)[0])
        return self.norm_z(torch.cat(hs, -1))

    def norm_z(self, z):
        return F.layer_norm(z, z.shape[-1:]) if self.ln else z

    def heads(self, z, a, u=None):
        parts = [z, a]
        if self.u_heads:
            ue = self.user(u)
            while ue.ndim < z.ndim:
                ue = ue.unsqueeze(-2)
            parts.append(ue.expand(*z.shape[:-1], -1))
        za = torch.cat(parts, -1)
        return self.obs(za), self.norm_z(z + self.lat(za))


def losses(model, target, x, u=None, zp_mean=False):
    z_all = model.encode(x, u)
    out, z_hat = model.heads(z_all[:, :-1], model.norm(x)[:, 1:, :1], u)
    y_t = (x[:, 1:, 2:].argmax(-1) > 0).float()
    logdur_t = model.norm(x)[:, 1:, 1]
    with torch.no_grad():
        z_tgt = target.encode(x, u)[:, 1:]
    bce = F.binary_cross_entropy_with_logits(out[..., 0], y_t, reduction="none")
    mse = (out[..., 1] - logdur_t) ** 2
    sq = (z_hat - z_tgt) ** 2
    zp = sq.mean(-1) if zp_mean else sq.sum(-1)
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
