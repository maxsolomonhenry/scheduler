"""Ground-truth learner simulators built on ext/srs-benchmark models.

Leak-free temporal split (users with uid > 100, outside GRU/LSTM Reptile pretraining):
  - Schedulers (AIS and baseline FSRS-6) only ever see each user's first 80% of reviews.
  - Ground-truth simulators (FSRS-6, GRU, LSTM-duration, DASH, ACT-R) are fitted on each
    user's held-out last 20% of reviews and cached to data/cache/simulators/{uid}.pt.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext", "srs-benchmark"))

from config import load_config
from models.act_r import ACT_R
from models.dash import DASH
from models.fsrs_v6 import FSRS6
from models.gru import GRU
from models.lstm import LSTM

SIM_NAMES = ("fsrs6", "gru", "lstm", "dash", "actr")
SIM_CACHE = "data/cache/simulators"
USER_SHARDS = "data/cache/users_days"
PRETRAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext", "srs-benchmark", "pretrain")
_DASH_WINDOWS = np.array([1.0, 7.0, 30.0, np.inf], dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure-Python/NumPy FSRS-6 helper (exact match to ext/srs-benchmark FSRS6)
# ---------------------------------------------------------------------------

def fsrs6_forgetting_curve(t, s, decay):
    factor = math.exp(min(math.log(0.9) / decay, 60.0)) - 1.0
    return (1.0 + factor * t / s) ** decay


def fsrs6_step(w, state, dt, rating):
    """Exact single-step FSRS-6 state transition: state is None or (s, d) -> (new_s, new_d)."""
    if state is None:
        s = float(w[int(rating) - 1])
        d = float(w[4] - math.exp(w[5] * (rating - 1)) + 1.0)
        return max(0.001, min(36500.0, s)), max(1.0, min(10.0, d))

    old_s, old_d = state
    r = fsrs6_forgetting_curve(dt, old_s, -w[20])
    if dt < 1.0:
        sinc = math.exp(w[17] * (rating - 3 + w[18])) * (old_s ** (-w[19]))
        if rating >= 2:
            sinc = max(1.0, sinc)
        new_s = old_s * sinc
    elif rating > 1:
        hard_pen = w[15] if rating == 2 else 1.0
        easy_bon = w[16] if rating == 4 else 1.0
        new_s = old_s * (
            1.0
            + math.exp(w[8])
            * (11.0 - old_d)
            * (old_s ** (-w[9]))
            * (math.exp((1.0 - r) * w[10]) - 1.0)
            * hard_pen
            * easy_bon
        )
    else:
        cand_s = (
            w[11]
            * (old_d ** (-w[12]))
            * (((old_s + 1.0) ** w[13]) - 1.0)
            * math.exp((1.0 - r) * w[14])
        )
        min_s = old_s / math.exp(w[17] * w[18])
        new_s = min(cand_s, min_s)

    delta_d = -w[6] * (rating - 3)
    new_d = old_d + delta_d * (10.0 - old_d) / 9.0
    d4 = w[4] - math.exp(w[5] * 3.0) + 1.0
    new_d = w[7] * d4 + (1.0 - w[7]) * new_d
    return max(0.001, min(36500.0, float(new_s))), max(1.0, min(10.0, float(new_d)))


# ---------------------------------------------------------------------------
# Fitting helpers on a user's cached shard (train 80% or held-out test 20%)
# ---------------------------------------------------------------------------

def _split_sequences(d, use_train: bool, max_cards: int = 4000):
    """Extract padded tensors for cards that have target reviews in the requested split."""
    ev, off = d["events"], d["offsets"]
    tgt = d["is_target"].copy()
    tgt[off[:-1]] = False
    mask_all = tgt & (d["is_train"] if use_train else ~d["is_train"])

    card_counts = np.add.reduceat(mask_all.astype(np.int64), off[:-1])
    cids = np.nonzero(card_counts > 0)[0]
    if len(cids) > max_cards:
        cids = np.random.default_rng(0).choice(cids, size=max_cards, replace=False)
        cids.sort()

    seqs = []
    for c in cids:
        s, e = int(off[c]), int(off[c + 1])
        m = mask_all[s:e]
        # Trim sequence after the last target in this split
        last = int(np.nonzero(m)[0][-1]) + 1
        seqs.append((ev[s:s + last], m[:last]))
    return seqs


def _pad_seqs(seqs):
    """Pack list of (ev[T,3], mask[T]) into (T_max, B, 3) tensor, mask (T_max, B), targets (T_max, B)."""
    B = len(seqs)
    T = max(len(s[0]) for s in seqs)
    arr = np.zeros((T, B, 3), dtype=np.float32)
    msk = np.zeros((T, B), dtype=np.float32)
    for b, (ev, m) in enumerate(seqs):
        L = len(ev)
        arr[:L, b] = ev
        msk[:L, b] = m.astype(np.float32)
    x = torch.from_numpy(arr)
    y = (x[..., 2] > 1).float()
    return x, torch.from_numpy(msk), y


def _fit_fsrs6(seqs, epochs: int = 80, lr: float = 0.04) -> list[float]:
    cfg = load_config(custom_args_list=["--algo", "FSRS-6"])
    cfg.device = torch.device("cpu")
    model = FSRS6(cfg)
    if not seqs:
        return [float(v) for v in model.w.data.tolist()]

    x, msk, y = _pad_seqs(seqs)  # (T, B, 3): dt, dur, rating
    T, B, _ = x.shape
    m_step = msk[1:]
    if m_step.sum() < 10:
        return [float(v) for v in model.w.data.tolist()]

    x_in = torch.stack([x[:-1, :, 0], x[:-1, :, 2]], dim=-1)  # (T-1, B, 2)
    dt_next = x[1:, :, 0]
    y_next = y[1:]

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        outputs, _ = model.forward(x_in)  # (T-1, B, 2)
        s = outputs[..., 0]
        p = model.forgetting_curve(dt_next, s, -model.w[20]).clamp(1e-6, 1.0 - 1e-6)
        bce = (F.binary_cross_entropy(p, y_next, reduction="none") * m_step).sum() / m_step.sum()
        reg = torch.sum(((model.w - model.init_w_tensor) / model.default_params_stddev_tensor) ** 2) / m_step.sum()
        (bce + reg).backward()
        opt.step()
        model.clipper(model)
        sched.step()
    return [float(v) for v in model.w.data.tolist()]


def _fit_gru(seqs, epochs: int = 25, lr: float = 5e-3) -> dict:
    cfg = load_config(custom_args_list=["--algo", "GRU", "--short", "--secs"])
    cfg.device = torch.device("cpu")
    sd = torch.load(os.path.join(PRETRAIN_DIR, "GRU-short-secs_pretrain.pth"), map_location="cpu", weights_only=True)
    model = GRU(cfg, state_dict=sd, input_mean=sd["input_mean"], input_std=sd["input_std"])
    if not seqs:
        return {k: v.cpu().clone() for k, v in model.state_dict().items()}

    x, msk, y = _pad_seqs(seqs)
    m_step = msk[1:]
    if m_step.sum() < 20:
        return {k: v.cpu().clone() for k, v in model.state_dict().items()}

    x_in = torch.stack([x[:-1, :, 0], x[:-1, :, 2]], dim=-1)  # (T-1, B, 2)
    dt_next = x[1:, :, 0].unsqueeze(-1)
    y_next = y[1:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        w_lnh, s_lnh, d_lnh = model.forward(x_in)
        p = model.forgetting_curve(dt_next.expand_as(s_lnh), w_lnh, s_lnh, d_lnh).clamp(1e-6, 1.0 - 1e-6)
        loss = (F.binary_cross_entropy(p, y_next, reduction="none") * m_step).sum() / m_step.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}


def _fit_lstm(seqs, epochs: int = 20, lr: float = 2e-3) -> dict:
    cfg = load_config(custom_args_list=["--algo", "LSTM", "--short", "--secs", "--duration"])
    cfg.device = torch.device("cpu")
    sd = torch.load(
        os.path.join(PRETRAIN_DIR, "LSTM-short-secs-duration_pretrain.pth"),
        map_location="cpu",
        weights_only=True,
    )
    model = LSTM(cfg, state_dict=sd, input_mean=sd["input_mean"], input_std=sd["input_std"])
    if not seqs:
        return {k: v.cpu().clone() for k, v in model.state_dict().items()}

    x, msk, y = _pad_seqs(seqs)
    m_step = msk[1:]
    if m_step.sum() < 20:
        return {k: v.cpu().clone() for k, v in model.state_dict().items()}

    x_in = x[:-1]  # (T-1, B, 3): dt, dur_ms, rating
    dt_next = x[1:, :, 0].unsqueeze(-1)
    y_next = y[1:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        w_lnh, s_lnh, d_lnh = model.forward(x_in)
        p = model.forgetting_curve(dt_next.expand_as(s_lnh), w_lnh, s_lnh, d_lnh).clamp(1e-6, 1.0 - 1e-6)
        loss = (F.binary_cross_entropy(p, y_next, reduction="none") * m_step).sum() / m_step.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}


def _dash_features_from_history(dts_so_far: np.ndarray, passed_so_far: np.ndarray, query_dt: float) -> np.ndarray:
    """Compute DASH's 8 time-window features for a review happening `query_dt` days after the last event.

    `dts_so_far[j]` is elapsed days between review j-1 and j (`dts_so_far[0] = 0`).
    For each past review k in 0..n-1, age at query time is sum(dts_so_far[k+1:]) + query_dt.
    """
    n = len(dts_so_far)
    feats = np.zeros(8, dtype=np.float32)
    if n == 0:
        return feats
    # Ages of each past review k=0..n-1 at query time
    rev_cum = np.cumsum(dts_so_far[1:][::-1])[::-1] if n > 1 else np.empty(0, dtype=np.float64)
    ages = np.empty(n, dtype=np.float64)
    ages[:n - 1] = rev_cum + query_dt
    ages[n - 1] = query_dt
    valid = ages[:, None] <= _DASH_WINDOWS[None, :]
    feats[0::2] = valid.sum(axis=0)
    feats[1::2] = (valid * passed_so_far[:, None]).sum(axis=0)
    return feats


def _fit_dash(seqs, epochs: int = 120, lr: float = 0.05) -> list[float]:
    cfg = load_config(custom_args_list=["--algo", "DASH"])
    cfg.device = torch.device("cpu")
    model = DASH(cfg)
    feats_list, y_list = [], []
    for ev, m in seqs:
        dts = ev[:, 0].astype(np.float64)
        passed = (ev[:, 2] > 1).astype(np.float64)
        for i in np.nonzero(m)[0]:
            if i == 0:
                continue
            feats_list.append(_dash_features_from_history(dts[:i], passed[:i], float(dts[i])))
            y_list.append(float(passed[i]))
    if len(y_list) < 10:
        return model.benchmark_state()

    X = torch.from_numpy(np.stack(feats_list))
    Y = torch.tensor(y_list, dtype=torch.float32).unsqueeze(1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        p = model.forward(X).clamp(1e-6, 1.0 - 1e-6)
        loss = F.binary_cross_entropy(p, Y)
        loss.backward()
        opt.step()
        sched.step()
    return model.benchmark_state()


def _fit_actr(seqs, epochs: int = 60, lr: float = 0.02) -> list[float]:
    cfg = load_config(custom_args_list=["--algo", "ACT-R"])
    cfg.device = torch.device("cpu")
    model = ACT_R(cfg)
    if not seqs:
        return model.benchmark_state()

    # Cap max sequence length to 32 for fast ACT-R fitting
    trimmed = [(ev[:32], m[:32]) for ev, m in seqs if m[1:32].any()]
    if not trimmed:
        return model.benchmark_state()

    x, msk, y = _pad_seqs(trimmed)
    m_step = msk[1:]
    if m_step.sum() < 10:
        return model.benchmark_state()

    sp = torch.cumsum(x[..., 0:1], dim=0)  # (T, B, 1) cumulative days
    y_next = y[1:]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        p = model.forward(sp).squeeze(-1).clamp(1e-6, 1.0 - 1e-6)  # (T-1, B)
        loss = (F.binary_cross_entropy(p, y_next, reduction="none") * m_step).sum() / m_step.sum()
        loss.backward()
        opt.step()
        model.clipper(model)
        sched.step()
    return model.benchmark_state()


def fit_user_bundle(uid: int, cache_dir: str = SIM_CACHE, force: bool = False) -> dict:
    """Fit & cache all 5 ground-truth simulators (on 20% test split) + baseline FSRS-6 (on 80% train split)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{uid}.pt")
    if os.path.exists(path) and not force:
        return torch.load(path, map_location="cpu", weights_only=False)

    d = np.load(os.path.join(USER_SHARDS, f"{uid}.npz"))
    ev, off = d["events"], d["offsets"]
    tgt = d["is_target"].copy()
    tgt[off[:-1]] = False
    tr_mask = tgt & d["is_train"]
    te_mask = tgt & ~d["is_train"]

    tr_seqs = _split_sequences(d, use_train=True, max_cards=2500)
    te_seqs = _split_sequences(d, use_train=False, max_cards=2500)

    # Duration statistics (seconds, clipped to [0.5, 60] to guard against AFK outliers)
    def dur_stats(mask):
        e = ev[mask]
        durs = np.clip(e[:, 1] / 1000.0, 0.5, 60.0)
        passed = e[:, 2] > 1
        p_d = durs[passed] if passed.any() else np.array([6.0], dtype=np.float32)
        f_d = durs[~passed] if (~passed).any() else np.array([12.0], dtype=np.float32)
        return p_d.astype(np.float32), f_d.astype(np.float32)

    tr_p_durs, tr_f_durs = dur_stats(tr_mask)
    te_p_durs, te_f_durs = dur_stats(te_mask)

    # Real initial (rating_0, dur_0_s) from cards active in the held-out test split
    init_cards = []
    for e_seq, _ in te_seqs[:300]:
        r0 = int(e_seq[0, 2])
        d0 = float(np.clip(e_seq[0, 1] / 1000.0, 0.5, 60.0))
        init_cards.append((r0, d0))
    if not init_cards:
        init_cards = [(3, float(np.median(te_p_durs)))]

    # Cap stored empirical duration pools to 2000 samples for tiny cache files
    rng = np.random.default_rng(uid)
    if len(te_p_durs) > 2000:
        te_p_durs = rng.choice(te_p_durs, 2000, replace=False)
    if len(te_f_durs) > 2000:
        te_f_durs = rng.choice(te_f_durs, 2000, replace=False)

    bundle = {
        "uid": int(uid),
        "n_train_cards": len(tr_seqs),
        "n_test_cards": len(te_seqs),
        "fsrs6_train_w": _fit_fsrs6(tr_seqs),
        "train_pass_dur_s": float(np.median(tr_p_durs)),
        "train_fail_dur_s": float(np.median(tr_f_durs)),
        "fsrs6_test_w": _fit_fsrs6(te_seqs),
        "gru_test_sd": _fit_gru(te_seqs),
        "lstm_test_sd": _fit_lstm(te_seqs),
        "dash_test_w": _fit_dash(te_seqs),
        "actr_test_w": _fit_actr(te_seqs),
        "test_pass_durs_s": te_p_durs,
        "test_fail_durs_s": te_f_durs,
        "test_pass_med_s": float(np.median(te_p_durs)),
        "test_fail_med_s": float(np.median(te_f_durs)),
        "init_cards": init_cards,
    }
    tmp = path + ".tmp"
    torch.save(bundle, tmp)
    os.replace(tmp, path)
    return bundle


# ---------------------------------------------------------------------------
# Unified step-by-step Simulator classes
# ---------------------------------------------------------------------------

class BaseSimulator:
    name: str = "base"

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pass_durs = bundle["test_pass_durs_s"]
        self.fail_durs = bundle["test_fail_durs_s"]
        self.history: list[tuple[float, float, int]] = []  # (dt_days, dur_ms, rating)

    def reset(self, first_rating: int, first_dur_s: float):
        self.history = [(0.0, float(first_dur_s) * 1000.0, int(first_rating))]

    def recall_prob(self, dt: float) -> float:
        raise NotImplementedError

    def recall_probs(self, dts: np.ndarray) -> np.ndarray:
        return np.array([self.recall_prob(float(t)) for t in dts], dtype=np.float64)

    def sample_dur_s(self, passed: bool, rng: np.random.Generator) -> float:
        pool = self.pass_durs if passed else self.fail_durs
        return float(pool[int(rng.integers(0, len(pool)))])

    def step(self, dt: float, rng: np.random.Generator) -> tuple[int, float, int]:
        """Advance card by `dt` days; return (rating, dur_s, y) with y in {0, 1}."""
        p = float(np.clip(self.recall_prob(dt), 1e-6, 1.0 - 1e-6))
        y = int(rng.random() < p)
        rating = 3 if y == 1 else 1
        dur_s = self.sample_dur_s(bool(y), rng)
        self.history.append((float(dt), dur_s * 1000.0, rating))
        self._after_append(float(dt), dur_s * 1000.0, rating)
        return rating, dur_s, y

    def _after_append(self, dt: float, dur_ms: float, rating: int):
        pass


class FSRS6Sim(BaseSimulator):
    name = "fsrs6"

    def __init__(self, bundle: dict):
        super().__init__(bundle)
        self.w = bundle["fsrs6_test_w"]
        self.state = None

    def reset(self, first_rating: int, first_dur_s: float):
        super().reset(first_rating, first_dur_s)
        self.state = fsrs6_step(self.w, None, 0.0, first_rating)

    def _after_append(self, dt: float, dur_ms: float, rating: int):
        self.state = fsrs6_step(self.w, self.state, dt, rating)

    def recall_prob(self, dt: float) -> float:
        return float(fsrs6_forgetting_curve(dt, self.state[0], -self.w[20]))

    def recall_probs(self, dts: np.ndarray) -> np.ndarray:
        s, decay = self.state[0], -self.w[20]
        factor = math.exp(min(math.log(0.9) / decay, 60.0)) - 1.0
        return (1.0 + factor * np.asarray(dts, dtype=np.float64) / s) ** decay


class GRUSim(BaseSimulator):
    name = "gru"

    def __init__(self, bundle: dict):
        super().__init__(bundle)
        cfg = load_config(custom_args_list=["--algo", "GRU", "--short", "--secs"])
        cfg.device = torch.device("cpu")
        sd = bundle["gru_test_sd"]
        self.model = GRU(cfg, state_dict=sd, input_mean=sd["input_mean"], input_std=sd["input_std"])
        self.model.eval()
        self._curve = None

    def _recompute(self):
        arr = torch.tensor([[dt, r] for dt, _, r in self.history], dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            w, s, d = self.model.forward(arr)
            self._curve = (w[-1, 0].numpy().astype(np.float64),
                           s[-1, 0].numpy().astype(np.float64),
                           d[-1, 0].numpy().astype(np.float64))

    def reset(self, first_rating: int, first_dur_s: float):
        super().reset(first_rating, first_dur_s)
        self._recompute()

    def _after_append(self, dt: float, dur_ms: float, rating: int):
        self._recompute()

    def recall_prob(self, dt: float) -> float:
        w, s, d = self._curve
        return float((1.0 - 1e-7) * np.sum(w * (1.0 + dt / (1e-7 + s)) ** (-d)))

    def recall_probs(self, dts: np.ndarray) -> np.ndarray:
        w, s, d = self._curve
        t = np.asarray(dts, dtype=np.float64)[:, None]
        return (1.0 - 1e-7) * np.sum(w[None, :] * (1.0 + t / (1e-7 + s[None, :])) ** (-d[None, :]), axis=-1)


class LSTMSim(BaseSimulator):
    name = "lstm"

    def __init__(self, bundle: dict):
        super().__init__(bundle)
        cfg = load_config(custom_args_list=["--algo", "LSTM", "--short", "--secs", "--duration"])
        cfg.device = torch.device("cpu")
        sd = bundle["lstm_test_sd"]
        self.model = LSTM(cfg, state_dict=sd, input_mean=sd["input_mean"], input_std=sd["input_std"])
        self.model.eval()
        self._curve = None

    def _recompute(self):
        arr = torch.tensor([[dt, dur, r] for dt, dur, r in self.history], dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            w, s, d = self.model.forward(arr)
            self._curve = (w[-1, 0].numpy().astype(np.float64),
                           s[-1, 0].numpy().astype(np.float64),
                           d[-1, 0].numpy().astype(np.float64))

    def reset(self, first_rating: int, first_dur_s: float):
        super().reset(first_rating, first_dur_s)
        self._recompute()

    def _after_append(self, dt: float, dur_ms: float, rating: int):
        self._recompute()

    def recall_prob(self, dt: float) -> float:
        w, s, d = self._curve
        return float((1.0 - 1e-7) * np.sum(w * (1.0 + dt / (1e-7 + s)) ** (-d)))

    def recall_probs(self, dts: np.ndarray) -> np.ndarray:
        w, s, d = self._curve
        t = np.asarray(dts, dtype=np.float64)[:, None]
        return (1.0 - 1e-7) * np.sum(w[None, :] * (1.0 + t / (1e-7 + s[None, :])) ** (-d[None, :]), axis=-1)


class DASHSim(BaseSimulator):
    name = "dash"

    def __init__(self, bundle: dict):
        super().__init__(bundle)
        w = np.asarray(bundle["dash_test_w"], dtype=np.float64)
        self.weight = w[:8]
        self.bias = float(w[8])

    def recall_prob(self, dt: float) -> float:
        dts = np.array([h[0] for h in self.history], dtype=np.float64)
        passed = np.array([1.0 if h[2] > 1 else 0.0 for h in self.history], dtype=np.float64)
        f = _dash_features_from_history(dts, passed, dt)
        logit = float(np.dot(self.weight, np.log(f + 1.0)) + self.bias)
        return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))


class ACTRSim(BaseSimulator):
    name = "actr"

    def __init__(self, bundle: dict):
        super().__init__(bundle)
        self.w = np.asarray(bundle["actr_test_w"], dtype=np.float64)
        self.times: list[float] = []
        self.m_vals: list[float] = []

    def reset(self, first_rating: int, first_dur_s: float):
        super().reset(first_rating, first_dur_s)
        self.times = [0.0]
        self.m_vals = [-math.inf]

    def _activation_at(self, t_query: float) -> float:
        a, c, _, _, h = self.w
        tot = 0.0
        for t_prev, m_prev in zip(self.times, self.m_vals):
            lag = max(1.0, (t_query - t_prev) * 86400.0 * h)
            decay = c * math.exp(m_prev) + a
            tot += lag ** (-decay)
        return math.log(max(tot, 1e-30))

    def _after_append(self, dt: float, dur_ms: float, rating: int):
        t_new = self.times[-1] + dt
        m_new = self._activation_at(t_new)
        self.times.append(t_new)
        self.m_vals.append(m_new)

    def recall_prob(self, dt: float) -> float:
        _, _, s_noise, tau, _ = self.w
        m = self._activation_at(self.times[-1] + dt)
        x = (tau - m) / s_noise
        return float(1.0 / (1.0 + math.exp(max(-30.0, min(30.0, x)))))


SIM_CLASSES = {
    "fsrs6": FSRS6Sim,
    "gru": GRUSim,
    "lstm": LSTMSim,
    "dash": DASHSim,
    "actr": ACTRSim,
}


def make_simulator(sim_name: str, bundle: dict) -> BaseSimulator:
    return SIM_CLASSES[sim_name](bundle)


def select_eval_users(ckpt_uids, n_users: int = 50, min_uid: int = 101, seed: int = 0) -> list[int]:
    """Deterministically sample `n_users` users with uid >= min_uid that have enough test cards."""
    eligible = [int(u) for u in ckpt_uids if int(u) >= min_uid]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(eligible)
    picked = []
    for uid in perm:
        path = os.path.join(USER_SHARDS, f"{int(uid)}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        te_n = int((d["is_target"] & ~d["is_train"]).sum())
        if te_n >= 500:
            picked.append(int(uid))
            if len(picked) >= n_users:
                break
    return picked


def _fit_worker(args):
    uid, cache_dir, force = args
    torch.set_num_threads(1)
    fit_user_bundle(uid, cache_dir=cache_dir, force=force)
    return uid


def build_simulator_cache(uids: list[int], cache_dir: str = SIM_CACHE, workers: int = 4, force: bool = False):
    todo = [u for u in uids if force or not os.path.exists(os.path.join(cache_dir, f"{u}.pt"))]
    if not todo:
        return
    t0 = time.time()
    print(f"Fitting simulators for {len(todo)}/{len(uids)} users (workers={workers})...", flush=True)
    if workers <= 1:
        for i, u in enumerate(todo, 1):
            fit_user_bundle(u, cache_dir=cache_dir, force=force)
            print(f"  [{i}/{len(todo)}] uid={u} ({time.time() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(_fit_worker, (u, cache_dir, force)) for u in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                u = fut.result()
                if i % 5 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] uid={u} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/u10k-stable-c1/epoch2step593452.pt")
    ap.add_argument("--n-users", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    eval_uids = select_eval_users(ckpt["uids"], n_users=args.n_users)
    build_simulator_cache(eval_uids, workers=args.workers, force=args.force)
    print(f"Ready: {len(eval_uids)} user simulator bundles cached in {SIM_CACHE}/")
