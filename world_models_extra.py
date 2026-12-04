"""Batched world models (80%-train fitted) for GRU, LSTM, DASH, and ACT-R.

All four expose the exact same batched interface as `AISWorldModel` and `FSRSWorldModel`
in `planner.py` (`init_state`, `step_batch`, `predict_obs`, `predict_recall_grid`),
so they plug directly into `greedy_plan` and `expectimax_plan`.

Because none of these models output review duration, `predict_obs` uses the same
2-constant per-user expected duration heuristic (`p * train_pass_dur_s + (1 - p) * train_fail_dur_s`)
as `FSRSWorldModel`.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn.functional as F

from simulators import (
    USER_SHARDS,
    _DASH_WINDOWS,
    _fit_actr,
    _fit_dash,
    _fit_gru,
    _fit_lstm,
    _split_sequences,
    load_config,
    GRU,
    LSTM,
)

TRAIN_WM_CACHE = "data/cache/world_models_train"


# ---------------------------------------------------------------------------
# Leak-free 80%-train fitting & caching for extra world models
# ---------------------------------------------------------------------------

def fit_train_world_models(uid: int, cache_dir: str = TRAIN_WM_CACHE, force: bool = False) -> dict:
    """Fit GRU, LSTM, DASH, ACT-R strictly on user `uid`'s 80% train split and cache."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{uid}.pt")
    if os.path.exists(path) and not force:
        return torch.load(path, map_location="cpu", weights_only=False)

    d = np.load(os.path.join(USER_SHARDS, f"{uid}.npz"))
    train_seqs = _split_sequences(d, use_train=True, max_cards=4000)
    bundle = {
        "uid": int(uid),
        "gru_train_sd": _fit_gru(train_seqs),
        "lstm_train_sd": _fit_lstm(train_seqs),
        "dash_train_w": _fit_dash(train_seqs),
        "actr_train_w": _fit_actr(train_seqs),
    }
    tmp = path + ".tmp"
    torch.save(bundle, tmp)
    os.replace(tmp, path)
    return bundle


def _fit_train_worker(args):
    uid, cache_dir, force = args
    torch.set_num_threads(1)
    fit_train_world_models(uid, cache_dir=cache_dir, force=force)
    return uid


def build_train_wm_cache(uids: list[int], cache_dir: str = TRAIN_WM_CACHE, workers: int = 8, force: bool = False):
    todo = [u for u in uids if force or not os.path.exists(os.path.join(cache_dir, f"{u}.pt"))]
    if not todo:
        return
    t0 = time.time()
    print(f"Fitting 80%-train world models (GRU, LSTM, DASH, ACT-R) for {len(todo)}/{len(uids)} users (workers={workers})...", flush=True)
    if workers <= 1:
        for i, u in enumerate(todo, 1):
            fit_train_world_models(u, cache_dir=cache_dir, force=force)
            if i % 5 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] uid={u} ({time.time() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(_fit_train_worker, (u, cache_dir, force)) for u in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                u = fut.result()
                if i % 5 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] uid={u} ({time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Batched World Models
# ---------------------------------------------------------------------------

class GRUWorldModel:
    """Single-step batched wrapper for srs-benchmark `GRU-short-secs`.

    State is a float32 tensor of shape `(N, 13)`: `[h(7), w(2), s(2), d(2)]`.
    """

    def __init__(self, state_dict: dict, pass_dur_s: float = 6.0, fail_dur_s: float = 12.0):
        cfg = load_config(custom_args_list=["--algo", "GRU", "--short", "--secs"])
        cfg.device = torch.device("cpu")
        self.model = GRU(cfg, state_dict=state_dict, input_mean=state_dict["input_mean"], input_std=state_dict["input_std"])
        self.model.eval()
        self.pass_dur_s = float(pass_dur_s)
        self.fail_dur_s = float(fail_dur_s)

        # Unpack sequential modules for exact single-step recurrent execution
        p = self.model.process
        self.pre = p[:3]            # Linear(5->7) -> SiLU -> LN
        self.gru = p[3].module      # nn.GRU(7, 7, 1)
        self.post = p[4:]           # LN -> Linear(7->7) -> SiLU -> LN
        self.h_dim = self.model.n_hidden  # 7
        self.c_dim = self.model.n_curves  # 2

    @torch.no_grad()
    def init_state(self, rating: int, dur_s: float = 0.0) -> torch.Tensor:
        h0 = torch.zeros(1, self.h_dim + 3 * self.c_dim, dtype=torch.float32)
        return self.step_batch(h0, np.array([0.0]), np.array([dur_s]), np.array([rating]))

    @torch.no_grad()
    def step_batch(self, states: torch.Tensor, dts: np.ndarray, durs_s: np.ndarray, ratings: np.ndarray) -> torch.Tensor:
        N = states.shape[0]
        dt_t = torch.as_tensor(dts, dtype=torch.float32).unsqueeze(-1)
        x_delay = torch.log(1e-5 + dt_t)
        x_main = (x_delay - self.model.input_mean) / self.model.input_std
        r_t = torch.as_tensor(ratings, dtype=torch.long).clamp(min=1, max=4)
        x_rat = F.one_hot(r_t - 1, num_classes=4).float()
        x = torch.cat([x_main, x_rat], dim=-1)  # (N, 5)

        h_in = self.pre(x).unsqueeze(0)  # (1, N, 7)
        h_prev = states[:, :self.h_dim].unsqueeze(0).contiguous()  # (1, N, 7)
        out, h_new = self.gru(h_in, h_prev)
        feat = self.post(out.squeeze(0))  # (N, 7)

        w = F.softmax(self.model.w_fc(feat), dim=-1)
        s = torch.exp(torch.clamp(self.model.s_fc(feat), min=-25.0, max=25.0))
        d = torch.exp(torch.clamp(self.model.d_fc(feat), min=-25.0, max=25.0))
        return torch.cat([h_new.squeeze(0), w, s, d], dim=-1)  # (N, 13)

    def _unpack_wsd(self, states: torch.Tensor):
        arr = states[:, self.h_dim:].numpy().astype(np.float64)
        c = self.c_dim
        return arr[:, :c], arr[:, c:2 * c], arr[:, 2 * c:3 * c]

    def predict_obs(self, states: torch.Tensor, dts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, s, d = self._unpack_wsd(states)
        t = np.asarray(dts, dtype=np.float64)[:, None]
        p = (1.0 - 1e-7) * np.sum(w * (1.0 + t / (1e-7 + s)) ** (-d), axis=-1)
        dur_s = p * self.pass_dur_s + (1.0 - p) * self.fail_dur_s
        return p, dur_s

    def predict_recall_grid(self, states: torch.Tensor, dts_1d: np.ndarray) -> np.ndarray:
        w, s, d = self._unpack_wsd(states)  # (N, C)
        t = np.asarray(dts_1d, dtype=np.float64)[None, :, None]  # (1, M, 1)
        return (1.0 - 1e-7) * np.sum(
            w[:, None, :] * (1.0 + t / (1e-7 + s[:, None, :])) ** (-d[:, None, :]),
            axis=-1,
        )


class LSTMWorldModel:
    """Single-step batched wrapper for srs-benchmark `LSTM-short-secs-duration`.

    State is a float32 tensor of shape `(N, 89)`:
    `[h1(20), c1(20), h2(20), c2(20), w(3), s(3), d(3)]`.
    """

    def __init__(self, state_dict: dict, pass_dur_s: float = 6.0, fail_dur_s: float = 12.0):
        cfg = load_config(custom_args_list=["--algo", "LSTM", "--short", "--secs", "--duration"])
        cfg.device = torch.device("cpu")
        self.model = LSTM(cfg, state_dict=state_dict, input_mean=state_dict["input_mean"], input_std=state_dict["input_std"])
        self.model.eval()
        self.pass_dur_s = float(pass_dur_s)
        self.fail_dur_s = float(fail_dur_s)

        p = self.model.process
        self.pre = p[:5]                   # Linear -> SiLU -> LN -> Linear -> SiLU
        self.ln1 = p[5].module[0]          # LayerNorm before LSTM1
        self.lstm1 = p[5].module[1].module # nn.LSTM(20, 20, 1)
        self.ln2 = p[6].module[0]          # LayerNorm before LSTM2
        self.lstm2 = p[6].module[1].module # nn.LSTM(20, 20, 1)
        self.post = p[7:]                  # ResBlock(MLP) -> LN -> Linear -> SiLU
        self.h_dim = self.model.n_hidden   # 20
        self.c_dim = self.model.n_curves   # 3

    @torch.no_grad()
    def init_state(self, rating: int, dur_s: float = 0.0) -> torch.Tensor:
        h0 = torch.zeros(1, 4 * self.h_dim + 3 * self.c_dim, dtype=torch.float32)
        return self.step_batch(h0, np.array([0.0]), np.array([dur_s]), np.array([rating]))

    @torch.no_grad()
    def step_batch(self, states: torch.Tensor, dts: np.ndarray, durs_s: np.ndarray, ratings: np.ndarray) -> torch.Tensor:
        H = self.h_dim
        dt_t = torch.as_tensor(dts, dtype=torch.float32).unsqueeze(-1)
        dur_ms = torch.as_tensor(durs_s, dtype=torch.float32).unsqueeze(-1) * 1000.0
        x_delay = torch.log(1e-5 + dt_t)
        x_dur = torch.log(torch.clamp(dur_ms, min=100.0, max=60000.0))
        x_main = (torch.cat([x_delay, x_dur], dim=-1) - self.model.input_mean) / self.model.input_std
        r_t = torch.as_tensor(ratings, dtype=torch.long).clamp(min=1, max=4)
        x_rat = F.one_hot(r_t - 1, num_classes=4).float()
        x = torch.cat([x_main, x_rat], dim=-1)  # (N, 6)

        cur = self.pre(x)  # (N, 20)

        h1_p = states[:, 0:H].unsqueeze(0).contiguous()
        c1_p = states[:, H:2 * H].unsqueeze(0).contiguous()
        out1, (h1_n, c1_n) = self.lstm1(self.ln1(cur).unsqueeze(0), (h1_p, c1_p))
        cur = cur + out1.squeeze(0)

        h2_p = states[:, 2 * H:3 * H].unsqueeze(0).contiguous()
        c2_p = states[:, 3 * H:4 * H].unsqueeze(0).contiguous()
        out2, (h2_n, c2_n) = self.lstm2(self.ln2(cur).unsqueeze(0), (h2_p, c2_p))
        cur = cur + out2.squeeze(0)

        feat = self.post(cur)  # (N, 20)
        w = F.softmax(self.model.w_fc(feat), dim=-1)
        s = torch.exp(torch.clamp(self.model.s_fc(feat), min=-25.0, max=25.0))
        d = torch.exp(torch.clamp(self.model.d_fc(feat), min=-25.0, max=25.0))
        return torch.cat([h1_n.squeeze(0), c1_n.squeeze(0), h2_n.squeeze(0), c2_n.squeeze(0), w, s, d], dim=-1)

    def _unpack_wsd(self, states: torch.Tensor):
        arr = states[:, 4 * self.h_dim:].numpy().astype(np.float64)
        c = self.c_dim
        return arr[:, :c], arr[:, c:2 * c], arr[:, 2 * c:3 * c]

    def predict_obs(self, states: torch.Tensor, dts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, s, d = self._unpack_wsd(states)
        t = np.asarray(dts, dtype=np.float64)[:, None]
        p = (1.0 - 1e-7) * np.sum(w * (1.0 + t / (1e-7 + s)) ** (-d), axis=-1)
        dur_s = p * self.pass_dur_s + (1.0 - p) * self.fail_dur_s
        return p, dur_s

    def predict_recall_grid(self, states: torch.Tensor, dts_1d: np.ndarray) -> np.ndarray:
        w, s, d = self._unpack_wsd(states)
        t = np.asarray(dts_1d, dtype=np.float64)[None, :, None]
        return (1.0 - 1e-7) * np.sum(
            w[:, None, :] * (1.0 + t / (1e-7 + s[:, None, :])) ** (-d[:, None, :]),
            axis=-1,
        )


class DASHWorldModel:
    """Vectorized batched wrapper for srs-benchmark `DASH`.

    State is a float64 NumPy array of shape `(N, L, 2)` holding `(cum_t_days, passed)`
    for each review in the card's history so far (all nodes in a ply share length `L`).
    """

    def __init__(self, w: list[float], pass_dur_s: float = 6.0, fail_dur_s: float = 12.0):
        arr = np.asarray(w, dtype=np.float64)
        self.weight = arr[:8]
        self.bias = float(arr[8])
        self.pass_dur_s = float(pass_dur_s)
        self.fail_dur_s = float(fail_dur_s)

    def init_state(self, rating: int, dur_s: float = 0.0) -> np.ndarray:
        passed = 1.0 if int(rating) > 1 else 0.0
        return np.array([[[0.0, passed]]], dtype=np.float64)

    def step_batch(self, states: np.ndarray, dts: np.ndarray, durs_s: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        last_t = states[:, -1, 0]
        new_t = last_t + np.asarray(dts, dtype=np.float64)
        new_p = (np.asarray(ratings) > 1).astype(np.float64)
        new_ev = np.stack([new_t, new_p], axis=1)[:, None, :]  # (N, 1, 2)
        return np.concatenate([states, new_ev], axis=1)

    def predict_obs(self, states: np.ndarray, dts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t_hist = states[:, :, 0]        # (N, L)
        p_hist = states[:, :, 1]        # (N, L)
        t_query = t_hist[:, -1] + np.asarray(dts, dtype=np.float64)  # (N,)
        ages = t_query[:, None] - t_hist  # (N, L)
        valid = ages[:, :, None] <= _DASH_WINDOWS[None, None, :]     # (N, L, 4)
        c_all = valid.sum(axis=1)                                     # (N, 4)
        c_pass = (valid * p_hist[:, :, None]).sum(axis=1)             # (N, 4)
        feats = np.empty((len(states), 8), dtype=np.float64)
        feats[:, 0::2] = c_all
        feats[:, 1::2] = c_pass
        logits = np.clip(np.log(feats + 1.0) @ self.weight + self.bias, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        dur_s = p * self.pass_dur_s + (1.0 - p) * self.fail_dur_s
        return p, dur_s

    def predict_recall_grid(self, states: np.ndarray, dts_1d: np.ndarray) -> np.ndarray:
        N = len(states)
        M = len(dts_1d)
        t_hist = states[:, :, 0]  # (N, L)
        p_hist = states[:, :, 1]  # (N, L)
        out = np.empty((N, M), dtype=np.float64)
        for j, dt in enumerate(dts_1d):
            t_query = t_hist[:, -1] + float(dt)
            ages = t_query[:, None] - t_hist
            valid = ages[:, :, None] <= _DASH_WINDOWS[None, None, :]
            feats = np.empty((N, 8), dtype=np.float64)
            feats[:, 0::2] = valid.sum(axis=1)
            feats[:, 1::2] = (valid * p_hist[:, :, None]).sum(axis=1)
            logits = np.clip(np.log(feats + 1.0) @ self.weight + self.bias, -30.0, 30.0)
            out[:, j] = 1.0 / (1.0 + np.exp(-logits))
        return out


class ACTRWorldModel:
    """Vectorized batched wrapper for srs-benchmark `ACT-R`.

    State is a float64 NumPy array of shape `(N, L, 2)` holding `(t_days, m_activation)`
    for each review in the card's history so far.
    """

    def __init__(self, w: list[float], pass_dur_s: float = 6.0, fail_dur_s: float = 12.0):
        self.a, self.c, self.s_noise, self.tau, self.h = [float(x) for x in w]
        self.pass_dur_s = float(pass_dur_s)
        self.fail_dur_s = float(fail_dur_s)

    def init_state(self, rating: int, dur_s: float = 0.0) -> np.ndarray:
        return np.array([[[0.0, -math.inf]]], dtype=np.float64)

    def _activation(self, states: np.ndarray, t_query: np.ndarray) -> np.ndarray:
        t_prev = states[:, :, 0]  # (N, L)
        m_prev = states[:, :, 1]  # (N, L)
        lags = np.maximum(1.0, (t_query[:, None] - t_prev) * 86400.0 * self.h)
        decays = self.c * np.exp(m_prev) + self.a
        tot = np.sum(lags ** (-decays), axis=1)
        return np.log(np.maximum(tot, 1e-30))

    def step_batch(self, states: np.ndarray, dts: np.ndarray, durs_s: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        t_new = states[:, -1, 0] + np.asarray(dts, dtype=np.float64)
        m_new = self._activation(states, t_new)
        new_ev = np.stack([t_new, m_new], axis=1)[:, None, :]
        return np.concatenate([states, new_ev], axis=1)

    def predict_obs(self, states: np.ndarray, dts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t_query = states[:, -1, 0] + np.asarray(dts, dtype=np.float64)
        m = self._activation(states, t_query)
        x = np.clip((self.tau - m) / self.s_noise, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(x))
        dur_s = p * self.pass_dur_s + (1.0 - p) * self.fail_dur_s
        return p, dur_s

    def predict_recall_grid(self, states: np.ndarray, dts_1d: np.ndarray) -> np.ndarray:
        N = len(states)
        M = len(dts_1d)
        t_prev = states[:, :, 0]  # (N, L)
        m_prev = states[:, :, 1]  # (N, L)
        decays = self.c * np.exp(m_prev) + self.a  # (N, L)
        last_t = t_prev[:, -1]
        out = np.empty((N, M), dtype=np.float64)
        for j, dt in enumerate(dts_1d):
            t_q = last_t + float(dt)
            lags = np.maximum(1.0, (t_q[:, None] - t_prev) * 86400.0 * self.h)
            m = np.log(np.maximum(np.sum(lags ** (-decays), axis=1), 1e-30))
            x = np.clip((self.tau - m) / self.s_noise, -30.0, 30.0)
            out[:, j] = 1.0 / (1.0 + np.exp(x))
        return out
