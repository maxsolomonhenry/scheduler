"""Exact expectimax tree search and greedy 1-step schedulers for AIS and FSRS-6.

Both `AISWorldModel` and `FSRSWorldModel` expose the same batched interface:
  - `init_state(rating, dur_s)` -> single initial state after review #1 (day 0)
  - `predict_obs(states, dts)` -> (p_recall, dur_s) for each (state, dt)
  - `predict_recall_grid(states, dts_1d)` -> (N, M) recall probs across a grid of intervals
  - `step_batch(states, dts, durs_s, ratings)` -> next states after observing (dt, dur_s, rating)

`expectimax_plan` implements exact level-batched expectimax matching `expectimax_recursive`
(verified bit-for-bit in unit tests) for:
  - mode: "exam" (terminal recall at day H) or "lifelong" (mean daily recall over days 1..H)
  - cost_mode: "count" (-lam per review) or "duration" (-lam * expected_dur_s per review)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ais import AIS
from simulators import fsrs6_forgetting_curve, fsrs6_step

# Every 5th percentile of Anki review intervals
DEFAULT_ACTIONS = (1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 20, 28, 43, 70, 144, 253, 425)


# ---------------------------------------------------------------------------
# Unified World Models (AIS and FSRS-6)
# ---------------------------------------------------------------------------

class AISWorldModel:
    """Single-user wrapper around a trained AIS checkpoint for exact step-by-step rollouts.

    State is the *raw* per-layer GRU hidden tensor of shape `(N, layers, z)` (before `norm_z`),
    so sequential `step_batch()` calls match full-sequence `model.encode()` exactly.
    """

    def __init__(self, model: AIS, user_idx: int, device: torch.device | str = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.user_idx = int(user_idx)
        self.z_dim = model.gru.hidden_size
        self.layers = 1 + len(getattr(model, "gru_up", []))
        self.u_vec = (
            self.model.user(torch.tensor(self.user_idx, device=self.device)).detach()
            if self.model.d_u
            else None
        )
        self.mean = self.model.mean.detach()
        self.std = self.model.std.detach()

    @classmethod
    def from_checkpoint(cls, ckpt_or_path, uid: int, device: str = "cpu") -> "AISWorldModel":
        ckpt = (
            torch.load(ckpt_or_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt_or_path, str)
            else ckpt_or_path
        )
        a, sd, uids = ckpt["args"], ckpt["model"], ckpt["uids"]
        uid_to_idx = {int(u): i for i, u in enumerate(uids)}
        if int(uid) not in uid_to_idx:
            raise KeyError(f"uid {uid} not found in checkpoint")
        model = AIS(
            sd["mean"], sd["std"], z=a["z"], h=a["h"], n_users=len(uids),
            d_u=a["user_emb"], layers=a.get("layers", 1), ln=a.get("ln", False),
            pre_norm=a.get("pre_norm", False), act=a.get("act", "relu"),
            head_ln=a.get("head_ln", False), gru_init=a.get("gru_init", False),
            u_heads=a.get("user_heads", False),
        )
        model.load_state_dict(sd)
        return cls(model, uid_to_idx[int(uid)], device=device)

    def _state_to_z(self, states: torch.Tensor) -> torch.Tensor:
        # states: (N, layers, z) -> flat (N, layers * z) -> norm_z
        return self.model.norm_z(states.reshape(states.shape[0], -1))

    def _heads_raw(self, z: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        parts = [z, a_norm]
        if self.model.u_heads:
            parts.append(self.u_vec.unsqueeze(0).expand(z.shape[0], -1))
        return self.model.obs(torch.cat(parts, dim=-1))

    @torch.no_grad()
    def init_state(self, rating: int, dur_s: float) -> torch.Tensor:
        h0 = torch.zeros(1, self.layers, self.z_dim, device=self.device)
        return self.step_batch(
            h0,
            np.array([0.0], dtype=np.float32),
            np.array([dur_s], dtype=np.float32),
            np.array([rating], dtype=np.int64),
        )

    @torch.no_grad()
    def step_batch(
        self,
        states: torch.Tensor,
        dts: np.ndarray,
        durs_s: np.ndarray,
        ratings: np.ndarray,
    ) -> torch.Tensor:
        N = states.shape[0]
        dt_t = torch.as_tensor(dts, dtype=torch.float32, device=self.device)
        dur_t = torch.as_tensor(durs_s, dtype=torch.float32, device=self.device).clamp(min=0.0)
        r_t = torch.as_tensor(ratings, dtype=torch.long, device=self.device)

        x = torch.zeros(N, 6, dtype=torch.float32, device=self.device)
        x[:, 0] = (torch.log1p(dt_t) - self.mean[0]) / self.std[0]
        x[:, 1] = (torch.log1p(dur_t) - self.mean[1]) / self.std[1]
        x[torch.arange(N, device=self.device), 2 + (r_t - 1)] = 1.0

        if self.u_vec is not None:
            x = torch.cat([x, self.u_vec.unsqueeze(0).expand(N, -1)], dim=-1)
        if self.model.pre_norm:
            x = self.model.in_proj(x)

        x_seq = x.unsqueeze(1)  # (N, 1, D)
        new_hs = []
        out0, h0 = self.model.gru(x_seq, states[:, 0, :].unsqueeze(0).contiguous())
        new_hs.append(h0.squeeze(0))
        cur = out0
        for k, g in enumerate(getattr(self.model, "gru_up", [])):
            inp = self.model.inter_ln[k](cur) if self.model.pre_norm else cur
            cur, hk = g(inp, states[:, k + 1, :].unsqueeze(0).contiguous())
            new_hs.append(hk.squeeze(0))
        return torch.stack(new_hs, dim=1)  # (N, layers, z)

    @torch.no_grad()
    def predict_obs(self, states: torch.Tensor, dts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self._state_to_z(states)
        dt_t = torch.as_tensor(dts, dtype=torch.float32, device=self.device)
        a_norm = ((torch.log1p(dt_t) - self.mean[0]) / self.std[0]).unsqueeze(-1)
        out = self._heads_raw(z, a_norm)
        p = torch.sigmoid(out[:, 0]).cpu().numpy().astype(np.float64)
        dur_s = torch.expm1((out[:, 1] * self.std[1] + self.mean[1]).clamp(min=0.0, max=6.0)).cpu().numpy().astype(np.float64)
        return p, dur_s

    @torch.no_grad()
    def predict_recall_grid(self, states: torch.Tensor, dts_1d: np.ndarray, chunk: int = 512) -> np.ndarray:
        """Return (N, M) recall probabilities for N states across M intervals (chunked & factored)."""
        N = states.shape[0]
        if N > chunk:
            return np.concatenate(
                [self.predict_recall_grid(states[i:i + chunk], dts_1d, chunk=chunk) for i in range(0, N, chunk)],
                axis=0,
            )
        z = self._state_to_z(states)  # (N, zs)
        dt_t = torch.as_tensor(dts_1d, dtype=torch.float32, device=self.device)
        a_norm = (torch.log1p(dt_t) - self.mean[0]) / self.std[0]  # (M,)

        obs = self.model.obs
        lin0 = obs[0]  # Linear(zs + 1 (+ d_u), h)
        zs = z.shape[-1]
        # Compute z (+ u) projection once per state, add scalar action column across M grid points
        W = lin0.weight  # (h, in_dim)
        base = F.linear(z, W[:, :zs], lin0.bias)  # (N, h)
        if self.model.u_heads:
            base = base + F.linear(self.u_vec, W[:, zs + 1:])  # (N, h)
        h = base.unsqueeze(1) + a_norm.view(1, -1, 1) * W[:, zs].view(1, 1, -1)  # (N, M, h)

        # Apply remaining obs layers (LayerNorm/act) and recall-only row of final Linear
        for layer in obs[1:-1]:
            h = layer(h)
        lin_out = obs[-1]
        logits = F.linear(h, lin_out.weight[0:1], lin_out.bias[0:1]).squeeze(-1)  # (N, M)
        return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


class FSRSWorldModel:
    """Single-user FSRS-6 world model (fitted strictly on the user's 80% train split).

    State is a float64 NumPy array of shape `(N, 2)` holding `(stability, difficulty)`.
    """

    def __init__(self, w: list[float], pass_dur_s: float = 6.0, fail_dur_s: float = 12.0):
        self.w = [float(x) for x in w]
        self.decay = -self.w[20]
        self.factor = math.exp(min(math.log(0.9) / self.decay, 60.0)) - 1.0
        self.pass_dur_s = float(pass_dur_s)
        self.fail_dur_s = float(fail_dur_s)

    def init_state(self, rating: int, dur_s: float = 0.0) -> np.ndarray:
        s, d = fsrs6_step(self.w, None, 0.0, rating)
        return np.array([[s, d]], dtype=np.float64)

    def step_batch(
        self,
        states: np.ndarray,
        dts: np.ndarray,
        durs_s: np.ndarray,
        ratings: np.ndarray,
    ) -> np.ndarray:
        # Vectorized FSRS-6 transition (exact match to fsrs6_step)
        old_s = states[:, 0]
        old_d = states[:, 1]
        dt = np.asarray(dts, dtype=np.float64)
        r_int = np.asarray(ratings, dtype=np.int64)
        w = self.w

        r = (1.0 + self.factor * dt / old_s) ** self.decay
        short = dt < 1.0
        succ = r_int > 1

        # Short-term
        sinc = np.exp(w[17] * (r_int - 3.0 + w[18])) * (old_s ** (-w[19]))
        sinc = np.where(r_int >= 2, np.maximum(1.0, sinc), sinc)
        s_short = old_s * sinc

        # Success
        hard_pen = np.where(r_int == 2, w[15], 1.0)
        easy_bon = np.where(r_int == 4, w[16], 1.0)
        s_succ = old_s * (
            1.0
            + math.exp(w[8])
            * (11.0 - old_d)
            * (old_s ** (-w[9]))
            * (np.exp((1.0 - r) * w[10]) - 1.0)
            * hard_pen
            * easy_bon
        )

        # Failure
        s_fail_cand = (
            w[11]
            * (old_d ** (-w[12]))
            * (((old_s + 1.0) ** w[13]) - 1.0)
            * np.exp((1.0 - r) * w[14])
        )
        s_fail = np.minimum(s_fail_cand, old_s / math.exp(w[17] * w[18]))

        new_s = np.where(short, s_short, np.where(succ, s_succ, s_fail))
        new_s = np.clip(new_s, 0.001, 36500.0)

        delta_d = -w[6] * (r_int - 3.0)
        new_d = old_d + delta_d * (10.0 - old_d) / 9.0
        d4 = w[4] - math.exp(w[5] * 3.0) + 1.0
        new_d = np.clip(w[7] * d4 + (1.0 - w[7]) * new_d, 1.0, 10.0)
        return np.stack([new_s, new_d], axis=1)

    def predict_obs(self, states: np.ndarray, dts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = states[:, 0]
        dt = np.asarray(dts, dtype=np.float64)
        p = (1.0 + self.factor * dt / s) ** self.decay
        dur_s = p * self.pass_dur_s + (1.0 - p) * self.fail_dur_s
        return p, dur_s

    def predict_recall_grid(self, states: np.ndarray, dts_1d: np.ndarray) -> np.ndarray:
        s = states[:, 0:1]  # (N, 1)
        t = np.asarray(dts_1d, dtype=np.float64)[None, :]  # (1, M)
        return (1.0 + self.factor * t / s) ** self.decay


# ---------------------------------------------------------------------------
# Helpers for slicing / concatenating either Tensor or ndarray states
# ---------------------------------------------------------------------------

def _index_states(states, idx):
    return states[idx]


def _concat_states(a, b):
    if torch.is_tensor(a):
        return torch.cat([a, b], dim=0)
    return np.concatenate([a, b], axis=0)


# ---------------------------------------------------------------------------
# Greedy 1-step scheduler (Desired Retention threshold R*)
# ---------------------------------------------------------------------------

def greedy_plan(
    model,
    state,
    t: int,
    H: int,
    target_r: float,
    actions: tuple[int, ...] = DEFAULT_ACTIONS,
) -> Optional[int]:
    """Pick the largest interval `a` before recall first drops below `target_r` (None = stop until H)."""
    rem = H - t
    if rem <= 1:
        return None
    # Check daily grid 1..rem so a non-monotonic tail never fools greedy
    grid = np.arange(1, rem + 1, dtype=np.float64)
    probs = model.predict_recall_grid(state, grid)[0]  # (rem,)
    below = np.nonzero(probs < target_r)[0]
    if len(below) == 0:
        return None  # stays >= target_r through day H
    # Last day index (1-indexed) still >= target_r; at least 1 day
    max_ok = max(1, int(below[0]))
    valid_a = [a for a in actions if a < rem]
    if not valid_a:
        return None
    # Largest candidate action <= max_ok (or smallest available action if even 1d is below target_r)
    ok_a = [a for a in valid_a if a <= max_ok]
    return ok_a[-1] if ok_a else valid_a[0]


# ---------------------------------------------------------------------------
# Exact Expectimax Tree Search (recursive reference + fast level-batched)
# ---------------------------------------------------------------------------

def _leaf_value(model, states, rem_days: np.ndarray, H: int, mode: str) -> np.ndarray:
    """Compute stop/leaf value for N states with remaining days `rem_days` (all >= 1)."""
    if mode == "exam":
        p, _ = model.predict_obs(states, rem_days)
        return p
    # mode == "lifelong": (1 / H) * sum_{d=1..rem} P(recall | state, d)
    # Sort by rem_days and evaluate in L2-friendly chunks so short-rem leaves don't pay max_rem cost.
    rem_int = rem_days.astype(np.int64)
    N = len(rem_int)
    if N <= 64 or int(rem_int.min()) == int(rem_int.max()):
        max_rem = int(rem_int.max())
        grid = np.arange(1, max_rem + 1, dtype=np.float64)
        probs = model.predict_recall_grid(states, grid)  # (N, max_rem)
        csum = np.cumsum(probs, axis=1)
        return csum[np.arange(N), rem_int - 1] / float(H)

    order = np.argsort(rem_int)
    s_ord = _index_states(states, order)
    rem_ord = rem_int[order]
    out = np.empty(N, dtype=np.float64)
    i = 0
    while i < N:
        step = max(32, 4096 // max(1, int(rem_ord[i])))
        j = min(N, i + step)
        m = int(rem_ord[j - 1])
        grid = np.arange(1, m + 1, dtype=np.float64)
        probs = model.predict_recall_grid(s_ord[i:j], grid)
        csum = np.cumsum(probs, axis=1)
        out[order[i:j]] = csum[np.arange(j - i), rem_ord[i:j] - 1] / float(H)
        i = j
    return out


def expectimax_recursive(
    model,
    state,
    t: int,
    H: int,
    depth: int,
    lam: float,
    mode: str = "exam",
    cost_mode: str = "count",
    actions: tuple[int, ...] = DEFAULT_ACTIONS,
) -> tuple[Optional[int], float]:
    """Textbook recursive exact expectimax (reference implementation for clarity & unit tests)."""
    rem = H - t
    stop_val = float(_leaf_value(model, state, np.array([rem], dtype=np.float64), H, mode)[0])
    if depth == 0 or rem <= 1:
        return None, stop_val

    best_a: Optional[int] = None
    best_v = stop_val
    valid_a = [a for a in actions if t + a < H]
    if not valid_a:
        return None, stop_val

    # Precompute lifelong waiting rewards if needed
    edge_wait = None
    if mode == "lifelong":
        grid = np.arange(1, max(valid_a) + 1, dtype=np.float64)
        csum = np.cumsum(model.predict_recall_grid(state, grid)[0])
        edge_wait = {a: float(csum[a - 1]) / float(H) for a in valid_a}

    for a in valid_a:
        p_arr, dur_arr = model.predict_obs(state, np.array([a], dtype=np.float64))
        p, dur = float(p_arr[0]), float(dur_arr[0])
        step_cost = dur if cost_mode == "duration" else 1.0
        wait_r = edge_wait[a] if edge_wait is not None else 0.0

        s_pass = model.step_batch(state, np.array([a]), np.array([dur]), np.array([3]))
        s_fail = model.step_batch(state, np.array([a]), np.array([dur]), np.array([1]))
        _, v_pass = expectimax_recursive(model, s_pass, t + a, H, depth - 1, lam, mode, cost_mode, actions)
        _, v_fail = expectimax_recursive(model, s_fail, t + a, H, depth - 1, lam, mode, cost_mode, actions)

        q = wait_r - lam * step_cost + p * v_pass + (1.0 - p) * v_fail
        if q > best_v:
            best_v = q
            best_a = a
    return best_a, best_v


def expectimax_plan(
    model,
    state,
    t: int,
    H: int,
    depth: int,
    lam: float,
    mode: str = "exam",
    cost_mode: str = "count",
    actions: tuple[int, ...] = DEFAULT_ACTIONS,
) -> tuple[Optional[int], float]:
    """Exact expectimax tree search, batched level-by-level for fast execution.

    Mathematically identical to `expectimax_recursive` (verified in unit tests).
    Returns `(best_action, best_value)` where `best_action is None` means "stop until day H".
    """
    rem0 = H - t
    if depth == 0 or rem0 <= 1:
        val = float(_leaf_value(model, state, np.array([rem0], dtype=np.float64), H, mode)[0])
        return None, val

    # Forward expansion ply by ply: each level stores arrays describing its nodes & edges
    levels = []
    cur_states = state  # (N_d, ...)
    cur_ts = np.array([t], dtype=np.int64)  # (N_d,)
    actions_arr = np.array(actions, dtype=np.int64)

    for d in range(depth):
        N = len(cur_ts)
        rem = H - cur_ts  # (N,)
        if mode == "lifelong":
            max_rem = int(rem.max())
            grid = np.arange(1, max_rem + 1, dtype=np.float64)
            csum = np.cumsum(model.predict_recall_grid(cur_states, grid), axis=1) / float(H)
            stop_vals = csum[np.arange(N), rem - 1]
        else:
            csum = None
            stop_vals = _leaf_value(model, cur_states, rem.astype(np.float64), H, mode)  # (N,)

        # Find all valid (node_idx, action) edges with cur_ts[node] + a < H
        # Mask shape (N, A)
        valid_mask = (cur_ts[:, None] + actions_arr[None, :]) < H
        node_idx, act_idx = np.nonzero(valid_mask)
        if len(node_idx) == 0:
            levels.append({"N": N, "stop_vals": stop_vals, "node_idx": node_idx})
            cur_states = None
            break

        edge_a = actions_arr[act_idx]  # (E,)
        edge_states = _index_states(cur_states, node_idx)
        edge_p, edge_dur = model.predict_obs(edge_states, edge_a.astype(np.float64))  # (E,), (E,)
        edge_wait = csum[node_idx, edge_a - 1] if csum is not None else np.zeros(len(node_idx), dtype=np.float64)

        edge_cost = edge_dur if cost_mode == "duration" else np.ones(len(node_idx), dtype=np.float64)

        # Build 2*E child states (pass = Good (3), fail = Again (1)) in one batched step_batch call
        E = len(node_idx)
        both_states = _concat_states(edge_states, edge_states)
        both_a = np.concatenate([edge_a, edge_a]).astype(np.float64)
        both_dur = np.concatenate([edge_dur, edge_dur])
        both_r = np.concatenate([np.full(E, 3, dtype=np.int64), np.full(E, 1, dtype=np.int64)])
        next_states = model.step_batch(both_states, both_a, both_dur, both_r)
        next_ts = np.concatenate([cur_ts[node_idx] + edge_a, cur_ts[node_idx] + edge_a])

        levels.append({
            "N": N,
            "stop_vals": stop_vals,
            "node_idx": node_idx,
            "edge_a": edge_a,
            "edge_p": edge_p,
            "edge_wait": edge_wait,
            "edge_cost": edge_cost,
        })
        cur_states = next_states
        cur_ts = next_ts

    # Evaluate final depth leaves
    if cur_states is not None:
        child_vals = _leaf_value(model, cur_states, (H - cur_ts).astype(np.float64), H, mode)
    else:
        child_vals = None

    # Backward exact expectimax backup from deepest ply back to root
    best_root_a: Optional[int] = None
    best_root_v = 0.0
    for d in range(len(levels) - 1, -1, -1):
        lv = levels[d]
        vals = lv["stop_vals"].copy()
        node_idx = lv["node_idx"]
        if len(node_idx) > 0:
            E = len(node_idx)
            v_pass = child_vals[:E]
            v_fail = child_vals[E:]
            q = lv["edge_wait"] - lam * lv["edge_cost"] + lv["edge_p"] * v_pass + (1.0 - lv["edge_p"]) * v_fail
            if d == 0:
                # Root has N=1; pick argmax action vs stop
                best_idx = int(np.argmax(q))
                if q[best_idx] > vals[0]:
                    best_root_a = int(lv["edge_a"][best_idx])
                    best_root_v = float(q[best_idx])
                else:
                    best_root_a = None
                    best_root_v = float(vals[0])
            else:
                np.maximum.at(vals, node_idx, q)
        elif d == 0:
            best_root_a = None
            best_root_v = float(vals[0])
        child_vals = vals

    return best_root_a, best_root_v
