"""Generate apples-to-apples comparison tables (Markdown + NeurIPS LaTeX) from planning JSONs.

Merges one or more eval_planning.py JSON files and computes:
  1. Interpolated retention at matched study budgets (seconds for duration cost, reviews for count cost)
  2. Normalized Area Under Pareto Curve (AUPC) over the common overlapping cost range
  3. Study time (s) needed to reach a target retention (e.g. 90%)
  4. Depth = 2 vs Depth = 3 comparison across H = 30 and H = 60

Usage:
    .venv/bin/python summarize_planning.py \
        results/planning_uheads_d2.json \
        results/planning_uheads_d3_exam.json \
        results/planning_uheads_d3_lifelong.json
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np


SIM_ORDER = ["actr", "dash", "gru", "lstm", "fsrs6"]
SIM_LABELS = {"actr": "ACT-R", "dash": "DASH", "gru": "GRU", "lstm": "LSTM", "fsrs6": "FSRS-6"}
SCHED_ORDER = ["fsrs_greedy", "ais_greedy", "fsrs_planner", "ais_planner"]
SCHED_LABELS = {
    "fsrs_greedy": "FSRS-6 (greedy)",
    "ais_greedy": "AIS (greedy)",
    "fsrs_planner": "FSRS-6 (tree)",
    "ais_planner": "AIS (tree)",
}


def load_merged_records(paths: list[str]) -> list[dict]:
    """Merge records across multiple JSON outputs, deduplicating identical keys."""
    by_key = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            data = json.load(f)
        for r in data["records"]:
            k = (r["sim"], r["H"], r["depth"], r["mode"], r["cost_mode"], r["scheduler"], r["param"])
            by_key[k] = r
    return list(by_key.values())


def get_curve(recs: list[dict], sim: str, H: int, depth: int, mode: str, cost_mode: str, sched: str):
    """Return sorted (xs, ys) Pareto-ordered curve points for one (sim, H, depth, mode, cost_mode, sched)."""
    x_key = "reviews" if cost_mode == "count" else "time_s"
    y_key = "exam_retention" if mode == "exam" else "lifelong_retention"
    if sched.endswith("greedy"):
        pts = [r for r in recs if r["sim"] == sim and r["H"] == H and r["scheduler"] == sched]
    else:
        pts = [
            r for r in recs
            if r["sim"] == sim and r["H"] == H and r["depth"] == depth
            and r["mode"] == mode and r["cost_mode"] == cost_mode and r["scheduler"] == sched
        ]
    if not pts:
        return np.array([]), np.array([])
    pts.sort(key=lambda r: r[x_key])
    xs = np.array([r[x_key] for r in pts], dtype=np.float64)
    ys = np.array([r[y_key] for r in pts], dtype=np.float64)
    # Build upper monotone envelope so non-dominated frontier is cleanly interpolated
    env_x, env_y = [], []
    best_y = -1e9
    for x, y in zip(xs, ys):
        if y >= best_y:
            if env_x and abs(x - env_x[-1]) < 1e-9:
                env_y[-1] = y
            else:
                env_x.append(x)
                env_y.append(y)
            best_y = y
    return np.array(env_x), np.array(env_y)


def interp_at_budget(xs: np.ndarray, ys: np.ndarray, budget: float) -> float:
    """Linearly interpolate retention at `budget` (returns NaN if outside curve range)."""
    if len(xs) < 2 or budget < xs[0] - 1e-9 or budget > xs[-1] + 1e-9:
        return float("nan")
    return float(np.interp(budget, xs, ys))


def cost_for_target(xs: np.ndarray, ys: np.ndarray, target: float) -> float:
    """Minimum cost x needed to reach `target` retention (NaN if curve never reaches target)."""
    if len(xs) < 2 or ys[-1] < target:
        return float("nan")
    if ys[0] >= target:
        return float(xs[0])
    return float(np.interp(target, ys, xs))


def common_aupc(curves: dict[str, tuple[np.ndarray, np.ndarray]], x_cap: float | None = None) -> dict[str, float]:
    """Mean retention over the overlapping cost interval [x_lo, x_hi] shared by all schedulers."""
    valid = {k: v for k, v in curves.items() if len(v[0]) >= 2}
    if not valid:
        return {}
    x_lo = max(v[0][0] for v in valid.values())
    x_hi = min(v[0][-1] for v in valid.values())
    if x_cap is not None:
        x_hi = min(x_hi, x_cap)
    if x_hi <= x_lo:
        return {k: float("nan") for k in valid}
    grid = np.linspace(x_lo, x_hi, 400)
    return {k: float(np.trapezoid(np.interp(grid, xs, ys), grid) / (x_hi - x_lo)) for k, (xs, ys) in valid.items()}


def fmt_pct(v: float) -> str:
    return "—" if np.isnan(v) else f"{100.0 * v:.1f}%"


def fmt_sec(v: float) -> str:
    return "—" if np.isnan(v) else f"{v:.1f}s"


def print_matched_budget_table(recs, H: int, depth: int, mode: str, cost_mode: str, budget: float):
    unit = "revs" if cost_mode == "count" else "s"
    print(f"\n### H={H}d | depth={depth} | {mode} | {cost_mode} cost | matched budget = {budget:g} {unit}")
    header = "| Scheduler | " + " | ".join(SIM_LABELS[s] for s in SIM_ORDER) + " | Mean (non-FSRS) | Mean (all 5) |"
    sep = "|---|" + "---:|" * (len(SIM_ORDER) + 2)
    print(header)
    print(sep)
    rows = {}
    for sched in SCHED_ORDER:
        vals = {}
        for sim in SIM_ORDER:
            xs, ys = get_curve(recs, sim, H, depth, mode, cost_mode, sched)
            vals[sim] = interp_at_budget(xs, ys, budget)
        rows[sched] = vals

    # Identify best per column for bolding
    best_col = {}
    for sim in SIM_ORDER:
        col_vals = [rows[sc][sim] for sc in SCHED_ORDER if not np.isnan(rows[sc][sim])]
        best_col[sim] = max(col_vals) if col_vals else float("nan")

    for sched in SCHED_ORDER:
        cells = []
        non_fsrs = [rows[sched][s] for s in SIM_ORDER if s != "fsrs6" and not np.isnan(rows[sched][s])]
        all5 = [rows[sched][s] for s in SIM_ORDER if not np.isnan(rows[sched][s])]
        for sim in SIM_ORDER:
            v = rows[sched][sim]
            s_str = fmt_pct(v)
            if not np.isnan(v) and abs(v - best_col[sim]) < 5e-4:
                s_str = f"**{s_str}**"
            cells.append(s_str)
        m_nf = np.mean(non_fsrs) if non_fsrs else float("nan")
        m_all = np.mean(all5) if all5 else float("nan")
        print(f"| {SCHED_LABELS[sched]} | " + " | ".join(cells) + f" | {fmt_pct(m_nf)} | {fmt_pct(m_all)} |")


def print_aupc_table(recs, H: int, depth: int, mode: str, cost_mode: str, x_cap: float | None = None):
    cap_txt = f" (capped <= {x_cap:g})" if x_cap is not None else ""
    print(f"\n### H={H}d | depth={depth} | {mode} | {cost_mode} cost | Normalized AUPC{cap_txt}")
    header = "| Scheduler | " + " | ".join(SIM_LABELS[s] for s in SIM_ORDER) + " | Mean (non-FSRS) | Mean (all 5) |"
    sep = "|---|" + "---:|" * (len(SIM_ORDER) + 2)
    print(header)
    print(sep)

    per_sim = {}
    for sim in SIM_ORDER:
        curves = {sc: get_curve(recs, sim, H, depth, mode, cost_mode, sc) for sc in SCHED_ORDER}
        per_sim[sim] = common_aupc(curves, x_cap=x_cap)

    best_col = {}
    for sim in SIM_ORDER:
        cvals = [per_sim[sim].get(sc, float("nan")) for sc in SCHED_ORDER]
        cvals = [v for v in cvals if not np.isnan(v)]
        best_col[sim] = max(cvals) if cvals else float("nan")

    for sched in SCHED_ORDER:
        cells = []
        non_fsrs, all5 = [], []
        for sim in SIM_ORDER:
            v = per_sim[sim].get(sched, float("nan"))
            if not np.isnan(v):
                all5.append(v)
                if sim != "fsrs6":
                    non_fsrs.append(v)
            s_str = fmt_pct(v)
            if not np.isnan(v) and abs(v - best_col[sim]) < 5e-4:
                s_str = f"**{s_str}**"
            cells.append(s_str)
        m_nf = np.mean(non_fsrs) if non_fsrs else float("nan")
        m_all = np.mean(all5) if all5 else float("nan")
        print(f"| {SCHED_LABELS[sched]} | " + " | ".join(cells) + f" | {fmt_pct(m_nf)} | {fmt_pct(m_all)} |")


def print_time_to_target_table(recs, H: int, depth: int, mode: str, target: float):
    print(f"\n### H={H}d | depth={depth} | {mode} | Study time (s) to reach {100*target:.0f}% recall (lower is better)")
    header = "| Scheduler | " + " | ".join(SIM_LABELS[s] for s in SIM_ORDER) + " | Mean (non-FSRS) |"
    sep = "|---|" + "---:|" * (len(SIM_ORDER) + 1)
    print(header)
    print(sep)
    rows = {}
    for sched in SCHED_ORDER:
        rows[sched] = {sim: cost_for_target(*get_curve(recs, sim, H, depth, mode, "duration", sched), target) for sim in SIM_ORDER}
    best_col = {}
    for sim in SIM_ORDER:
        cvals = [rows[sc][sim] for sc in SCHED_ORDER if not np.isnan(rows[sc][sim])]
        best_col[sim] = min(cvals) if cvals else float("nan")
    for sched in SCHED_ORDER:
        cells = []
        nf = []
        for sim in SIM_ORDER:
            v = rows[sched][sim]
            if sim != "fsrs6" and not np.isnan(v):
                nf.append(v)
            s_str = fmt_sec(v)
            if not np.isnan(v) and abs(v - best_col[sim]) < 0.05:
                s_str = f"**{s_str}**"
            cells.append(s_str)
        m_nf = np.mean(nf) if len(nf) == 4 else float("nan")
        print(f"| {SCHED_LABELS[sched]} | " + " | ".join(cells) + f" | {fmt_sec(m_nf)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    recs = load_merged_records(args.files)
    print(f"Loaded {len(recs)} unique aggregated rows from {len(args.files)} file(s).")

    avail = sorted({(r["H"], r["depth"], r["mode"]) for r in recs if r["depth"] > 0})
    for H, depth, mode in avail:
        dur_budget = 30.0 if H == 30 else 40.0
        cnt_budget = 2.0 if H == 30 else 2.5
        print_matched_budget_table(recs, H, depth, mode, "duration", dur_budget)
        print_matched_budget_table(recs, H, depth, mode, "count", cnt_budget)
        print_aupc_table(recs, H, depth, mode, "duration", x_cap=60.0 if H == 30 else 80.0)
        if mode == "exam":
            print_time_to_target_table(recs, H, depth, mode, 0.90)


if __name__ == "__main__":
    main()
