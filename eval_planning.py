"""Benchmark greedy and expectimax planning schedulers across srs-benchmark memory simulators.

Examples:
    # Fast smoke test (3 users, 10 cards/user, H=30, depth=2):
    .venv/bin/python eval_planning.py --ckpt checkpoints/u10k-stable-c1/epoch2step593452.pt \
        --n-users 3 --n-cards 10 --horizons 30 --depths 2 --sims fsrs6 gru lstm --workers 1 --out results/smoke.json

    # Full poster run (25 users, 15 cards/user, H=30 & 60, depth=2 & 3, all 5 simulators):
    caffeinate -i .venv/bin/python eval_planning.py \
        --ckpt checkpoints/u10k-stable-c1-uheads/best.pt \
        --n-users 25 --n-cards 15 --horizons 30 60 --depths 2 3 \
        --sims fsrs6 gru lstm dash actr --workers 6 --out results/planning_uheads.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from planner import (
    AISWorldModel,
    DEFAULT_ACTIONS,
    FSRSWorldModel,
    expectimax_plan,
    greedy_plan,
)
from simulators import (
    SIM_CACHE,
    SIM_NAMES,
    build_simulator_cache,
    fit_user_bundle,
    make_simulator,
    select_eval_users,
)

DEFAULT_TARGET_RS = (0.65, 0.75, 0.80, 0.85, 0.90, 0.95)
DEFAULT_LAM_COUNT = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
DEFAULT_LAM_DUR = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)


def simulate_episode(
    sim,
    world_model,
    policy: str,
    param: float,
    H: int,
    depth: int,
    mode: str,
    cost_mode: str,
    r0: int,
    dur0_s: float,
    rng: np.random.Generator,
    actions: tuple[int, ...] = DEFAULT_ACTIONS,
    root_cache: dict | None = None,
    root_cache_key: tuple | None = None,
) -> tuple[float, float, int, float]:
    """Run one card from day 0 (after initial review r0, dur0_s) through day H.

    Returns `(exam_retention, lifelong_retention, n_reviews, total_time_s)` measured
    using the ground-truth simulator `sim`.
    """
    sim.reset(r0, dur0_s)
    state = world_model.init_state(r0, dur0_s)

    t = 0
    n_reviews = 0
    total_time_s = 0.0
    daily_recall_sum = 0.0

    while t < H:
        if policy == "greedy":
            a = greedy_plan(world_model, state, t, H, target_r=param, actions=actions)
        elif t == 0 and root_cache is not None and root_cache_key is not None and root_cache_key in root_cache:
            a = root_cache[root_cache_key]
        else:
            a, _ = expectimax_plan(
                world_model, state, t, H, depth=depth, lam=param,
                mode=mode, cost_mode=cost_mode, actions=actions,
            )
            if t == 0 and root_cache is not None and root_cache_key is not None:
                root_cache[root_cache_key] = a

        if a is None or t + a >= H:
            # No more reviews before day H; accumulate ground-truth daily recall for remaining days
            rem = H - t
            if rem > 0:
                days = np.arange(1, rem + 1, dtype=np.float64)
                probs = sim.recall_probs(days)
                daily_recall_sum += float(probs.sum())
                exam_ret = float(probs[-1])
            else:
                exam_ret = float(sim.recall_prob(0.0))
            return exam_ret, daily_recall_sum / float(H), n_reviews, total_time_s

        # Accumulate ground-truth recall on waiting days t+1 .. t+a
        days = np.arange(1, a + 1, dtype=np.float64)
        daily_recall_sum += float(sim.recall_probs(days).sum())

        # Execute scheduled review on day t + a in ground-truth simulator
        rating, dur_s, _ = sim.step(float(a), rng)
        n_reviews += 1
        total_time_s += dur_s
        t += a

        # Update planner's world model with the observed outcome
        state = world_model.step_batch(
            state,
            np.array([a], dtype=np.float64),
            np.array([dur_s], dtype=np.float64),
            np.array([rating], dtype=np.int64),
        )

    exam_ret = float(sim.recall_prob(0.0))
    return exam_ret, daily_recall_sum / float(H), n_reviews, total_time_s


# Worker global cache to avoid reloading AIS checkpoint per user
_WORKER_CKPT = None


def _init_worker(ckpt_path: str):
    global _WORKER_CKPT
    torch.set_num_threads(1)
    _WORKER_CKPT = torch.load(ckpt_path, map_location="cpu", weights_only=False)


def _eval_user(task):
    """Evaluate all requested (sim, H, depth, mode, cost_mode, scheduler, param) combos for 1 user."""
    uid, cfg = task
    ckpt = _WORKER_CKPT if _WORKER_CKPT is not None else torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    bundle = fit_user_bundle(uid, cache_dir=cfg["sim_cache"])

    ais_wm = AISWorldModel.from_checkpoint(ckpt, uid, device="cpu")
    fsrs_wm = FSRSWorldModel(
        bundle["fsrs6_train_w"],
        pass_dur_s=bundle["train_pass_dur_s"],
        fail_dur_s=bundle["train_fail_dur_s"],
    )

    init_pool = bundle["init_cards"]
    n_cards = cfg["n_cards"]
    card_rng = np.random.default_rng(uid * 1000 + 7)
    card_inits = [init_pool[int(card_rng.integers(0, len(init_pool)))] for _ in range(n_cards)]

    user_rows = {}  # key -> [exam_ret, life_ret, n_revs, time_s] averaged over n_cards
    root_cache = {}  # t=0 planner action depends only on (sched, H, depth, mode, eff_cost, lam, r0, d0), not sim

    for sim_name in cfg["sims"]:
        sim = make_simulator(sim_name, bundle)
        for H in cfg["horizons"]:
            # 1. Greedy baselines (independent of depth/mode/cost_mode)
            for sched_name, wm in (("fsrs_greedy", fsrs_wm), ("ais_greedy", ais_wm)):
                for target_r in cfg["target_rs"]:
                    acc = np.zeros(4, dtype=np.float64)
                    for ci, (r0, d0) in enumerate(card_inits):
                        ep_rng = np.random.default_rng(uid * 100000 + ci)
                        acc += simulate_episode(
                            sim, wm, "greedy", target_r, H, 0, "exam", "count", r0, d0, ep_rng,
                        )
                    key = (sim_name, H, 0, "greedy", "none", sched_name, target_r)
                    user_rows[key] = (acc / n_cards).tolist()

            # 2. Exact expectimax planners
            for depth in cfg["depths"]:
                for mode in cfg["modes"]:
                    for cost_mode in cfg["cost_modes"]:
                        lams = cfg["lam_count"] if cost_mode == "count" else cfg["lam_dur"]
                        for sched_name, wm in (("fsrs_planner", fsrs_wm), ("ais_planner", ais_wm)):
                            for lam in lams:
                                key = (sim_name, H, depth, mode, cost_mode, sched_name, lam)
                                # lam == 0 has zero cost in both count and duration modes; reuse exact result
                                if lam == 0.0 and cost_mode == "duration":
                                    dup_key = (sim_name, H, depth, mode, "count", sched_name, 0.0)
                                    if dup_key in user_rows:
                                        user_rows[key] = list(user_rows[dup_key])
                                        continue
                                acc = np.zeros(4, dtype=np.float64)
                                eff_cost = "zero" if lam == 0.0 else cost_mode
                                for ci, (r0, d0) in enumerate(card_inits):
                                    ep_rng = np.random.default_rng(uid * 100000 + ci)
                                    rc_key = (sched_name, H, depth, mode, eff_cost, lam, r0, round(d0, 4))
                                    acc += simulate_episode(
                                        sim, wm, "planner", lam, H, depth, mode, cost_mode, r0, d0, ep_rng,
                                        root_cache=root_cache, root_cache_key=rc_key,
                                    )
                                user_rows[key] = (acc / n_cards).tolist()

    return uid, user_rows


def aggregate_results(per_user_results: list[tuple[int, dict]]) -> list[dict]:
    """Average per-user metrics across all evaluated users (with standard error)."""
    by_key: dict[tuple, list[list[float]]] = {}
    for _, rows in per_user_results:
        for k, v in rows.items():
            by_key.setdefault(k, []).append(v)

    records = []
    for k, vals in sorted(by_key.items()):
        arr = np.asarray(vals, dtype=np.float64)  # (U, 4)
        mean = arr.mean(axis=0)
        se = arr.std(axis=0, ddof=1) / max(1.0, np.sqrt(len(arr))) if len(arr) > 1 else np.zeros(4)
        sim_name, H, depth, mode, cost_mode, sched, param = k
        records.append({
            "sim": sim_name,
            "H": int(H),
            "depth": int(depth),
            "mode": mode,
            "cost_mode": cost_mode,
            "scheduler": sched,
            "param": float(param),
            "n_users": len(arr),
            "exam_retention": float(mean[0]),
            "exam_retention_se": float(se[0]),
            "lifelong_retention": float(mean[1]),
            "lifelong_retention_se": float(se[1]),
            "reviews": float(mean[2]),
            "reviews_se": float(se[2]),
            "time_s": float(mean[3]),
            "time_s_se": float(se[3]),
        })
    return records


def plot_pareto(data: dict, plot_dir: str):
    """Generate clean bog-standard matplotlib Pareto plots from saved benchmark JSON."""
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)
    recs = data["records"]
    sims = sorted({r["sim"] for r in recs})
    horizons = sorted({r["H"] for r in recs})
    depths = sorted({r["depth"] for r in recs if r["depth"] > 0})
    modes = sorted({r["mode"] for r in recs if r["mode"] != "greedy"})
    cost_modes = sorted({r["cost_mode"] for r in recs if r["cost_mode"] != "none"})

    styles = {
        "fsrs_greedy":  ("FSRS-6 (greedy)",        "tab:gray",   "--", "o"),
        "ais_greedy":   ("AIS (greedy)",           "tab:orange", "--", "s"),
        "fsrs_planner": ("FSRS-6 (tree planner)",  "tab:blue",   "-",  "^"),
        "ais_planner":  ("AIS (tree planner)",     "tab:green",  "-",  "D"),
    }

    saved = []
    for H in horizons:
        for depth in depths:
            for mode in modes:
                y_key = "exam_retention" if mode == "exam" else "lifelong_retention"
                y_lbl = f"Day-{H} p(recall)" if mode == "exam" else f"Mean daily p(recall) (1..{H}d)"
                for cost_mode in cost_modes:
                    x_key = "reviews" if cost_mode == "count" else "time_s"
                    x_lbl = "Scheduled reviews" if cost_mode == "count" else "Total time spent (s)"

                    n = len(sims)
                    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.0), sharey=True)
                    if n == 1:
                        axes = [axes]

                    for ax, sim_name in zip(axes, sims):
                        for sched in ("fsrs_greedy", "ais_greedy", "fsrs_planner", "ais_planner"):
                            if sched.endswith("greedy"):
                                pts = [r for r in recs if r["sim"] == sim_name and r["H"] == H and r["scheduler"] == sched]
                            else:
                                pts = [
                                    r for r in recs
                                    if r["sim"] == sim_name and r["H"] == H and r["depth"] == depth
                                    and r["mode"] == mode and r["cost_mode"] == cost_mode and r["scheduler"] == sched
                                ]
                            if not pts:
                                continue
                            pts.sort(key=lambda r: r[x_key])
                            xs = [r[x_key] for r in pts]
                            ys = [r[y_key] for r in pts]
                            lbl, col, ls, mk = styles[sched]
                            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4.5, label=lbl)

                        ax.set_title(f"Sim: {sim_name.upper()}")
                        ax.set_xlabel(x_lbl)
                        ax.grid(True, alpha=0.35)
                    axes[0].set_ylabel(y_lbl)
                    handles, labels = axes[0].get_legend_handles_labels()
                    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=True)
                    fig.suptitle(f"H={H}d · depth={depth} · {mode} · {cost_mode} cost", y=1.02)
                    fig.tight_layout()
                    out_png = os.path.join(plot_dir, f"pareto_H{H}_d{depth}_{mode}_{cost_mode}.png")
                    fig.savefig(out_png, dpi=300, bbox_inches="tight")
                    plt.close(fig)
                    saved.append(out_png)
    print(f"Saved {len(saved)} Pareto plots to {plot_dir}/")


def print_summary(records: list[dict]):
    """Print a compact summary of middle-of-Pareto operating points."""
    print("\n=== PLANNING SUMMARY (sample operating points) ===")
    for r in records:
        if r["scheduler"].endswith("greedy") and abs(r["param"] - 0.85) > 1e-6:
            continue
        if r["scheduler"].endswith("planner"):
            mid_lam = 0.02 if r["cost_mode"] == "count" else 0.002
            if abs(r["param"] - mid_lam) > 1e-9:
                continue
        print(
            f"  sim={r['sim']:5s} H={r['H']:2d} d={r['depth']} {r['mode']:8s} {r['cost_mode']:8s} "
            f"{r['scheduler']:13s} p={r['param']:<6g} | "
            f"exam_R={r['exam_retention']:.3f} life_R={r['lifelong_retention']:.3f} "
            f"revs={r['reviews']:.2f} time={r['time_s']:.1f}s"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/u10k-stable-c1/epoch2step593452.pt")
    ap.add_argument("--n-users", type=int, default=25)
    ap.add_argument("--n-cards", type=int, default=15, help="simulated cards per user")
    ap.add_argument("--sims", nargs="+", default=list(SIM_NAMES), choices=list(SIM_NAMES))
    ap.add_argument("--horizons", type=int, nargs="+", default=[30, 60])
    ap.add_argument("--depths", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--modes", nargs="+", default=["exam", "lifelong"], choices=["exam", "lifelong"])
    ap.add_argument("--cost-modes", nargs="+", default=["count", "duration"], choices=["count", "duration"])
    ap.add_argument("--target-rs", type=float, nargs="+", default=list(DEFAULT_TARGET_RS))
    ap.add_argument("--lam-count", type=float, nargs="+", default=list(DEFAULT_LAM_COUNT))
    ap.add_argument("--lam-dur", type=float, nargs="+", default=list(DEFAULT_LAM_DUR))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim-cache", default=SIM_CACHE)
    ap.add_argument("--out", default="results/planning_results.json")
    ap.add_argument("--plot-dir", default="plots/planning")
    ap.add_argument("--plot-only", default=None, help="skip simulation and plot from an existing JSON")
    args = ap.parse_args()

    if args.plot_only:
        with open(args.plot_only) as f:
            data = json.load(f)
        print_summary(data["records"])
        plot_pareto(data, args.plot_dir)
        return

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    eval_uids = select_eval_users(ckpt["uids"], n_users=args.n_users)
    del ckpt

    # Ensure ground-truth simulators are fitted & cached first
    build_simulator_cache(eval_uids, cache_dir=args.sim_cache, workers=args.workers)

    cfg = {
        "ckpt": args.ckpt,
        "sim_cache": args.sim_cache,
        "n_cards": args.n_cards,
        "sims": args.sims,
        "horizons": args.horizons,
        "depths": args.depths,
        "modes": args.modes,
        "cost_modes": args.cost_modes,
        "target_rs": args.target_rs,
        "lam_count": args.lam_count,
        "lam_dur": args.lam_dur,
    }

    t0 = time.time()
    print(f"Running planning benchmark: {len(eval_uids)} users x {args.n_cards} cards, "
          f"sims={args.sims}, H={args.horizons}, depths={args.depths}...", flush=True)
    per_user = []
    if args.workers <= 1:
        _init_worker(args.ckpt)
        for i, uid in enumerate(eval_uids, 1):
            per_user.append(_eval_user((uid, cfg)))
            print(f"  user {i}/{len(eval_uids)} (uid={uid}) done ({time.time() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.ckpt,)) as ex:
            futs = [ex.submit(_eval_user, (uid, cfg)) for uid in eval_uids]
            for i, fut in enumerate(as_completed(futs), 1):
                uid, rows = fut.result()
                per_user.append((uid, rows))
                print(f"  user {i}/{len(eval_uids)} (uid={uid}) done ({time.time() - t0:.1f}s)", flush=True)

    records = aggregate_results(per_user)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {"config": cfg, "eval_uids": eval_uids, "records": records}
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {len(records)} aggregated rows to {args.out} ({time.time() - t0:.1f}s)")

    print_summary(records)
    plot_pareto(payload, args.plot_dir)


if __name__ == "__main__":
    main()
