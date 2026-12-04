"""Run the 4 remaining srs-benchmark model families (GRU, LSTM, DASH, ACT-R) inside the
exact expectimax & greedy harness, merge with AIS + FSRS-6 results, and generate separate plots.

Leaves all existing results/ and plots/ untouched.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from eval_planning import (
    DEFAULT_LAM_COUNT,
    DEFAULT_LAM_DUR,
    DEFAULT_TARGET_RS,
    aggregate_results,
    simulate_episode,
)
from simulators import SIM_CACHE, SIM_NAMES, fit_user_bundle, make_simulator, select_eval_users
from world_models_extra import (
    ACTRWorldModel,
    DASHWorldModel,
    GRUWorldModel,
    LSTMWorldModel,
    TRAIN_WM_CACHE,
    build_train_wm_cache,
    fit_train_world_models,
)

EXTRA_FAMILIES = ("gru", "lstm", "dash", "actr")


def _eval_user_extra(task):
    uid, cfg = task
    torch.set_num_threads(1)
    bundle = fit_user_bundle(uid, cache_dir=cfg["sim_cache"])
    tr_wm = fit_train_world_models(uid, cache_dir=cfg["train_wm_cache"])

    pd, fd = bundle["train_pass_dur_s"], bundle["train_fail_dur_s"]
    world_models = {
        "gru": GRUWorldModel(tr_wm["gru_train_sd"], pass_dur_s=pd, fail_dur_s=fd),
        "lstm": LSTMWorldModel(tr_wm["lstm_train_sd"], pass_dur_s=pd, fail_dur_s=fd),
        "dash": DASHWorldModel(tr_wm["dash_train_w"], pass_dur_s=pd, fail_dur_s=fd),
        "actr": ACTRWorldModel(tr_wm["actr_train_w"], pass_dur_s=pd, fail_dur_s=fd),
    }

    # Exact same card sampling & RNG seeds as eval_planning.py for 100% identical CRN
    init_pool = bundle["init_cards"]
    n_cards = cfg["n_cards"]
    card_rng = np.random.default_rng(uid * 1000 + 7)
    card_inits = [init_pool[int(card_rng.integers(0, len(init_pool)))] for _ in range(n_cards)]

    user_rows = {}
    root_cache = {}

    for sim_name in cfg["sims"]:
        sim = make_simulator(sim_name, bundle)
        for H in cfg["horizons"]:
            # 1. Greedy
            for fam, wm in world_models.items():
                sched_name = f"{fam}_greedy"
                for target_r in cfg["target_rs"]:
                    acc = np.zeros(4, dtype=np.float64)
                    for ci, (r0, d0) in enumerate(card_inits):
                        ep_rng = np.random.default_rng(uid * 100000 + ci)
                        acc += simulate_episode(
                            sim, wm, "greedy", target_r, H, 0, "exam", "count", r0, d0, ep_rng,
                        )
                    key = (sim_name, H, 0, "greedy", "none", sched_name, target_r)
                    user_rows[key] = (acc / n_cards).tolist()

            # 2. Expectimax tree planners (exam mode, count + duration)
            for depth in cfg["depths"]:
                for cost_mode in cfg["cost_modes"]:
                    lams = cfg["lam_count"] if cost_mode == "count" else cfg["lam_dur"]
                    for fam, wm in world_models.items():
                        sched_name = f"{fam}_planner"
                        for lam in lams:
                            key = (sim_name, H, depth, "exam", cost_mode, sched_name, lam)
                            if lam == 0.0 and cost_mode == "duration":
                                dup_key = (sim_name, H, depth, "exam", "count", sched_name, 0.0)
                                if dup_key in user_rows:
                                    user_rows[key] = list(user_rows[dup_key])
                                    continue
                            acc = np.zeros(4, dtype=np.float64)
                            eff_cost = "zero" if lam == 0.0 else cost_mode
                            for ci, (r0, d0) in enumerate(card_inits):
                                ep_rng = np.random.default_rng(uid * 100000 + ci)
                                rc_key = (sched_name, H, depth, "exam", eff_cost, lam, r0, round(d0, 4))
                                acc += simulate_episode(
                                    sim, wm, "planner", lam, H, depth, "exam", cost_mode, r0, d0, ep_rng,
                                    root_cache=root_cache, root_cache_key=rc_key,
                                )
                            user_rows[key] = (acc / n_cards).tolist()

    return uid, user_rows


def plot_all_families(recs: list[dict], plot_dir: str):
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)
    sim_order = ["actr", "dash", "gru", "lstm", "fsrs6"]
    sim_lbl = {"actr": "ACT-R", "dash": "DASH", "gru": "GRU", "lstm": "LSTM", "fsrs6": "FSRS-6"}

    all6_styles = [
        ("fsrs_greedy",  "FSRS-6 (greedy)", "#888888", "--", "o", 1.3),
        ("actr_planner", "ACT-R (tree)",    "#8c564b", "-",  "v", 1.4),
        ("dash_planner", "DASH (tree)",     "#bcbd22", "-",  "P", 1.4),
        ("gru_planner",  "GRU (tree)",      "#e377c2", "-",  "s", 1.5),
        ("lstm_planner", "LSTM (tree)",     "#9467bd", "-",  "*", 1.8),
        ("fsrs_planner", "FSRS-6 (tree)",   "tab:blue","-",  "^", 1.7),
        ("ais_planner",  "AIS (tree)",      "tab:green","-", "D", 2.0),
    ]
    top3_styles = [
        ("fsrs_greedy",  "FSRS-6 (greedy)", "#888888", "--", "o", 1.4),
        ("lstm_greedy",  "LSTM (greedy)",   "#c5b0d5", "--", "s", 1.4),
        ("fsrs_planner", "FSRS-6 (tree)",   "tab:blue","-",  "^", 1.8),
        ("lstm_planner", "LSTM (tree)",     "#7b2cbf", "-",  "*", 1.8),
        ("ais_planner",  "AIS (tree)",      "tab:green","-", "D", 2.0),
    ]

    for tag, style_list in (("all6", all6_styles), ("top3", top3_styles)):
        for H in (30, 60):
            for depth in (2, 3):
                for cm in ("duration", "count"):
                    x_key = "time_s" if cm == "duration" else "reviews"
                    x_lbl = "Total time spent (s)" if cm == "duration" else "Scheduled reviews"
                    fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.1), sharey=True)
                    for ax, sim in zip(axes, sim_order):
                        for sched, lbl, c, ls, mk, lw in style_list:
                            if sched.endswith("greedy"):
                                pts = [r for r in recs if r["sim"] == sim and r["H"] == H and r["scheduler"] == sched]
                            else:
                                pts = [
                                    r for r in recs
                                    if r["sim"] == sim and r["H"] == H and r["depth"] == depth
                                    and r["mode"] == "exam" and r["cost_mode"] == cm and r["scheduler"] == sched
                                ]
                            if not pts:
                                continue
                            pts.sort(key=lambda r: r[x_key])
                            ax.plot(
                                [r[x_key] for r in pts],
                                [r["exam_retention"] for r in pts],
                                color=c, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, label=lbl,
                            )
                        ax.set_title(f"Sim: {sim_lbl[sim]}", fontsize=10.5)
                        ax.set_xlabel(x_lbl)
                        ax.set_xlim(0, 75 if (cm == "duration" and H == 30) else (95 if cm == "duration" else 6.5))
                        ax.grid(True, alpha=0.35)
                    axes[0].set_ylabel(f"Day-{H} p(recall)")
                    handles, labels = axes[0].get_legend_handles_labels()
                    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=len(style_list), fontsize=9.0, frameon=True)
                    fig.suptitle(f"H={H}d · depth={depth} · exam · {cm} cost", fontsize=11.5, y=1.02)
                    fig.tight_layout()
                    p = os.path.join(plot_dir, f"pareto_{tag}_H{H}_d{depth}_exam_{cm}.png")
                    fig.savefig(p, dpi=300, bbox_inches="tight")
                    plt.close(fig)
    print(f"Saved separate plots to {plot_dir}/")


def main():
    ckpt_path = "checkpoints/u10k-stable-c1-uheads/best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    eval_uids = select_eval_users(ckpt["uids"], n_users=25, min_uid=101, seed=0)

    # 1. Fit & cache 80%-train weights for GRU, LSTM, DASH, ACT-R
    build_train_wm_cache(eval_uids, cache_dir=TRAIN_WM_CACHE, workers=8)

    # 2. Evaluate all 4 extra families across all 5 simulators (exam, H=30&60, d=2&3)
    cfg = {
        "sim_cache": SIM_CACHE,
        "train_wm_cache": TRAIN_WM_CACHE,
        "n_cards": 10,
        "sims": list(SIM_NAMES),
        "horizons": [30, 60],
        "depths": [2, 3],
        "cost_modes": ["count", "duration"],
        "target_rs": list(DEFAULT_TARGET_RS),
        "lam_count": list(DEFAULT_LAM_COUNT),
        "lam_dur": list(DEFAULT_LAM_DUR),
    }

    t0 = time.time()
    print(f"Running 4 extra planner families (GRU, LSTM, DASH, ACT-R) on {len(eval_uids)} users x 10 cards, H=[30, 60], depths=[2, 3], exam...", flush=True)
    per_user = []
    with ProcessPoolExecutor(8) as ex:
        futs = [ex.submit(_eval_user_extra, (u, cfg)) for u in eval_uids]
        for i, fut in enumerate(as_completed(futs), 1):
            uid, rows = fut.result()
            per_user.append((uid, rows))
            if i % 5 == 0 or i == len(eval_uids):
                print(f"  user {i}/{len(eval_uids)} (uid={uid}) done ({time.time() - t0:.1f}s)", flush=True)

    extra_recs = aggregate_results(per_user)

    # 3. Merge with existing AIS + FSRS-6 exam & greedy records
    with open("results/planning_uheads_all.json") as f:
        base_data = json.load(f)
    by_key = {}
    for r in base_data["records"]:
        if r["mode"] in ("exam", "greedy"):
            k = (r["sim"], r["H"], r["depth"], r["mode"], r["cost_mode"], r["scheduler"], r["param"])
            by_key[k] = r
    for r in extra_recs:
        k = (r["sim"], r["H"], r["depth"], r["mode"], r["cost_mode"], r["scheduler"], r["param"])
        by_key[k] = r

    merged = list(by_key.values())
    out_path = "results/planning_all_families_exam.json"
    with open(out_path, "w") as f:
        json.dump({"eval_uids": eval_uids, "records": merged}, f, indent=2)
    print(f"Saved {len(merged)} merged exam+greedy rows to {out_path} ({time.time() - t0:.1f}s)")

    # 4. Generate separate plots
    plot_all_families(merged, "plots/planning_all_families")


if __name__ == "__main__":
    main()
