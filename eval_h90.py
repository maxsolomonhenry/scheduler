"""Run H=90d, depth=3, exam benchmark across all 6 planner families x 5 simulators."""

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
from planner import AISWorldModel, FSRSWorldModel
from simulators import SIM_CACHE, SIM_NAMES, fit_user_bundle, make_simulator, select_eval_users
from world_models_extra import (
    ACTRWorldModel,
    DASHWorldModel,
    GRUWorldModel,
    LSTMWorldModel,
    TRAIN_WM_CACHE,
    fit_train_world_models,
)

_CKPT = None


def _init(ckpt_path: str):
    global _CKPT
    torch.set_num_threads(1)
    _CKPT = torch.load(ckpt_path, map_location="cpu", weights_only=False)


def _eval_user_h90(task):
    uid, cfg = task
    bundle = fit_user_bundle(uid, cache_dir=cfg["sim_cache"])
    tr_wm = fit_train_world_models(uid, cache_dir=cfg["train_wm_cache"])
    pd, fd = bundle["train_pass_dur_s"], bundle["train_fail_dur_s"]

    wms = {
        "ais": AISWorldModel.from_checkpoint(_CKPT, uid, device="cpu"),
        "fsrs": FSRSWorldModel(bundle["fsrs6_train_w"], pass_dur_s=pd, fail_dur_s=fd),
        "gru": GRUWorldModel(tr_wm["gru_train_sd"], pass_dur_s=pd, fail_dur_s=fd),
        "lstm": LSTMWorldModel(tr_wm["lstm_train_sd"], pass_dur_s=pd, fail_dur_s=fd),
        "dash": DASHWorldModel(tr_wm["dash_train_w"], pass_dur_s=pd, fail_dur_s=fd),
        "actr": ACTRWorldModel(tr_wm["actr_train_w"], pass_dur_s=pd, fail_dur_s=fd),
    }

    init_pool = bundle["init_cards"]
    n_cards = cfg["n_cards"]
    card_rng = np.random.default_rng(uid * 1000 + 7)
    card_inits = [init_pool[int(card_rng.integers(0, len(init_pool)))] for _ in range(n_cards)]

    H = cfg["H"]
    depth = 3
    user_rows = {}
    root_cache = {}

    for sim_name in cfg["sims"]:
        sim = make_simulator(sim_name, bundle)
        # Greedy for FSRS, AIS, LSTM
        for fam in ("fsrs", "ais", "lstm"):
            wm = wms[fam]
            for tr in cfg["target_rs"]:
                acc = np.zeros(4, dtype=np.float64)
                for ci, (r0, d0) in enumerate(card_inits):
                    ep_rng = np.random.default_rng(uid * 100000 + ci)
                    acc += simulate_episode(sim, wm, "greedy", tr, H, 0, "exam", "count", r0, d0, ep_rng)
                user_rows[(sim_name, H, 0, "greedy", "none", f"{fam}_greedy", tr)] = (acc / n_cards).tolist()

        # Expectimax d=3 for all 6 families
        for cost_mode in ("count", "duration"):
            lams = cfg["lam_count"] if cost_mode == "count" else cfg["lam_dur"]
            for fam, wm in wms.items():
                sched = f"{fam}_planner"
                for lam in lams:
                    key = (sim_name, H, depth, "exam", cost_mode, sched, lam)
                    if lam == 0.0 and cost_mode == "duration":
                        dup = (sim_name, H, depth, "exam", "count", sched, 0.0)
                        if dup in user_rows:
                            user_rows[key] = list(user_rows[dup])
                            continue
                    acc = np.zeros(4, dtype=np.float64)
                    eff_cost = "zero" if lam == 0.0 else cost_mode
                    for ci, (r0, d0) in enumerate(card_inits):
                        ep_rng = np.random.default_rng(uid * 100000 + ci)
                        rc_key = (sched, H, depth, "exam", eff_cost, lam, r0, round(d0, 4))
                        acc += simulate_episode(
                            sim, wm, "planner", lam, H, depth, "exam", cost_mode, r0, d0, ep_rng,
                            root_cache=root_cache, root_cache_key=rc_key,
                        )
                    user_rows[key] = (acc / n_cards).tolist()

    return uid, user_rows


def plot_h90(recs: list[dict], plot_dir: str, H: int = 90):
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)
    sim_order = ["actr", "dash", "gru", "lstm", "fsrs6"]
    sim_lbl = {"actr": "ACT-R", "dash": "DASH", "gru": "GRU", "lstm": "LSTM", "fsrs6": "FSRS-6"}

    configs = [
        ("ais_vs_fsrs", [
            ("fsrs_greedy",  "FSRS-6 (greedy)", "#888888",   "--", "o", 1.4),
            ("ais_greedy",   "AIS (greedy)",    "tab:orange","--", "s", 1.4),
            ("fsrs_planner", "FSRS-6 (tree)",   "tab:blue",  "-",  "^", 1.8),
            ("ais_planner",  "AIS (tree)",      "tab:green", "-",  "D", 2.0),
        ]),
        ("all6", [
            ("fsrs_greedy",  "FSRS-6 (greedy)", "#888888", "--", "o", 1.3),
            ("actr_planner", "ACT-R (tree)",    "#8c564b", "-",  "v", 1.4),
            ("dash_planner", "DASH (tree)",     "#bcbd22", "-",  "P", 1.4),
            ("gru_planner",  "GRU (tree)",      "#e377c2", "-",  "s", 1.5),
            ("lstm_planner", "LSTM (tree)",     "#9467bd", "-",  "*", 1.8),
            ("fsrs_planner", "FSRS-6 (tree)",   "tab:blue","-",  "^", 1.7),
            ("ais_planner",  "AIS (tree)",      "tab:green","-", "D", 2.0),
        ]),
    ]
    for tag, style_list in configs:
        for cm in ("duration", "count"):
            x_key = "time_s" if cm == "duration" else "reviews"
            x_lbl = "Total time spent (s)" if cm == "duration" else "Scheduled reviews"
            fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.1), sharey=True)
            for ax, sim in zip(axes, sim_order):
                for sched, lbl, c, ls, mk, lw in style_list:
                    if sched.endswith("greedy"):
                        pts = [r for r in recs if r["sim"] == sim and r["scheduler"] == sched]
                    else:
                        pts = [r for r in recs if r["sim"] == sim and r["cost_mode"] == cm and r["scheduler"] == sched]
                    pts.sort(key=lambda r: r[x_key])
                    ax.plot([r[x_key] for r in pts], [r["exam_retention"] for r in pts],
                            color=c, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, label=lbl)
                ax.set_title(f"Sim: {sim_lbl[sim]}", fontsize=10.5)
                ax.set_xlabel(x_lbl)
                ax.set_xlim(0, 120 if cm == "duration" else 8.0)
                ax.grid(True, alpha=0.35)
            axes[0].set_ylabel(f"Day-{H} p(recall)")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=len(style_list), fontsize=9.0, frameon=True)
            fig.suptitle(f"H={H}d · depth=3 · exam · {cm} cost", fontsize=11.5, y=1.02)
            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, f"pareto_{tag}_H{H}_d3_exam_{cm}.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
    print(f"Saved H={H} plots to {plot_dir}/")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=90)
    args = ap.parse_args()
    H = args.H

    ckpt_path = "checkpoints/u10k-stable-c1-uheads/best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    eval_uids = select_eval_users(ckpt["uids"], n_users=25, min_uid=101, seed=0)

    cfg = {
        "H": H,
        "sim_cache": SIM_CACHE,
        "train_wm_cache": TRAIN_WM_CACHE,
        "n_cards": 10,
        "sims": list(SIM_NAMES),
        "target_rs": list(DEFAULT_TARGET_RS),
        "lam_count": list(DEFAULT_LAM_COUNT),
        "lam_dur": list(DEFAULT_LAM_DUR),
    }

    t0 = time.time()
    print(f"Running H={H}d, depth=3, exam across ALL 6 families on {len(eval_uids)} users x 10 cards...", flush=True)
    per_user = []
    with ProcessPoolExecutor(8, initializer=_init, initargs=(ckpt_path,)) as ex:
        futs = [ex.submit(_eval_user_h90, (u, cfg)) for u in eval_uids]
        for i, fut in enumerate(as_completed(futs), 1):
            uid, rows = fut.result()
            per_user.append((uid, rows))
            if i % 5 == 0 or i == len(eval_uids):
                print(f"  user {i}/{len(eval_uids)} (uid={uid}) done ({time.time() - t0:.1f}s)", flush=True)

    recs = aggregate_results(per_user)
    out = f"results/planning_h{H}_d3_exam.json"
    with open(out, "w") as f:
        json.dump({"eval_uids": eval_uids, "records": recs}, f, indent=2)
    print(f"Saved {len(recs)} rows to {out} ({time.time() - t0:.1f}s)")
    plot_h90(recs, f"plots/planning_h{H}_d3_exam", H=H)


if __name__ == "__main__":
    main()
