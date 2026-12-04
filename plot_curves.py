"""Generate high-res poster plots of predicted p(recall) and time spent over next-review interval.

    .venv/bin/python plot_curves.py
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from ais import AIS
from simulators import _fit_fsrs6, _split_sequences, fsrs6_forgetting_curve, fsrs6_step

R = ["A", "H", "G", "E"]


def fmt_hist(ev, s, T):
    parts = []
    for t in range(T):
        g = R[int(ev[s + t, 2]) - 1]
        dur = ev[s + t, 1] / 1000.0
        dur_s = f"{dur:.0f}s" if dur >= 1.5 else f"{dur:.1f}s"
        if t == 0:
            parts.append(f"{g}({dur_s})")
        else:
            parts.append(f"{int(ev[s + t, 0])}d:{g}({dur_s})")
    return " → ".join(parts)


def pick_two_cards(ev, off):
    """Pick 2 contrasting cards with concise histories: a multi-pass card and a weak/early card."""
    grade = (ev[:, 2] - 1).astype(np.int64)
    best_strong, weak = None, None
    for cc in range(len(off) - 1):
        s, e = off[cc], off[cc + 1]
        L = e - s
        gs, dtc = grade[s:e], ev[s:e, 0]
        if L >= 4 and (gs[:4] >= 1).all():
            if best_strong is None or dtc[3] > best_strong[0]:
                best_strong = (dtc[3], cc, 4)
        if weak is None and L >= 3 and gs[0] == 0 and (gs[:3] == 0).sum() >= 2:
            weak = (cc, 3)
    if weak is None:
        for cc in range(len(off) - 1):
            s, e = off[cc], off[cc + 1]
            if grade[s] == 0:
                weak = (cc, 1)
                break
    res = []
    if best_strong is not None:
        res.append((best_strong[1], best_strong[2]))
    if weak is not None:
        res.append(weak)
    return res


def pick_single_user_cards(ev, off):
    """Pick 6 varied card states for one user (labeled purely by their histories)."""
    grade = (ev[:, 2] - 1).astype(np.int64)
    best_mat, best_mid = None, None
    picked = {}
    for cc in range(len(off) - 1):
        s, e = off[cc], off[cc + 1]
        L = e - s
        gs, dtc, durc = grade[s:e], ev[s:e, 0], ev[s:e, 1] / 1000.0
        if L >= 6 and (gs[:6] >= 1).all():
            if best_mat is None or dtc[5] > best_mat[0]:
                best_mat = (dtc[5], cc, 6)
        if L >= 4 and (gs[:4] >= 1).all() and 5 <= dtc[3] <= 20 and best_mid is None:
            best_mid = (dtc[3], cc, 4)
        if "new_fast" not in picked and gs[0] == 2 and durc[0] <= 2.5:
            picked["new_fast"] = (cc, 1)
        if "new_slow" not in picked and gs[0] == 2 and 25.0 <= durc[0] <= 60.0:
            picked["new_slow"] = (cc, 1)
        if "new_again" not in picked and gs[0] == 0 and durc[0] >= 8.0:
            picked["new_again"] = (cc, 1)
        if "leech" not in picked and L >= 5 and (gs[:5] == 0).sum() >= 3 and gs[4] == 0:
            picked["leech"] = (cc, 5)
    if best_mat:
        picked["mature"] = (best_mat[1], best_mat[2])
    if best_mid:
        picked["mid"] = (best_mid[1], best_mid[2])
    return [picked[k] for k in ("mature", "mid", "new_fast", "new_slow", "new_again", "leech") if k in picked]


def eval_card(model, ev, off, ui, cc, T, a_dts):
    s = off[cc]
    cont = np.stack([np.log1p(ev[s:s + T, 0]), np.log1p(ev[s:s + T, 1] / 1000.0)], 1)
    grade = (ev[s:s + T, 2] - 1).astype(np.int64)
    x = np.zeros((1, T, 6), np.float32)
    x[0, :, :2] = cont
    x[0, np.arange(T), 2 + grade] = 1.0
    u_t = torch.tensor([ui], dtype=torch.long)
    with torch.no_grad():
        z = model.encode(torch.from_numpy(x), u_t)[0, -1:]
        out, _ = model.heads(z.expand(len(a_dts), -1), a_dts[:, None], u_t.expand(len(a_dts)))
        ps = torch.sigmoid(out[:, 0]).numpy()
        durs = torch.expm1(out[:, 1] * model.std[1] + model.mean[1]).numpy()
    return ps, durs, fmt_hist(ev, s, T)


def eval_card_fsrs(w, ev, off, cc, T, dts):
    """Roll out FSRS-6 along the exact same card prefix and evaluate p(recall) over dts."""
    s = off[cc]
    state = None
    for t in range(T):
        dt = float(ev[s + t, 0]) if t > 0 else 0.0
        rating = int(ev[s + t, 2])
        state = fsrs6_step(w, state, dt, rating)
    stab = state[0]
    ps = np.array([fsrs6_forgetting_curve(float(dt), stab, -w[20]) for dt in dts], dtype=np.float64)
    return ps


def save_fsrs_companion(dts, max_days, items, fsrs_ps_list, out_dir, prefix, legend_cols=1):
    """Save standalone FSRS-6 forgetting curves and 2-row AIS (top) vs FSRS-6 (bottom) comparison."""
    # 1. Standalone FSRS-6
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (lbl, c, ls, _, _), fps in zip(items, fsrs_ps_list):
        ax.plot(dts, fps, color=c, linestyle=ls, label=lbl)
    ax.set_xscale("log")
    ax.set_xlim(1.0, max_days)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Next review (days)")
    ax.set_ylabel("p(recall)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=legend_cols, fontsize=8.5, frameon=True)
    fig.tight_layout()
    p_fsrs = os.path.join(out_dir, f"{prefix}fsrs_forgetting_curves.png")
    fig.savefig(p_fsrs, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Combined 2-row: AIS (top) vs FSRS-6 (bottom)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7.5, 7.0))
    for (lbl, c, ls, aps, _), fps in zip(items, fsrs_ps_list):
        ax1.plot(dts, aps, color=c, linestyle=ls, label=lbl)
        ax2.plot(dts, fps, color=c, linestyle=ls, label=lbl)
    ax1.set_title("AIS", fontsize=10.5)
    ax1.set_ylabel("p(recall)")
    ax1.set_ylim(0, 1.02)
    ax1.grid(True, which="both", alpha=0.35)

    ax2.set_title("FSRS-6", fontsize=10.5)
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, max_days)
    ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("Next review (days)")
    ax2.set_ylabel("p(recall)")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=legend_cols, fontsize=8.5, frameon=True)
    fig.tight_layout()
    p_cmp = os.path.join(out_dir, f"{prefix}forgetting_curves_ais_vs_fsrs.png")
    fig.savefig(p_cmp, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return p_fsrs, p_cmp


def save_overlay_comparison(dts, max_days, selected_items, selected_fsrs, out_dir):
    """Overlay AIS (solid) vs FSRS-6 (dotted) on one plot for 4 cards, each its own distinct non-BORG color."""
    from matplotlib.lines import Line2D

    # High-contrast colors avoiding blue, orange, red, green
    palette = ["#6a3d9a", "#8c564b", "#9e9d24", "#c7529e"]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    card_handles = []
    for k, ((lbl, _, _, aps, _), fps) in enumerate(zip(selected_items, selected_fsrs)):
        c = palette[k % len(palette)]
        ax.plot(dts, aps, color=c, linestyle="-", linewidth=1.8)
        ax.plot(dts, fps, color=c, linestyle=":", linewidth=2.0)
        card_handles.append(Line2D([0], [0], color=c, linestyle="-", linewidth=1.8, label=lbl))

    style_handles = [
        Line2D([0], [0], color="#222222", linestyle="-", linewidth=1.8, label="AIS"),
        Line2D([0], [0], color="#222222", linestyle=":", linewidth=2.0, label="FSRS-6"),
    ]

    ax.set_xscale("log")
    ax.set_xlim(1.0, max_days)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Next review (days)")
    ax.set_ylabel("p(recall)")
    ax.grid(True, which="both", alpha=0.35)

    leg_style = ax.legend(handles=style_handles, loc="lower left", fontsize=9.5, frameon=True)
    ax.add_artist(leg_style)
    ax.legend(handles=card_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.5, frameon=True)

    fig.tight_layout()
    p_out = os.path.join(out_dir, "ais_vs_fsrs_overlay.png")
    fig.savefig(p_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_out


def save_trio(dts, max_days, items, out_dir, prefix, legend_cols=1):
    """Save standalone p(recall), standalone Time spent (s), and 2-row combined subplot.

    items: list of (label, color, linestyle, ps, durs)
    """
    # 1. p(recall)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for lbl, c, ls, ps, _ in items:
        ax.plot(dts, ps, color=c, linestyle=ls, label=lbl)
    ax.set_xscale("log")
    ax.set_xlim(1.0, max_days)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Next review (days)")
    ax.set_ylabel("p(recall)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=legend_cols, fontsize=8.5, frameon=True)
    fig.tight_layout()
    p1 = os.path.join(out_dir, f"{prefix}forgetting_curves.png")
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Time spent (s)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for lbl, c, ls, _, durs in items:
        ax.plot(dts, durs, color=c, linestyle=ls, label=lbl)
    ax.set_xscale("log")
    ax.set_xlim(1.0, max_days)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Next review (days)")
    ax.set_ylabel("Time spent (s)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=legend_cols, fontsize=8.5, frameon=True)
    fig.tight_layout()
    p2 = os.path.join(out_dir, f"{prefix}duration_curves.png")
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Combined 2-row subplot
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7.5, 7.0))
    for lbl, c, ls, ps, durs in items:
        ax1.plot(dts, ps, color=c, linestyle=ls, label=lbl)
        ax2.plot(dts, durs, color=c, linestyle=ls, label=lbl)
    ax1.set_ylabel("p(recall)")
    ax1.set_ylim(0, 1.02)
    ax1.grid(True, which="both", alpha=0.35)

    ax2.set_xscale("log")
    ax2.set_xlim(1.0, max_days)
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("Next review (days)")
    ax2.set_ylabel("Time spent (s)")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=legend_cols, fontsize=8.5, frameon=True)
    fig.tight_layout()
    p3 = os.path.join(out_dir, f"{prefix}curves_combined.png")
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return p1, p2, p3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/u10k-stable-c1/epoch2step593452.pt")
    ap.add_argument("--users", type=int, nargs="+", default=[8, 2, 35, 33], help="user IDs for multi-user plots")
    ap.add_argument("--single-user", type=int, default=35, help="user ID for within-user variety plots")
    ap.add_argument("--max-days", type=float, default=365.0)
    ap.add_argument("--out-dir", default="plots")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a, sd, uids = ckpt["args"], ckpt["model"], ckpt["uids"]
    uid_to_idx = {int(u): i for i, u in enumerate(uids)}

    model = AIS(
        sd["mean"], sd["std"], z=a["z"], h=a["h"], n_users=len(uids),
        d_u=a["user_emb"], layers=a.get("layers", 1), ln=a.get("ln", False),
        pre_norm=a.get("pre_norm", False), act=a.get("act", "relu"),
        head_ln=a.get("head_ln", False), gru_init=a.get("gru_init", False),
        u_heads=a.get("user_heads", False),
    )
    model.load_state_dict(sd)
    model.eval()

    dts = np.geomspace(1.0, args.max_days, 120)
    a_dts = (torch.log1p(torch.tensor(dts, dtype=torch.float32)) - model.mean[0]) / model.std[0]
    os.makedirs(args.out_dir, exist_ok=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # --- Multi-user (4 users x 2 cards, one color per user, solid vs dashed) ---
    multi_items = []
    multi_fsrs = []
    fsrs_w_cache = {}
    styles = ["-", "--"]
    for k, uid in enumerate(args.users):
        ui = uid_to_idx[uid]
        d = np.load(f"data/cache/users_days/{uid}.npz")
        ev, off = d["events"], d["offsets"]
        if uid not in fsrs_w_cache:
            fsrs_w_cache[uid] = _fit_fsrs6(_split_sequences(d, use_train=True))
        w = fsrs_w_cache[uid]
        c = colors[k % len(colors)]
        for j, (cc, T) in enumerate(pick_two_cards(ev, off)):
            ps, durs, hist = eval_card(model, ev, off, ui, cc, T, a_dts)
            fps = eval_card_fsrs(w, ev, off, cc, T, dts)
            multi_items.append((f"User {uid}: {hist}", c, styles[j % len(styles)], ps, durs))
            multi_fsrs.append(fps)
    m_paths = save_trio(dts, args.max_days, multi_items, args.out_dir, prefix="", legend_cols=2)
    m_fsrs_paths = save_fsrs_companion(dts, args.max_days, multi_items, multi_fsrs, args.out_dir, prefix="", legend_cols=2)

    # --- Overlay plot: 4 cards (User 2 [orange] & User 35 [green]), each its own non-BORG color, AIS solid vs FSRS dotted ---
    sel_idx = [i for i, it in enumerate(multi_items) if it[0].startswith("User 2:") or it[0].startswith("User 35:")]
    p_overlay = save_overlay_comparison(
        dts, args.max_days,
        [multi_items[i] for i in sel_idx],
        [multi_fsrs[i] for i in sel_idx],
        args.out_dir,
    )

    # --- Single user (6 varied cards, distinct colors, labeled only by history) ---
    suid = args.single_user
    sui = uid_to_idx[suid]
    d = np.load(f"data/cache/users_days/{suid}.npz")
    ev, off = d["events"], d["offsets"]
    if suid not in fsrs_w_cache:
        fsrs_w_cache[suid] = _fit_fsrs6(_split_sequences(d, use_train=True))
    sw = fsrs_w_cache[suid]
    single_items = []
    single_fsrs = []
    for k, (cc, T) in enumerate(pick_single_user_cards(ev, off)):
        ps, durs, hist = eval_card(model, ev, off, sui, cc, T, a_dts)
        fps = eval_card_fsrs(sw, ev, off, cc, T, dts)
        single_items.append((hist, colors[k % len(colors)], "-", ps, durs))
        single_fsrs.append(fps)
    s_paths = save_trio(dts, args.max_days, single_items, args.out_dir, prefix=f"user{suid}_", legend_cols=1)
    s_fsrs_paths = save_fsrs_companion(dts, args.max_days, single_items, single_fsrs, args.out_dir, prefix=f"user{suid}_", legend_cols=1)

    print("Multi-user saved:", *m_paths, *m_fsrs_paths, p_overlay)
    print("Single-user saved:", *s_paths, *s_fsrs_paths)


if __name__ == "__main__":
    main()
