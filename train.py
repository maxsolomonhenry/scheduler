"""Train the AIS model on the first N users and compare it with FSRS-6 after every epoch.

    caffeinate -i .venv/bin/python train.py --n-users 1000 --name bigger-1000

Builds any missing per-user cache shards first (see precompute.py), logs to wandb,
prints every evaluation, and saves a checkpoint per evaluation to checkpoints/<name>/.

Continue a run with a longer schedule (--epochs is the new total):

    .venv/bin/python train.py --resume checkpoints/<name>/epoch1step296726.pt --epochs 5 --cosine ... --name <new-name>
"""

import argparse
import copy
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import wandb
from tqdm import tqdm

from ais import AIS, ema_update, losses
from precompute import build_caches, shard_path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-users", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--z", type=int, default=64)
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1, help="stacked GRU layers; z is all layers' states concatenated")
    ap.add_argument("--ln", action="store_true", help="layer-norm z (no learned gain) and the latent model's prediction")
    ap.add_argument("--pre-norm", action="store_true", help="project + activate + layer-norm GRU inputs (and inter-layer states)")
    ap.add_argument("--gru-init", action="store_true", help="orthogonal GRU weights and update-gate bias = 1")
    ap.add_argument("--act", default="relu", choices=["relu", "silu"], help="hidden activation in heads and pre-norm projection")
    ap.add_argument("--head-ln", action="store_true", help="layer-norm hidden activations in obs and lat heads")
    ap.add_argument("--zp-mean", action="store_true", help="average zp MSE across latent dims instead of summing")
    ap.add_argument("--clip", type=float, default=0.0, help="max gradient norm clipping (0 = off)")
    ap.add_argument("--shuffle-cards", action=argparse.BooleanOptionalAction, default=True,
                    help="shuffle cards before length-sorting each epoch so batches mix users")
    ap.add_argument("--user-emb", type=int, default=0, help="per-user embedding size fed to the GRU (0 = off)")
    ap.add_argument("--user-heads", action="store_true", help="also pass user_emb directly into obs and lat heads")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="decoupled weight decay (AdamW); 0 = plain Adam")
    ap.add_argument("--cosine", action="store_true", help="cosine-decay the learning rate to 0 over all epochs")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--coef", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.975)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--eval-bs", type=int, default=1024, help="batch size for validation/test evaluation")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--evals-per-epoch", type=int, default=1, help="evaluations per epoch (mid-epoch uses --val-frac if < 1)")
    ap.add_argument("--val-frac", type=float, default=1.0,
                    help="fraction of users for fast mid-epoch proxy evals (< 1 tracks best.pt; end-of-epoch is always full)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None,
                    help="checkpoint to continue from; --epochs is the new total, architecture comes from the checkpoint")
    ap.add_argument("--wandb", default="online", choices=["online", "offline", "disabled"])
    return ap.parse_args()


def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:
        print(f"wandb error (ignored): {e!r}", flush=True)


class Cards:
    """All users' card sequences as flat per-event arrays; padded batches are built on demand.

    Events of one card are contiguous: card c spans [start[c], start[c] + length[c]).
    tr/te mark train/test target events (never the first event of a card).
    """

    def __init__(self, uids):
        cont, grade, tr, te, start, length, user, fsrs = [], [], [], [], [], [], [], []
        base = 0
        for i, u in enumerate(tqdm(uids, desc="load", mininterval=10)):
            d = np.load(shard_path(u))
            ev, off = d["events"], d["offsets"]
            cont.append(np.stack([np.log1p(ev[:, 0]), np.log1p(ev[:, 1] / 1000)], 1))
            grade.append((ev[:, 2] - 1).astype(np.int8))
            tgt, trn = d["is_target"].copy(), d["is_train"]
            tgt[off[:-1]] = False
            tr.append(tgt & trn)
            te.append(tgt & ~trn)
            start.append(off[:-1] + base)
            length.append(np.diff(off))
            user.append(np.full(len(off) - 1, i, np.int64))
            fsrs.append(d["fsrs"])
            base += len(ev)
        self.cont, self.grade = np.concatenate(cont), np.concatenate(grade)
        self.tr, self.te = np.concatenate(tr), np.concatenate(te)
        self.start, self.length, self.user = np.concatenate(start), np.concatenate(length), np.concatenate(user)
        self.fsrs = np.stack(fsrs)
        self.U = len(uids)

    def per_card(self, flags):
        return np.add.reduceat(flags.astype(np.int64), self.start)

    def cards_for(self, flags):
        return np.nonzero(self.per_card(flags) > 0)[0]

    def chunk_by_length(self, card_ids, bs, rng=None):
        """Sort cards by length and chunk into batches; shuffles cards first when rng is given."""
        if rng is not None:
            rng.shuffle(card_ids)
        card_ids = card_ids[np.argsort(self.length[card_ids], kind="stable")]
        return [card_ids[i:i + bs] for i in range(0, len(card_ids), bs)]

    def batches(self, flags, bs, rng=None):
        """Cards with at least one flagged event, sorted by length (stable) and chunked."""
        return self.chunk_by_length(self.cards_for(flags), bs, rng=rng)

    def batch(self, idx):
        s, n = self.start[idx], self.length[idx]
        ar = np.arange(n.max())
        valid = ar < n[:, None]
        pos = np.where(valid, s[:, None] + ar, 0)
        x = np.zeros((*pos.shape, 6), np.float32)
        x[..., :2] = self.cont[pos] * valid[..., None]
        bi, ti = np.nonzero(valid)
        x[bi, ti, 2 + self.grade[pos[bi, ti]]] = 1
        tr = (self.tr[pos] & valid)[:, 1:]
        te = (self.te[pos] & valid)[:, 1:]
        return (torch.from_numpy(x), torch.from_numpy(tr).float(), torch.from_numpy(te).float(),
                torch.from_numpy(self.user[idx]))

    def per_user(self, flags, values=None):
        v = flags if values is None else flags & values
        return np.bincount(self.user, weights=self.per_card(v), minlength=self.U)


def prefetch(cards, index_list):
    """Yield cards.batch(idx) for each idx, building the next batch in a background thread."""
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(cards.batch, index_list[0])
        for idx in index_list[1:]:
            b = fut.result()
            fut = ex.submit(cards.batch, idx)
            yield b
        yield fut.result()


def load_data(n_users, workers):
    uids = build_caches(n_users, workers)
    return uids, Cards(uids)


def per_user_baseline(cards):
    y = cards.grade > 0
    tr_n, tr_y = cards.per_user(cards.tr), cards.per_user(cards.tr, y)
    te_n, te_y = cards.per_user(cards.te), cards.per_user(cards.te, y)
    p = np.clip(tr_y / np.maximum(tr_n, 1), 1e-4, 1 - 1e-4)
    te_bce = -(te_y * np.log(p) + (te_n - te_y) * np.log(1 - p))
    return torch.tensor(te_bce, dtype=torch.float32), torch.tensor(te_n, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, target, cards, test_batches, device, zp_mean=False):
    sums, cnt = torch.zeros(3, cards.U, device=device), torch.zeros(cards.U, device=device)
    for b in prefetch(cards, test_batches):
        x, _, m, u = (t.to(device) for t in b)
        ls = losses(model, target, x, u, zp_mean=zp_mean)
        uu = u[:, None].expand_as(m).flatten()
        for k, l in enumerate(ls):
            sums[k].index_add_(0, uu, (l * m).flatten())
        cnt.index_add_(0, uu, m.flatten())
    return sums.cpu(), cnt.cpu()


def scores(s, n, has):
    return (s[has].sum() / n[has].sum()).item(), (s[has] / n[has]).mean().item()


def main():
    args = parse_args()
    name = args.name or f"z{args.z}-h{args.h}-u{args.n_users}"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        arch_defaults = {"n_users": 1000, "z": 64, "h": 128, "layers": 1, "ln": False,
                         "pre_norm": False, "gru_init": False, "act": "relu", "head_ln": False,
                         "user_emb": 0, "user_heads": False}
        for k, dflt in arch_defaults.items():
            val = ckpt["args"].get(k, dflt)
            if getattr(args, k) != val:
                print(f"--{k.replace('_', '-')} {getattr(args, k)} -> {val} (from checkpoint)", flush=True)
                setattr(args, k, val)

    uids, cards = load_data(args.n_users, args.workers)
    U = len(uids)
    if ckpt is not None and list(ckpt["uids"]) != list(uids):
        raise SystemExit("checkpoint was trained on a different user list")
    f_sum = torch.tensor(cards.fsrs[:, 0], dtype=torch.float32)
    f_n = torch.tensor(cards.fsrs[:, 1], dtype=torch.float32)

    te_bce, te_n = per_user_baseline(cards)
    if not torch.equal(te_n, f_n):
        raise SystemExit("FSRS results and GRU data disagree on test reviews; rebuild the caches.")
    has = te_n > 0
    base = scores(te_bce, te_n, has)
    fsrs = scores(f_sum, f_n, has)

    train_cards = cards.cards_for(cards.tr)
    train_batches = None if args.shuffle_cards else cards.chunk_by_length(train_cards, args.bs)
    test_cards = cards.cards_for(cards.te)
    test_batches = cards.chunk_by_length(test_cards, args.eval_bs)
    n_train, n_test = len(train_cards), len(test_cards)
    n_batches = (n_train + args.bs - 1) // args.bs
    print(f"{U} users, {n_train} train cards, {n_test} test cards, {len(cards.cont)} events", flush=True)
    print(f"AVG    pooled {base[0]:.4f}  user_avg {base[1]:.4f}", flush=True)
    print(f"FSRS-6 pooled {fsrs[0]:.4f}  user_avg {fsrs[1]:.4f}", flush=True)

    val_batches, val_has, val_fsrs = None, None, None
    if args.val_frac < 1.0 and args.evals_per_epoch > 1:
        valid_u = np.nonzero(has.numpy())[0]
        n_val = max(1, round(len(valid_u) * args.val_frac))
        val_u = np.random.default_rng(0).choice(valid_u, size=n_val, replace=False)
        val_has = torch.zeros(U, dtype=torch.bool)
        val_has[val_u] = True
        val_cards = test_cards[val_has.numpy()[cards.user[test_cards]]]
        val_batches = cards.chunk_by_length(val_cards, args.eval_bs)
        val_fsrs = scores(f_sum, f_n, val_has)
        print(f"VAL    {n_val} users ({len(val_cards)} test cards)  FSRS-6 pooled {val_fsrs[0]:.4f}  user_avg {val_fsrs[1]:.4f}", flush=True)

    tx = cards.cont[cards.tr].astype(np.float64)
    model = AIS(torch.tensor(tx.mean(0), dtype=torch.float32), torch.tensor(tx.std(0, ddof=1), dtype=torch.float32),
                z=args.z, h=args.h, n_users=U, d_u=args.user_emb, layers=args.layers, ln=args.ln,
                pre_norm=args.pre_norm, act=args.act, head_ln=args.head_ln, gru_init=args.gru_init,
                u_heads=args.user_heads).to(device)
    target = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    step = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        target.load_state_dict(ckpt["target"])
        step = ckpt["step"]
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
            for g in opt.param_groups:
                g["lr"], g["weight_decay"] = args.lr, args.wd
        else:
            print("checkpoint has no optimizer state; Adam starts fresh", flush=True)
        del ckpt
    # cosine decay to 0 over all epochs, in closed form so a resumed run picks up mid-schedule
    for g in opt.param_groups:
        g["initial_lr"] = args.lr
    total = args.epochs * n_batches
    sched = (torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)),
                                               last_epoch=step - 1)
             if args.cosine else None)
    del tx

    try:
        wandb.init(project="scheduler", name=name, config=vars(args) | {"n_users_kept": U}, mode=args.wandb)
    except Exception as e:
        print(f"wandb init failed, continuing without it: {e!r}", flush=True)
        wandb.init(mode="disabled")
    safe(wandb.summary.update, {"baseline/bce": base[0], "baseline/bce_user_avg": base[1],
                                "fsrs/bce": fsrs[0], "fsrs/bce_user_avg": fsrs[1]})

    ckpt_dir = f"checkpoints/{name}"
    os.makedirs(ckpt_dir, exist_ok=True)

    best_val, best_step = float("inf"), -1
    best_path = f"{ckpt_dir}/best.pt"

    def score_eval(sums, cnt, mask, fsrs_ref, prefix, epoch):
        bce_p, bce_u = scores(sums[0], cnt, mask)
        g = sums[0][mask] / cnt[mask]
        f = f_sum[mask] / f_n[mask]
        return {"epoch": epoch,
                f"{prefix}/bce": bce_p, f"{prefix}/bce_user_avg": bce_u,
                f"{prefix}/mse": scores(sums[1], cnt, mask)[0], f"{prefix}/zp": scores(sums[2], cnt, mask)[0],
                f"{prefix}/win_rate_vs_fsrs": (g < f).float().mean().item(),
                f"{prefix}/gap_to_fsrs_user_avg": bce_u - fsrs_ref[1]}

    def save_ckpt(path, epoch, log):
        torch.save({"model": model.state_dict(), "target": target.state_dict(), "opt": opt.state_dict(),
                    "args": vars(args), "uids": uids, "epoch": epoch, "step": step, "metrics": log}, path)

    def eval_and_save(epoch, tag, t0, proxy=False):
        nonlocal best_val, best_step
        if proxy and val_batches is not None:
            sums, cnt = evaluate(model, target, cards, val_batches, device, zp_mean=args.zp_mean)
            log = score_eval(sums, cnt, val_has, val_fsrs, "val", epoch)
            safe(wandb.log, log, step=step)
            is_best = log["val/bce_user_avg"] < best_val
            if is_best:
                best_val, best_step = log["val/bce_user_avg"], step
                save_ckpt(best_path, epoch, log)
            mark = " *best*" if is_best else ""
            tqdm.write(f"{tag} ({time.time() - t0:.0f}s) " + " ".join(f"{k}={v:.4f}" for k, v in log.items() if k != "epoch") + mark)
            return

        sums, cnt = evaluate(model, target, cards, test_batches, device, zp_mean=args.zp_mean)
        log = score_eval(sums, cnt, has, fsrs, "test", epoch)
        if val_has is not None:
            val_u = scores(sums[0], cnt, val_has)[1]
            if val_u < best_val:
                best_val, best_step = val_u, step
                save_ckpt(best_path, epoch, log)
        safe(wandb.log, log, step=step)
        tqdm.write(f"{tag} ({time.time() - t0:.0f}s) " + " ".join(f"{k}={v:.4f}" for k, v in log.items() if k != "epoch"))
        save_ckpt(f"{ckpt_dir}/{tag.replace(' ', '')}.pt", epoch, log)

    mid_evals = {round(n_batches * k / args.evals_per_epoch) for k in range(1, args.evals_per_epoch)}

    # a resumed run finishes its partial epoch on a fresh shuffle, skipping as many batches as were done
    start_epoch, skip = divmod(step, n_batches)
    if step:
        print(f"resuming at step {step}: epoch {start_epoch}, batch {skip}/{n_batches}, "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
    acc = torch.zeros(4, device=device)
    gn_acc, gn_n = torch.zeros((), device=device), 0
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        if args.shuffle_cards:
            train_batches = cards.chunk_by_length(train_cards, args.bs, rng=rng)
        random.shuffle(train_batches)
        first = skip if epoch == start_epoch else 0
        for i, (x, m, _, u) in enumerate(tqdm(prefetch(cards, train_batches[first:]), total=n_batches, initial=first,
                                              desc=f"epoch {epoch}", mininterval=30), start=first):
            if i in mid_evals and i != first:
                eval_and_save(epoch, f"epoch {epoch} step {step}", t0, proxy=True)
            x, m = x.to(device), m.to(device)
            bce, mse, zp = losses(model, target, x, u.to(device), zp_mean=args.zp_mean)
            loss = ((bce + args.w * mse + args.coef * zp) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            if args.clip > 0:
                gn_acc = gn_acc + torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).detach()
                gn_n += 1
            opt.step()
            if sched is not None:
                sched.step()
            ema_update(target, model, args.tau)
            acc = acc + torch.stack([(bce * m).sum(), (mse * m).sum(), (zp * m).sum(), m.sum()]).detach()
            if step % args.log_every == 0:
                b, ms, zz = (acc[:3] / acc[3]).tolist()
                entry = {"train/bce": b, "train/mse": ms, "train/zp": zz,
                         "train/loss": b + args.w * ms + args.coef * zz,
                         "train/lr": opt.param_groups[0]["lr"]}
                if gn_n:
                    entry["train/grad_norm"] = (gn_acc / gn_n).item()
                    gn_acc, gn_n = torch.zeros((), device=device), 0
                safe(wandb.log, entry, step=step)
                acc = torch.zeros(4, device=device)
            step += 1

        eval_and_save(epoch, f"epoch {epoch}", t0, proxy=False)

    if val_batches is not None and os.path.exists(best_path) and best_step != step:
        t0 = time.time()
        bckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(bckpt["model"])
        target.load_state_dict(bckpt["target"])
        sums, cnt = evaluate(model, target, cards, test_batches, device, zp_mean=args.zp_mean)
        full_log = score_eval(sums, cnt, has, fsrs, "test", bckpt["epoch"])
        bckpt["full_metrics"] = full_log
        torch.save(bckpt, best_path)
        safe(wandb.summary.update, {f"best/{k}": v for k, v in full_log.items() if k != "epoch"} | {"best/step": best_step})
        tqdm.write(f"best (step {best_step}, full test, {time.time() - t0:.0f}s) " +
                   " ".join(f"{k}={v:.4f}" for k, v in full_log.items() if k != "epoch"))

    safe(wandb.finish)


if __name__ == "__main__":
    main()
