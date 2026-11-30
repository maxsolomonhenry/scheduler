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
    ap.add_argument("--user-emb", type=int, default=0, help="per-user embedding size fed to the GRU (0 = off)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="decoupled weight decay (AdamW); 0 = plain Adam")
    ap.add_argument("--cosine", action="store_true", help="cosine-decay the learning rate to 0 over all epochs")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--coef", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.975)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--evals-per-epoch", type=int, default=1, help="test evaluations (and checkpoints) per epoch")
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

    def batches(self, flags, bs):
        """Cards with at least one flagged event, sorted by length (stable) and chunked."""
        cards = np.nonzero(self.per_card(flags) > 0)[0]
        cards = cards[np.argsort(self.length[cards], kind="stable")]
        return [cards[i:i + bs] for i in range(0, len(cards), bs)]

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
def evaluate(model, target, cards, test_batches, device):
    sums, cnt = torch.zeros(3, cards.U, device=device), torch.zeros(cards.U, device=device)
    for b in prefetch(cards, test_batches):
        x, _, m, u = (t.to(device) for t in b)
        ls = losses(model, target, x, u)
        uu = u[:, None].expand_as(m).flatten()
        for k, l in enumerate(ls):
            sums[k].index_add_(0, uu, (l * m).flatten())
        cnt.index_add_(0, uu, m.flatten())
    return sums.cpu(), cnt.cpu()


def scores(s, n, has):
    return (s.sum() / n.sum()).item(), (s[has] / n[has]).mean().item()


def main():
    args = parse_args()
    name = args.name or f"z{args.z}-h{args.h}-u{args.n_users}"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        for k in ("n_users", "z", "h", "layers", "ln", "user_emb"):
            if getattr(args, k) != ckpt["args"][k]:
                print(f"--{k.replace('_', '-')} {getattr(args, k)} -> {ckpt['args'][k]} (from checkpoint)", flush=True)
                setattr(args, k, ckpt["args"][k])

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

    train_batches = cards.batches(cards.tr, args.bs)
    test_batches = cards.batches(cards.te, args.bs)
    n_train, n_test = sum(map(len, train_batches)), sum(map(len, test_batches))
    print(f"{U} users, {n_train} train cards, {n_test} test cards, {len(cards.cont)} events", flush=True)
    print(f"AVG    pooled {base[0]:.4f}  user_avg {base[1]:.4f}", flush=True)
    print(f"FSRS-6 pooled {fsrs[0]:.4f}  user_avg {fsrs[1]:.4f}", flush=True)

    tx = cards.cont[cards.tr].astype(np.float64)
    model = AIS(torch.tensor(tx.mean(0), dtype=torch.float32), torch.tensor(tx.std(0, ddof=1), dtype=torch.float32),
                z=args.z, h=args.h, n_users=U, d_u=args.user_emb, layers=args.layers, ln=args.ln).to(device)
    target = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n_batches = len(train_batches)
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

    def eval_and_save(epoch, tag, t0):
        sums, cnt = evaluate(model, target, cards, test_batches, device)
        bce_p, bce_u = scores(sums[0], cnt, has)
        g = sums[0][has] / cnt[has]
        f = f_sum[has] / f_n[has]
        log = {"epoch": epoch,
               "test/bce": bce_p, "test/bce_user_avg": bce_u,
               "test/mse": scores(sums[1], cnt, has)[0], "test/zp": scores(sums[2], cnt, has)[0],
               "test/win_rate_vs_fsrs": (g < f).float().mean().item(),
               "test/gap_to_fsrs_user_avg": bce_u - fsrs[1]}
        safe(wandb.log, log, step=step)
        tqdm.write(f"{tag} ({time.time() - t0:.0f}s) " + " ".join(f"{k}={v:.4f}" for k, v in log.items() if k != "epoch"))
        torch.save({"model": model.state_dict(), "target": target.state_dict(), "opt": opt.state_dict(),
                    "args": vars(args), "uids": uids, "epoch": epoch, "step": step, "metrics": log},
                   f"{ckpt_dir}/{tag.replace(' ', '')}.pt")

    mid_evals = {round(n_batches * k / args.evals_per_epoch) for k in range(1, args.evals_per_epoch)}

    # a resumed run finishes its partial epoch on a fresh shuffle, skipping as many batches as were done
    start_epoch, skip = divmod(step, n_batches)
    if step:
        print(f"resuming at step {step}: epoch {start_epoch}, batch {skip}/{n_batches}, "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
    acc = torch.zeros(4, device=device)
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        random.shuffle(train_batches)
        first = skip if epoch == start_epoch else 0
        for i, (x, m, _, u) in enumerate(tqdm(prefetch(cards, train_batches[first:]), total=n_batches, initial=first,
                                              desc=f"epoch {epoch}", mininterval=30), start=first):
            if i in mid_evals and i != first:
                eval_and_save(epoch, f"epoch {epoch} step {step}", t0)
            x, m = x.to(device), m.to(device)
            bce, mse, zp = losses(model, target, x, u.to(device))
            loss = ((bce + args.w * mse + args.coef * zp) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            ema_update(target, model, args.tau)
            acc = acc + torch.stack([(bce * m).sum(), (mse * m).sum(), (zp * m).sum(), m.sum()]).detach()
            if step % args.log_every == 0:
                b, ms, zz = (acc[:3] / acc[3]).tolist()
                safe(wandb.log, {"train/bce": b, "train/mse": ms, "train/zp": zz,
                                 "train/loss": b + args.w * ms + args.coef * zz,
                                 "train/lr": opt.param_groups[0]["lr"]}, step=step)
                acc = torch.zeros(4, device=device)
            step += 1

        eval_and_save(epoch, f"epoch {epoch}", t0)

    safe(wandb.finish)


if __name__ == "__main__":
    main()
