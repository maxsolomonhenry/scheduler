"""Build per-user cache shards in parallel.

    python precompute.py --n-users 2000

Each kept user gets data/cache/users_days/{uid}.npz holding the user's card sequences as flat
arrays (events, card offsets, is_target, is_train) plus their FSRS-6 test result (BCE sum, count).
Users the loader rejects get an empty {uid}.skip marker. Workers write their own shards, so the
main process never holds all users at once. Users found in the older single-file caches
(seqs_days_{n}.pt + fsrs6_{n}.pt) are converted instead of recomputed.
"""

import argparse
import glob
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, "ext/srs-benchmark")

import numpy as np
import torch

DATA = "data/anki-revlogs-10k"
CACHE = "data/cache"
SHARDS = f"{CACHE}/users_days"


def build_sequences(df):
    seqs = []
    for _, card in df.groupby("card_id", sort=False):
        last = card.iloc[-1]
        cur = np.array([[last.delta_t, last.duration, last.rating]], dtype=np.float32)
        events = np.concatenate([last.tensor.numpy(), cur])
        T = len(events)
        pos = card.tensor.map(len).to_numpy()
        is_target = np.zeros(T, bool)
        is_target[pos] = True
        is_train = np.zeros(T, bool)
        is_train[pos] = card.is_train.to_numpy()
        seqs.append(dict(events=events, is_target=is_target, is_train=is_train))
    return seqs


def shard_path(uid):
    return f"{SHARDS}/{uid}.npz"


def skip_path(uid):
    return f"{SHARDS}/{uid}.skip"


def write_shard(uid, seqs, fsrs):
    lens = [len(s["events"]) for s in seqs]
    tmp = f"{SHARDS}/{uid}.tmp.npz"
    np.savez(tmp,
             events=np.concatenate([s["events"] for s in seqs]).astype(np.float32),
             offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
             is_target=np.concatenate([s["is_target"] for s in seqs]),
             is_train=np.concatenate([s["is_train"] for s in seqs]),
             fsrs=np.array(fsrs, dtype=np.float64))
    os.replace(tmp, shard_path(uid))


def write_skip(uid):
    open(skip_path(uid), "w").close()


def _init_worker():
    global gru_loader, fsrs_loader
    torch.set_num_threads(1)
    from config import load_config
    from data_loader import UserDataLoader

    gru_loader = UserDataLoader(load_config(custom_args_list=["--algo", "GRU", "--duration", "--data", DATA]))
    fsrs_loader = UserDataLoader(load_config(custom_args_list=["--algo", "FSRS-6", "--data", DATA]))


def fsrs_user(uid):
    from fsrs_optimizer import Collection, DEFAULT_PARAMETER, Trainer, power_forgetting_curve

    f = fsrs_loader.load_user_data(uid)
    is_train = f.review_th <= f.review_th.quantile(0.8)
    tr, te = f[is_train].copy(), f[~is_train].copy()
    if te.empty:
        return 0.0, 0
    try:
        w = Trainer(tr, None, list(DEFAULT_PARAMETER)).train(verbose=False)
    except ValueError:
        w = list(DEFAULT_PARAMETER)
    s, _ = Collection(w).batch_predict(te)
    p = power_forgetting_curve(te.delta_t.to_numpy(), np.array(s), -w[20])
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = te.y.to_numpy()
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()), len(y)


def process_user(uid):
    try:
        udf = gru_loader.load_user_data(uid)
    except ValueError:
        write_skip(uid)
        return uid, False
    udf["is_train"] = udf.review_th <= udf.review_th.quantile(0.8)
    seqs = build_sequences(udf)
    if not seqs:
        write_skip(uid)
        return uid, False
    write_shard(uid, seqs, fsrs_user(uid))
    return uid, True


def all_user_ids():
    return sorted(int(p.split("=")[-1]) for p in glob.glob(f"{DATA}/revlogs/user_id=*")
                  if os.path.exists(f"{p}/data.parquet"))


def done(uid):
    return os.path.exists(shard_path(uid)) or os.path.exists(skip_path(uid))


def convert_legacy(wanted):
    """Write shards for wanted users found in the old seqs_days_{n}.pt / fsrs6_{n}.pt caches."""
    fsrs = {}
    for path in glob.glob(f"{CACHE}/fsrs6_*.pt"):
        fsrs.update(torch.load(path, weights_only=False))
    files = sorted(glob.glob(f"{CACHE}/seqs_days_*.pt"),
                   key=lambda p: -int(re.search(r"_(\d+)\.pt$", p).group(1)))
    for path in files:
        need = {u for u in wanted if not done(u) and u in fsrs}
        if not need:
            break
        seqs = torch.load(path, weights_only=False)["seqs"]
        hit = [u for u in seqs if u in need]
        for u in hit:
            write_shard(u, seqs[u], fsrs[u])
        print(f"converted {len(hit)} users from {os.path.basename(path)}", flush=True)
        del seqs


def build_caches(n_users, workers=8):
    """Make sure the first n_users users have a shard or skip marker; return the kept user ids."""
    os.makedirs(SHARDS, exist_ok=True)
    user_ids = all_user_ids()[:n_users]
    if any(not done(u) for u in user_ids):
        convert_legacy(set(user_ids))
    todo = [u for u in user_ids if not done(u)]
    print(f"{len(user_ids)} users: {len(user_ids) - len(todo)} cached, {len(todo)} to process", flush=True)

    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
            futures = [ex.submit(process_user, u) for u in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if i % 25 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)

    return [u for u in user_ids if os.path.exists(shard_path(u))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-users", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    kept = build_caches(args.n_users, args.workers)
    print(f"{len(kept)} users kept", flush=True)
