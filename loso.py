"""Leave-one-symbol-out: train on 4 instruments, test on the 5th (stand-in for the private test's unseen instrument).

    python loso.py   -> prints per-symbol per-day AP, writes data/loso.json
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from detector.features import FEATURES_EXCLUDE
from experiment import CACHE, NEG_FRAC, ROUNDS
from train import PARAMS, per_day_ap

DATA = Path(__file__).parent / "data"


def main():
    t = time.time()
    X = pl.read_parquet(CACHE)
    files = pl.read_parquet(DATA / "train" / "files.parquet").select("file_id", "symbol")
    X = X.join(files, on="file_id")
    import sys
    drop = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else set()
    feats = [c for c in X.columns if c not in FEATURES_EXCLUDE | {"symbol"} and not any(c.startswith(d) for d in drop)]
    print(f"{len(feats)} features, dropped prefixes: {sorted(drop)}")
    Xn = X.select(feats).to_numpy().astype(np.float32)
    y = X["label"].to_numpy()
    sym = X["symbol"].to_numpy()
    params = dict(PARAMS, num_leaves=31, min_data_in_leaf=200)
    rng = np.random.default_rng(0)
    res = {}
    for s in sorted(set(sym)):
        tr = np.where(sym != s)[0]
        va = np.where(sym == s)[0]
        keep = tr[(y[tr] == 1) | (rng.random(len(tr)) < NEG_FRAC)]
        m = lgb.train(params, lgb.Dataset(Xn[keep], y[keep]), ROUNDS)
        res[s] = per_day_ap(X[va], m.predict(Xn[va]))
        print(f"unseen {s}: per-day AP {res[s]:.4f}  ({time.time()-t:.0f}s)", flush=True)
    res["mean"] = float(np.mean(list(res.values())))
    print(f"mean unseen-symbol AP: {res['mean']:.4f}")
    (DATA / ("loso_drop.json" if drop else "loso.json")).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
