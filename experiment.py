"""Fast iteration: rebuild features (v2 cache), CV on all positives + a sample of negatives.

AP is a ranking metric, so training on subsampled negatives barely changes the ranking but is ~5x faster.
Validation folds are always scored on ALL their orders (true base rate).

    python experiment.py           # CV only
    python experiment.py --final   # also train on all data and save detector/model.txt
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold

from detector.features import FEATURES_EXCLUDE, split_features
from train import PARAMS, per_day_ap

DATA = Path(__file__).parent / "data"
CACHE = DATA / "train_features_v3.parquet"
MODEL = Path(__file__).parent / "detector" / "model.txt"
NEG_FRAC = 0.2
ROUNDS = 800


def load():
    if CACHE.exists():
        return pl.read_parquet(CACHE)
    X = split_features(str(DATA / "train"))
    labels = pl.read_parquet(DATA / "train" / "labels.parquet").select("file_id", "order_id", "label")
    X = X.join(labels, on=["file_id", "order_id"], how="left").with_columns(pl.col("label").fill_null(0))
    X.write_parquet(CACHE)
    return X


def main():
    t = time.time()
    X = load()
    feats = [c for c in X.columns if c not in FEATURES_EXCLUDE]
    print(f"features {X.shape} ({len(feats)} feats) in {time.time()-t:.0f}s", flush=True)
    Xn = X.select(feats).to_numpy().astype(np.float32)
    y = X["label"].to_numpy()
    groups = X["file_id"].to_numpy()
    rng = np.random.default_rng(0)

    params = dict(PARAMS, num_leaves=31, min_data_in_leaf=200)
    oof = np.zeros(len(y))
    folds = list(GroupKFold(n_splits=5).split(Xn, y, groups))
    if "--quick" in sys.argv:
        folds = folds[:1]
    for k, (tr, va) in enumerate(folds):
        keep = tr[(y[tr] == 1) | (rng.random(len(tr)) < NEG_FRAC)]
        m = lgb.train(params, lgb.Dataset(Xn[keep], y[keep]), ROUNDS)
        oof[va] = m.predict(Xn[va])
        print(f"fold {k}: per-day AP {per_day_ap(X[va], oof[va]):.4f}  ({time.time()-t:.0f}s)", flush=True)
    va_all = np.concatenate([va for _, va in folds]); print(f"CV per-day AP: {per_day_ap(X[va_all], oof[va_all]):.4f}", flush=True)
    X.select("file_id", "order_id", "label").with_columns(pl.Series("oof", oof)).write_parquet(DATA / "oof_v2.parquet")

    if "--final" in sys.argv:
        keep = np.where((y == 1) | (rng.random(len(y)) < NEG_FRAC))[0]
        m = lgb.train(params, lgb.Dataset(Xn[keep], y[keep], feature_name=feats), ROUNDS)
        m.save_model(str(MODEL))
        imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda x: -x[1])[:15]
        print("top features:", ", ".join(a for a, _ in imp))
        print(f"saved {MODEL} ({time.time()-t:.0f}s)")


if __name__ == "__main__":
    main()
