"""Build features for train, cross-validate by day (GroupKFold on file_id), train the final model.

    python train.py            # features (cached) + CV + final model -> detector/model.txt
"""
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from detector.features import FEATURES_EXCLUDE, split_features

DATA = Path(__file__).parent / "data"
CACHE = DATA / "train_features.parquet"
MODEL = Path(__file__).parent / "detector" / "model.txt"

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=0)
ROUNDS = 600


def per_day_ap(df: pl.DataFrame, score: np.ndarray) -> float:
    d = df.select("file_id", "label").with_columns(pl.Series("score", score))
    aps = [average_precision_score(g["label"], g["score"])
           for _, g in d.group_by("file_id") if g["label"].sum() > 0]
    return float(np.mean(aps))


def main():
    t = time.time()
    if CACHE.exists():
        X = pl.read_parquet(CACHE)
    else:
        X = split_features(str(DATA / "train"))
        labels = pl.read_parquet(DATA / "train" / "labels.parquet").select("file_id", "order_id", "label")
        X = X.join(labels, on=["file_id", "order_id"], how="left").with_columns(pl.col("label").fill_null(0))
        X.write_parquet(CACHE)
    print(f"features: {X.shape}, spoof rate {X['label'].mean():.4%}, {time.time()-t:.0f}s", flush=True)

    feats = [c for c in X.columns if c not in FEATURES_EXCLUDE]
    Xn = X.select(feats).to_numpy()
    y = X["label"].to_numpy()
    groups = X["file_id"].to_numpy()

    oof = np.zeros(len(y))
    for k, (tr, va) in enumerate(GroupKFold(n_splits=5).split(Xn, y, groups)):
        m = lgb.train(PARAMS, lgb.Dataset(Xn[tr], y[tr]), ROUNDS)
        oof[va] = m.predict(Xn[va])
        print(f"fold {k}: per-day AP {per_day_ap(X[va], oof[va]):.4f}", flush=True)
    print(f"CV per-day AP: {per_day_ap(X, oof):.4f}", flush=True)

    m = lgb.train(PARAMS, lgb.Dataset(Xn, y, feature_name=feats), ROUNDS)
    m.save_model(str(MODEL))
    imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda x: -x[1])[:15]
    print("top features:", ", ".join(f"{a}" for a, _ in imp))
    print(f"saved {MODEL} in {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
