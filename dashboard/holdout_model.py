"""Train a demo-only LightGBM model that has NEVER seen the last N train days, so the dashboard's
ground-truth precision on those days is honest (out-of-sample).

    python dashboard/holdout_model.py            # -> dashboard/model_holdout.txt + holdout_days.json
Uses the same feature names as detector/model.txt and the cached data/train_features.parquet.
Negatives are subsampled (25%) to keep it fast; ranking is unaffected by that.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
N_HOLD = 5
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=0)

t = time.time()
files = pl.read_parquet(ROOT / "data" / "train" / "files.parquet")
hold = files["file_id"].tail(N_HOLD).to_list()
feats = lgb.Booster(model_file=str(ROOT / "detector" / "model.txt")).feature_name()
cache = pl.scan_parquet(ROOT / "data" / "train_features.parquet")
have = set(cache.collect_schema().names())
feats = [f for f in feats if f in have]
rng = np.random.default_rng(0)
X = (cache.filter(~pl.col("file_id").is_in(hold)).select(feats + ["label"]).collect())
keep = (X["label"].to_numpy() == 1) | (rng.random(X.height) < 0.25)
X = X.filter(pl.Series(keep))
print(f"training on {X.height:,} rows, {len(feats)} features, holding out {hold}", flush=True)
m = lgb.train(PARAMS, lgb.Dataset(X.select(feats).to_numpy(), X["label"].to_numpy(), feature_name=feats), 400)
m.save_model(str(HERE / "model_holdout.txt"))
(HERE / "holdout_days.json").write_text(json.dumps(hold))
print(f"saved model_holdout.txt in {time.time() - t:.0f}s", flush=True)
