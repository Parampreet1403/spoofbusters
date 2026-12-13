"""Early-warning spoof detector: only information observable within H seconds of the PLACE message.

Horizons are built from the cached v3 features (data/train_features_v3.parquet):
  h0     strictly at placement: book state at the place row, size, time, same-timestamp placements.
  h0.05  + the +-0.05 s placement windows (observable at t+0.05 s) + "already finished by 0.05 s" censored life info.
  h0.5   same with 0.5 s windows (cumulative: includes the 0.05 windows too).
  h2     same with 2 s windows.
A +-w window around placement is fully observable at placement + w, so it is legal at horizon w.
Censored life info at horizon w: life_s is time to the order's LAST event, so if life_s <= w the whole life is
known at w (ended by cancel, never filled); otherwise we only know "still alive at w".

    python early_warning.py h0 5      # horizon, n_folds to run (of 5 GroupKFold folds)
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold

from train import PARAMS, per_day_ap

DATA = Path(__file__).parent / "data"
CACHE = DATA / "train_features_v3.parquet"
OUT = DATA / "early_warning.json"
NEG_FRAC = 0.2
ROUNDS = 800

H0 = ["dist_touch_ticks", "dist_opp_ticks", "spread_ticks", "level", "size_frac_level", "size_frac_depth",
      "depth_imbalance", "log_size_lots", "size_vs_median", "size_pct", "time_of_day", "is_bid",
      "same_ts_places", "rank_size_vs_median", "rank_dist_touch_ticks"]
HORIZONS = {"h0": 0.0, "h0.05": 0.05, "h0.5": 0.5, "h2": 2.0}


def build(X: pl.DataFrame, h: float) -> pl.DataFrame:
    cols = [pl.col(c) for c in H0]
    for w in (0.05, 0.5, 2.0):
        if w <= h:
            cols += [pl.col(f"same_side_places_{w}"), pl.col(f"opp_side_places_{w}"),
                     pl.col(f"same_side_place_vol_{w}"), pl.col(f"mid_move_after_place_{w}")]
    if h > 0:
        done = pl.col("life_s") <= h
        cols += [pl.min_horizontal(pl.col("life_s"), pl.lit(h)).alias("life_cens"),
                 done.cast(pl.Float64).alias("done_by_h"),
                 (done.cast(pl.Float64) * pl.col("ended_cancel")).alias("cancelled_by_h"),
                 (done.cast(pl.Float64) * pl.col("never_filled_cancel")).alias("nf_cancelled_by_h"),
                 (done.cast(pl.Float64) * pl.col("same_ts_cancels")).alias("same_ts_cancels_by_h")]
    return X.select(cols)


def topk_stats(X: pl.DataFrame, score: np.ndarray, k: int = 100) -> dict:
    lab = pl.read_parquet(DATA / "train" / "labels.parquet").filter(pl.col("label") == 1).select(
        "file_id", "order_id", "episode_id")
    d = X.select("file_id", "order_id", "label").with_columns(pl.Series("s", score))
    d = d.with_columns(pl.col("s").rank("ordinal", descending=True).over("file_id").alias("r"))
    top = d.filter(pl.col("r") <= k)
    prec = top.group_by("file_id").agg(pl.col("label").mean())["label"].mean()
    ep = lab.join(d.select("file_id", "order_id", "r"), on=["file_id", "order_id"], how="inner")
    ep = ep.group_by("file_id", "episode_id").agg((pl.col("r").min() <= k).alias("hit"))
    return {f"top{k}_precision": float(prec), f"top{k}_episode_catch": float(ep["hit"].mean()),
            "n_episodes": ep.height, "n_days": d["file_id"].n_unique()}


def main():
    name, nf = sys.argv[1], int(sys.argv[2])
    t = time.time()
    X = pl.read_parquet(CACHE)
    F = build(X, HORIZONS[name])
    feats = F.columns
    Xn = F.to_numpy().astype(np.float32)
    y = X["label"].to_numpy()
    rng = np.random.default_rng(0)
    params = dict(PARAMS, num_leaves=31, min_data_in_leaf=200)
    folds = list(GroupKFold(n_splits=5).split(Xn, y, X["file_id"].to_numpy()))[:nf]
    oof = np.zeros(len(y))
    res = {"horizon_s": HORIZONS[name], "features": feats, "folds": {}}
    for k, (tr, va) in enumerate(folds):
        keep = tr[(y[tr] == 1) | (rng.random(len(tr)) < NEG_FRAC)]
        m = lgb.train(params, lgb.Dataset(Xn[keep], y[keep], feature_name=feats), ROUNDS)
        oof[va] = m.predict(Xn[va])
        res["folds"][k] = per_day_ap(X[va], oof[va])
        print(f"{name} fold {k}: per-day AP {res['folds'][k]:.4f} ({time.time()-t:.0f}s)", flush=True)
        if k == 0:
            imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda x: -x[1])[:8]
            res["top_features_fold0"] = [a for a, _ in imp]
    va_all = np.concatenate([va for _, va in folds])
    res["cv_per_day_ap"] = per_day_ap(X[va_all], oof[va_all])
    res.update(topk_stats(X[va_all], oof[va_all]))
    print(json.dumps({k: v for k, v in res.items() if k != "features"}), flush=True)
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr[name] = res
    OUT.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
