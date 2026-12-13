"""Red-team test: a spoofer who knows the detector edits their own messages to evade it.

Holds out 10 train days (2 per symbol), trains the v3 LightGBM setup on the rest, then rewrites
the raw message stream of each held-out day (ONLY rows of label-1 spoof orders), recomputes features
with day_features and re-scores. Book columns are left untouched (the market's reaction to the edited
orders is NOT re-simulated - an approximation).

    python redteam.py          # baseline + evasions
    python redteam.py --fix    # also retrain with evasion-augmented training days
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from detector.features import FEATURES_EXCLUDE, day_features
from train import PARAMS

DATA = Path(__file__).parent / "data"
TRAIN = DATA / "train"
CACHE = DATA / "train_features_v3.parquet"
OUT = DATA / "redteam.json"
TMP = Path(tempfile.gettempdir()) / "redteam_tmp"
TMP.mkdir(exist_ok=True)
SCEN = ["stagger", "wait", "smaller", "all"]
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)


files = pl.read_parquet(TRAIN / "files.parquet").sort("file_id")
labels = pl.read_parquet(TRAIN / "labels.parquet")
spoofs = labels.filter(pl.col("label") == 1).select("file_id", "order_id", "episode_id")
rng0 = np.random.default_rng(42)
HELD = []
for sym in sorted(files["symbol"].unique().to_list()):
    ids = files.filter(pl.col("symbol") == sym)["file_id"].to_list()
    HELD += list(rng0.choice(ids, 2, replace=False))
meta = {r["file_id"]: r for r in files.iter_rows(named=True)}


def evade(fid: str, scen: str) -> pl.DataFrame:
    """Return the day's message stream with the spoof orders' rows rewritten."""
    df = pl.read_parquet(TRAIN / "features" / f"{fid}.parquet").sort("seq")
    sp = spoofs.filter(pl.col("file_id") == fid)
    # k = order of each spoof within its episode, by first placement time
    first = (df.filter(pl.col("order_id").is_in(sp["order_id"].implode()) & (pl.col("msg_type") == "PLACE"))
               .group_by("order_id").agg(pl.col("seq").min().alias("s0")))
    sp = sp.join(first, on="order_id").with_columns(
        (pl.col("s0").rank("ordinal").over("episode_id") - 1).cast(pl.Int64).alias("k"))
    df = df.join(sp.select("order_id", "k"), on="order_id", how="left")
    is_sp = pl.col("k").is_not_null()
    mt = pl.col("msg_type")
    shift = pl.lit(0, dtype=pl.Int64)
    if scen in ("stagger", "all"):  # shift k-th layer's PLACE and CANCEL by k*1.5 s
        shift = shift + pl.when(is_sp & mt.is_in(["PLACE", "CANCEL", "AMEND"])).then(pl.col("k") * 1_500_000_000).otherwise(0)
    if scen in ("wait", "all"):     # cancel 5 s later
        shift = shift + pl.when(is_sp & (mt == "CANCEL")).then(5_000_000_000).otherwise(0)
    ts = pl.col("timestamp").cast(pl.Int64) + shift
    df = df.with_columns(ts.cast(pl.Datetime("ns")).alias("timestamp"))
    if scen in ("smaller", "all"):  # halve size (keep at least 1 lot)
        lot = int(meta[fid]["lot_size"])
        half = ((pl.col("size") // 2) // lot * lot).clip(lower_bound=lot)
        df = df.with_columns(pl.when(is_sp & mt.is_in(["PLACE", "CANCEL", "AMEND"])).then(half)
                             .otherwise(pl.col("size")).cast(df["size"].dtype).alias("size"))
    df = df.sort("timestamp", maintain_order=True).drop("k")
    return df.with_columns(pl.Series("seq", np.arange(df.height), dtype=df["seq"].dtype))


def feats_for(fid: str, scen: str | None) -> pl.DataFrame:
    m = meta[fid]
    if scen is None:
        path = TRAIN / "features" / f"{fid}.parquet"
    else:
        path = TMP / f"{fid}_{scen}.parquet"
        evade(fid, scen).write_parquet(path)
    X = day_features(str(path), fid, float(m["tick_size"]), int(m["lot_size"]))
    return X.join(labels.select("file_id", "order_id", "label"), on=["file_id", "order_id"], how="left"
                  ).with_columns(pl.col("label").fill_null(0))


def evaluate(X: pl.DataFrame, score: np.ndarray, k: int = 100) -> dict:
    d = X.select("file_id", "order_id", "label").with_columns(pl.Series("s", score))
    aps = {f: float(average_precision_score(g["label"], g["s"])) for (f,), g in d.group_by("file_id")
           if g["label"].sum() > 0}
    d = d.with_columns(pl.col("s").rank("ordinal", descending=True).over("file_id").alias("r"))
    ep = spoofs.join(d.select("file_id", "order_id", "r"), on=["file_id", "order_id"], how="inner")
    ep = ep.group_by("file_id", "episode_id").agg((pl.col("r").min() <= k).alias("hit"))
    return {"per_day_ap": float(np.mean(list(aps.values()))), "top100_episode_catch": float(ep["hit"].mean()),
            "episodes_caught": int(ep["hit"].sum()), "n_episodes": ep.height, "ap_by_day": aps}


def train(X: pl.DataFrame, feats: list[str], seed=0):
    y = X["label"].to_numpy()
    rng = np.random.default_rng(seed)
    keep = np.where((y == 1) | (rng.random(len(y)) < 0.2))[0]
    Xn = X[keep].select(feats).to_numpy().astype(np.float32)
    params = dict(PARAMS, num_leaves=31, min_data_in_leaf=200)
    return lgb.train(params, lgb.Dataset(Xn, y[keep]), 800)


def main():
    res = {"held_out_days": HELD, "held_out_symbols": [meta[f]["symbol"] for f in HELD],
           "note": ("Only rows of label-1 spoof orders are edited; rows re-sorted by timestamp (stable), seq reset. "
                    "Book columns NOT recomputed: the market's reaction to the edited orders is not re-simulated."),
           "scenarios": {}}
    C = pl.read_parquet(CACHE)
    feats = [c for c in C.columns if c not in FEATURES_EXCLUDE]
    trn = C.filter(~pl.col("file_id").is_in(HELD))
    log("train rows", trn.height, "feats", len(feats))
    model = train(trn, feats)
    log("model trained")
    held = {}
    for scen in [None] + SCEN:
        X = pl.concat([feats_for(f, scen) for f in HELD])
        held[scen] = X
        s = model.predict(X.select(feats).to_numpy().astype(np.float32))
        r = evaluate(X, s)
        res["scenarios"][scen or "baseline"] = r
        log(scen or "baseline", f"AP {r['per_day_ap']:.3f} catch {r['top100_episode_catch']:.3f} "
            f"({r['episodes_caught']}/{r['n_episodes']})")
        OUT.write_text(json.dumps(res, indent=1))

    if "--fix" in sys.argv:
        pool = sorted(set(files["file_id"]) - set(HELD))
        aug_days = list(np.random.default_rng(1).choice(pool, 20, replace=False))
        aug = []
        for i, f in enumerate(aug_days):  # each augmented day gets one evasion, cycling a,b,c,d
            Xa = feats_for(f, SCEN[i % 4])
            aug.append(Xa.with_columns(pl.lit(f + "_aug").alias("file_id")))
        log("augmented", len(aug_days), "days")
        model2 = train(pl.concat([trn.select(Xa.columns), pl.concat(aug)]), feats, seed=0)
        log("fix model trained")
        res["fix"] = {"augmented_days": aug_days, "augmentation": "each of 20 training days copied with one evasion "
                      "(cycling stagger/wait/smaller/all) and added as extra rows", "scenarios": {}}
        for scen in [None] + SCEN:
            X = held[scen]
            r = evaluate(X, model2.predict(X.select(feats).to_numpy().astype(np.float32)))
            res["fix"]["scenarios"][scen or "baseline"] = r
            log("fix", scen or "baseline", f"AP {r['per_day_ap']:.3f} catch {r['top100_episode_catch']:.3f}")
        OUT.write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
