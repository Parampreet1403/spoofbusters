"""Episode-level PoC: snapback, opposite-trade->cancel timing, cancel-clusters. Compare v3 vs v3+new on fold 0 (--quick setup).

    python episode_poc.py
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold

from detector.features import FEATURES_EXCLUDE
from train import PARAMS, per_day_ap

DATA = Path(__file__).parent / "data"
NS = 1_000_000_000
BIG = 1e4


def day_new(file_id, tick):
    df = pl.read_parquet(DATA / "train" / "features" / f"{file_id}.parquet",
                         columns=["seq", "timestamp", "msg_type", "side", "size", "order_id", "bid_price_1", "ask_price_1"]).sort("seq")
    ts = df["timestamp"].cast(pl.Int64).to_numpy()
    mt = df["msg_type"].to_numpy()
    side = df["side"].to_numpy().astype(np.int64)
    size = df["size"].to_numpy().astype(np.float64)
    b = pl.Series(df["bid_price_1"].cast(pl.Float64)).fill_nan(None).forward_fill().backward_fill().to_numpy()
    a = pl.Series(df["ask_price_1"].cast(pl.Float64)).fill_nan(None).forward_fill().backward_fill().to_numpy()
    mid = (a + b) / 2

    places = df.filter(pl.col("msg_type") == "PLACE")
    med = float(places["size"].median() or 1.0)
    first = places.group_by("order_id", maintain_order=True).agg(
        pl.col("timestamp").first().cast(pl.Int64).alias("pts"), pl.col("side").first().cast(pl.Int64).alias("oside"),
        pl.col("size").first().cast(pl.Float64).alias("osize"))
    ev = df.filter(pl.col("order_id").is_in(first["order_id"].implode())).group_by("order_id").agg(
        pl.col("timestamp").max().cast(pl.Int64).alias("ets"),
        (pl.col("msg_type") == "TRADE").sum().alias("n_trade"),
        pl.col("msg_type").sort_by("seq").last().alias("last_type"))
    o = first.join(ev, on="order_id", how="left")
    pts, ets = o["pts"].to_numpy(), o["ets"].to_numpy()
    s, q = o["oside"].to_numpy(), o["osize"].to_numpy()
    f = {}

    # (a) snapback: positive = mid moves against the order's side after its end
    def mid_at(t):
        return mid[np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1)]
    m0 = mid_at(ets)
    for h, nm in ((0.5, "05"), (2, "2"), (10, "10")):
        f[f"snap_{nm}s"] = -s * (mid_at(ets + int(h * NS)) - m0) / tick

    # (b) last trade before cancel: opposite-side resting (side==-s) and own-side resting (side==s, aggressor sold into us)
    is_tr = mt == "TRADE"
    for kind, sgn in (("opp", -1), ("own", 1)):
        t_last = np.full(len(o), BIG)
        vol1 = np.zeros(len(o))
        for sd in (1, -1):
            msk = is_tr & (side == sgn * sd)
            tt, cv = ts[msk], np.concatenate([[0.0], np.cumsum(size[msk])])
            idx = np.where(s == sd)[0]
            if len(tt) == 0 or len(idx) == 0:
                continue
            j = np.searchsorted(tt, ets[idx], side="right")
            last = tt[np.clip(j - 1, 0, len(tt) - 1)]
            ok = (j > 0) & (last >= pts[idx])
            t_last[idx] = np.where(ok, (ets[idx] - last) / NS, BIG)
            j0 = np.searchsorted(tt, ets[idx] - NS, side="left")
            vol1[idx] = (cv[j] - cv[j0]) / np.maximum(q[idx], 1)
        f[f"t_{kind}_trade_to_end"] = t_last
        f[f"{kind}_vol1s_rel"] = vol1

    # (c) cancel clusters: same side, never filled, cancelled; consecutive cancels within 20ms and placed within 2s
    cl = np.arange(len(o)) + 10_000_000  # singleton ids
    cand = (o["n_trade"].to_numpy() == 0) & (o["last_type"].to_numpy() == "CANCEL")
    nxt = 0
    for sd in (1, -1):
        idx = np.where(cand & (s == sd))[0]
        idx = idx[np.argsort(ets[idx], kind="stable")]
        if len(idx) == 0:
            continue
        new = np.ones(len(idx), bool)
        new[1:] = (np.diff(ets[idx]) > 20_000_000) | (np.abs(np.diff(pts[idx])) > 2 * NS)
        cid = np.cumsum(new) + nxt
        nxt = cid[-1] + 1
        cl[idx] = cid
    tmp = pl.DataFrame({"cl": cl, "q": q, "snap": f["snap_2s"], "topp": f["t_opp_trade_to_end"], "town": f["t_own_trade_to_end"]})
    agg = tmp.group_by("cl").agg(pl.len().alias("cl_n"), (pl.col("q").sum() / med).alias("cl_size_rel"),
                                 pl.col("snap").max().alias("cl_max_snap2"), pl.col("topp").min().alias("cl_min_topp"),
                                 pl.col("town").min().alias("cl_min_town"))
    tmp = tmp.join(agg, on="cl", how="left", maintain_order="left")
    out = pl.DataFrame({"file_id": [file_id] * len(o), "order_id": o["order_id"], "cluster": cl.astype(np.int64), **f})
    return out.with_columns(tmp.select("cl_n", "cl_size_rel", "cl_max_snap2", "cl_min_topp", "cl_min_town"))


def main():
    t = time.time()
    files = pl.read_parquet(DATA / "train" / "files.parquet")
    parts = []
    for i, r in enumerate(files.iter_rows(named=True)):
        parts.append(day_new(r["file_id"], r["tick_size"]))
        if i % 10 == 0:
            print(f"day {i} {time.time()-t:.0f}s", flush=True)
    N = pl.concat(parts)
    X = pl.read_parquet(DATA / "train_features_v3.parquet")
    v3 = [c for c in X.columns if c not in FEATURES_EXCLUDE]
    nkey = N.select(pl.col("file_id"), pl.col("order_id").cast(X["order_id"].dtype), pl.exclude("file_id", "order_id"))
    X = X.join(nkey, on=["file_id", "order_id"], how="left", maintain_order="left")
    print("unmatched:", X["cluster"].null_count(), flush=True)
    new = [c for c in N.columns if c not in ("file_id", "order_id", "cluster")]
    y = X["label"].to_numpy()
    groups = X["file_id"].to_numpy()
    tr, va = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))[0]
    rng = np.random.default_rng(0)
    keep = tr[(y[tr] == 1) | (rng.random(len(tr)) < 0.2)]
    params = dict(PARAMS, num_leaves=31, min_data_in_leaf=200)
    res = {"n_days": files.height, "new_features": new}
    for name, feats in (("A_v3", v3), ("B_v3_plus_episode", v3 + new)):
        Xn = X.select(feats).to_numpy().astype(np.float32)
        m = lgb.train(params, lgb.Dataset(Xn[keep], y[keep], feature_name=feats), 800)
        sc = m.predict(Xn[va])
        res[name] = per_day_ap(X[va], sc)
        print(name, res[name], f"{time.time()-t:.0f}s", flush=True)
        if name.startswith("B"):
            imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda x: -x[1])
            rank = {f: i + 1 for i, (f, _) in enumerate(imp)}
            res["B_new_feature_gain_rank"] = {f: [rank[f], float(g)] for f, g in imp if f in new}
            res["B_top15"] = [f for f, _ in imp[:15]]
            V = X[va].select("file_id", "cluster").with_columns(pl.Series("s", sc))
            V = V.with_columns(pl.col("s").max().over("file_id", "cluster").alias("cmax"))
            clustered = (V["cluster"] < 10_000_000).to_numpy()
            prop = np.where(clustered, 0.5 * sc + 0.5 * V["cmax"].to_numpy(), sc)
            res["B_cluster_propagation"] = per_day_ap(X[va], prop)
            print("B+prop", res["B_cluster_propagation"], flush=True)
    res["fold"] = "GroupKFold(5) fold 0 by file_id; train = all pos + 20% neg (seed 0); 800 rounds; num_leaves=31, min_data_in_leaf=200"
    res["n_val_days"] = int(len(np.unique(groups[va])))
    (DATA / "episode_poc.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
