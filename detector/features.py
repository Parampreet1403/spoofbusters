"""Per-order features for spoof detection, computed from one trading day of L3 flow + L2 book.

One row per order_id that has a PLACE row. Every feature is computable offline from the
features/<file_id>.parquet file alone (no labels, no network).
"""
from __future__ import annotations

import numpy as np
import polars as pl

LEVELS = range(1, 11)
COLS = (
    ["seq", "timestamp", "msg_type", "side", "price", "size", "order_id", "aggressor_order_id"]
    + [f"bid_price_{i}" for i in LEVELS] + [f"ask_price_{i}" for i in LEVELS]
    + [f"bid_size_{i}" for i in LEVELS] + [f"ask_size_{i}" for i in LEVELS]
)

WINDOWS_S = (0.05, 0.5, 2.0, 10.0)


def _wsum(cum: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Sum over rows lo..hi inclusive using a cumulative array."""
    hi = np.clip(hi, 0, len(cum) - 1)
    out = cum[hi] - np.where(lo > 0, cum[np.clip(lo - 1, 0, None)], 0)
    return np.where(hi >= lo, out, 0)


def _colife(pts, ets, side, cx, q, price, w_place, w_end, K=10):
    """For each order: number of other same-side never-filled cancelled orders placed within w_place
    AND ended within w_end of it, their total size, and the max price distance to them."""
    n = len(pts)
    cnt = np.zeros(n); ssz = np.zeros(n); span = np.zeros(n)
    for sd in (1, -1):
        m = np.where((side == sd) & cx)[0]
        if len(m) < 2:
            continue
        idx = m[np.argsort(pts[m], kind="stable")]
        pp, ee, qq, pr = pts[idx], ets[idx], q[idx], price[idx]
        c = np.zeros(len(idx)); z = np.zeros(len(idx)); sp = np.zeros(len(idx))
        for k in range(1, K + 1):
            if k >= len(idx):
                break
            hit = ((pp[k:] - pp[:-k]) <= w_place) & (np.abs(ee[k:] - ee[:-k]) <= w_end)
            dpx = np.abs(pr[k:] - pr[:-k]) * hit
            c[k:] += hit; c[:-k] += hit
            z[k:] += hit * qq[:-k]; z[:-k] += hit * qq[k:]
            sp[k:] = np.maximum(sp[k:], dpx); sp[:-k] = np.maximum(sp[:-k], dpx)
        cnt[idx] = c; ssz[idx] = z; span[idx] = sp
    return cnt, ssz, span


def day_features(path: str, file_id: str, tick: float, lot: int) -> pl.DataFrame:
    df = pl.read_parquet(path, columns=COLS).sort("seq")
    n = df.height
    df = df.with_columns(pl.Series("row", np.arange(n, dtype=np.int64)))

    ts = df["timestamp"].cast(pl.Int64).to_numpy()
    mt = df["msg_type"].to_numpy()
    side = df["side"].to_numpy().astype(np.int64)
    size = df["size"].to_numpy().astype(np.float64)

    bidp = np.column_stack([df[f"bid_price_{i}"].to_numpy() for i in LEVELS]).astype(np.float64)
    askp = np.column_stack([df[f"ask_price_{i}"].to_numpy() for i in LEVELS]).astype(np.float64)
    bids = np.nan_to_num(np.column_stack([df[f"bid_size_{i}"].to_numpy() for i in LEVELS]).astype(np.float64))
    asks = np.nan_to_num(np.column_stack([df[f"ask_size_{i}"].to_numpy() for i in LEVELS]).astype(np.float64))

    bid1 = pl.Series(bidp[:, 0]).fill_nan(None).forward_fill().backward_fill().to_numpy()
    ask1 = pl.Series(askp[:, 0]).fill_nan(None).forward_fill().backward_fill().to_numpy()
    mid = (bid1 + ask1) / 2
    bid_depth = bids.sum(1)
    ask_depth = asks.sum(1)

    is_tr = mt == "TRADE"
    is_pl = mt == "PLACE"
    is_cx = mt == "CANCEL"
    # trade volume by RESTING side (side column on a TRADE = resting order's side)
    tv = {s: np.cumsum(np.where(is_tr & (side == s), size, 0.0)) for s in (1, -1)}
    cp = {s: np.cumsum((is_pl & (side == s)).astype(np.int64)) for s in (1, -1)}
    cx = {s: np.cumsum((is_cx & (side == s)).astype(np.int64)) for s in (1, -1)}
    cpv = {s: np.cumsum(np.where(is_pl & (side == s), size, 0.0)) for s in (1, -1)}

    places = df.filter(pl.col("msg_type") == "PLACE")
    med_place_size = float(places["size"].median() or 1.0)
    size_rank = places.select(pl.col("size").rank("average") / places.height)["size"].to_numpy()
    places = places.with_columns(pl.Series("size_pct_any", size_rank))

    first = places.group_by("order_id", maintain_order=True).agg(
        pl.col("row").first().alias("prow"),
        pl.col("timestamp").first().cast(pl.Int64).alias("pts"),
        pl.col("side").first().alias("oside"),
        pl.col("price").first().alias("oprice"),
        pl.col("size").first().alias("osize"),
        pl.col("size").max().alias("max_size"),
        pl.col("size_pct_any").first().alias("size_pct"),
        pl.len().alias("n_place"),
        pl.col("price").n_unique().alias("n_prices"),
        pl.col("price").last().alias("last_price"),
    )
    ev = df.filter(pl.col("order_id").is_in(first["order_id"].implode())).group_by("order_id").agg(
        pl.col("row").max().alias("erow"),
        pl.col("timestamp").max().cast(pl.Int64).alias("ets"),
        (pl.col("msg_type") == "CANCEL").sum().alias("n_cancel"),
        (pl.col("msg_type") == "TRADE").sum().alias("n_trade"),
        (pl.col("msg_type") == "AMEND").sum().alias("n_amend"),
        pl.when(pl.col("msg_type") == "TRADE").then(pl.col("size")).otherwise(0).sum().alias("filled"),
        pl.col("msg_type").sort_by("row").last().alias("last_type"),
    )
    o = first.join(ev, on="order_id", how="left")

    pr = o["prow"].to_numpy()
    er = o["erow"].to_numpy()
    pts = o["pts"].to_numpy()
    ets = o["ets"].to_numpy()
    s = o["oside"].to_numpy().astype(np.int64)
    p = o["oprice"].to_numpy().astype(np.float64)
    q = o["osize"].to_numpy().astype(np.float64)
    bid = s == 1

    f: dict[str, np.ndarray] = {}
    # --- where the order sat
    own_touch = np.where(bid, bid1[pr], ask1[pr])
    opp_touch = np.where(bid, ask1[pr], bid1[pr])
    f["dist_touch_ticks"] = np.where(bid, own_touch - p, p - own_touch) / tick
    f["dist_opp_ticks"] = np.where(bid, opp_touch - p, p - opp_touch) / tick
    f["spread_ticks"] = (ask1[pr] - bid1[pr]) / tick
    own_prices = np.where(bid[:, None], bidp[pr], askp[pr])
    own_sizes = np.where(bid[:, None], bids[pr], asks[pr])
    better = np.where(bid[:, None], own_prices > p[:, None] + 1e-9, own_prices < p[:, None] - 1e-9)
    f["level"] = np.nansum(better, 1).astype(np.float64)
    at_level = np.isclose(own_prices, p[:, None])
    lvl_size = (own_sizes * at_level).sum(1)
    own_depth = np.where(bid, bid_depth[pr], ask_depth[pr])
    opp_depth = np.where(bid, ask_depth[pr], bid_depth[pr])
    f["size_frac_level"] = q / np.maximum(lvl_size, q)
    f["size_frac_depth"] = q / np.maximum(own_depth, 1)
    f["depth_imbalance"] = (own_depth - opp_depth) / np.maximum(own_depth + opp_depth, 1)
    f["log_size_lots"] = np.log1p(q / lot)
    f["size_vs_median"] = q / med_place_size
    f["size_pct"] = o["size_pct"].to_numpy()
    f["max_size_vs_median"] = o["max_size"].to_numpy() / med_place_size

    # --- what happened to it
    life_s = (ets - pts) / 1e9
    f["life_s"] = life_s
    f["log_life_s"] = np.log10(np.maximum(life_s, 1e-6))
    f["n_place"] = o["n_place"].to_numpy().astype(np.float64)
    f["n_prices"] = o["n_prices"].to_numpy().astype(np.float64)
    f["n_cancel"] = o["n_cancel"].to_numpy().astype(np.float64)
    f["n_trade"] = o["n_trade"].to_numpy().astype(np.float64)
    f["n_amend"] = o["n_amend"].to_numpy().astype(np.float64)
    filled = o["filled"].to_numpy().astype(np.float64)
    f["fill_ratio"] = filled / np.maximum(o["max_size"].to_numpy(), 1)
    last_type = o["last_type"].to_numpy()
    f["ended_cancel"] = (last_type == "CANCEL").astype(np.float64)
    f["never_filled_cancel"] = ((last_type == "CANCEL") & (filled == 0)).astype(np.float64)
    reprice = o["last_price"].to_numpy() - p
    f["reprice_ticks_signed"] = np.where(bid, reprice, -reprice) / tick  # >0 = moved toward touch

    # --- market around it (opposite-side fills while it rested = classic spoof signature)
    opp_tv = np.where(bid, _wsum(tv[-1], pr, er), _wsum(tv[1], pr, er))
    own_tv = np.where(bid, _wsum(tv[1], pr, er), _wsum(tv[-1], pr, er))
    f["opp_trade_vol_life_rel"] = opp_tv / q
    f["own_trade_vol_life_rel"] = own_tv / q
    f["opp_trade_vol_life_med"] = opp_tv / med_place_size
    move = (mid[er] - mid[pr]) / tick
    f["mid_move_life_signed"] = np.where(bid, move, -move)  # spoof bid pushes price up -> positive

    for w in WINDOWS_S:
        wn = int(w * 1e9)
        # before cancel / end
        lo_e = np.searchsorted(ts, ets - wn, "left")
        opp_e = np.where(bid, _wsum(tv[-1], lo_e, er), _wsum(tv[1], lo_e, er))
        own_e = np.where(bid, _wsum(tv[1], lo_e, er), _wsum(tv[-1], lo_e, er))
        f[f"opp_tv_before_end_{w}"] = opp_e / med_place_size
        f[f"own_tv_before_end_{w}"] = own_e / med_place_size
        # layering: same-side placements / cancels clustered in time
        lo_p = np.searchsorted(ts, pts - wn, "left")
        hi_p = np.searchsorted(ts, pts + wn, "right") - 1
        same_pl = np.where(bid, _wsum(cp[1], lo_p, hi_p), _wsum(cp[-1], lo_p, hi_p))
        opp_pl = np.where(bid, _wsum(cp[-1], lo_p, hi_p), _wsum(cp[1], lo_p, hi_p))
        same_plv = np.where(bid, _wsum(cpv[1], lo_p, hi_p), _wsum(cpv[-1], lo_p, hi_p))
        f[f"same_side_places_{w}"] = same_pl.astype(np.float64)
        f[f"opp_side_places_{w}"] = opp_pl.astype(np.float64)
        f[f"same_side_place_vol_{w}"] = same_plv / med_place_size
        hi_e = np.searchsorted(ts, ets + wn, "right") - 1
        same_cx = np.where(bid, _wsum(cx[1], lo_e, hi_e), _wsum(cx[-1], lo_e, hi_e))
        f[f"same_side_cancels_at_end_{w}"] = same_cx.astype(np.float64)
        # price move after placing
        hi_m = np.clip(np.searchsorted(ts, pts + wn, "right") - 1, 0, n - 1)
        mv = (mid[hi_m] - mid[pr]) / tick
        f[f"mid_move_after_place_{w}"] = np.where(bid, mv, -mv)

    # --- grouping: layers are placed / cancelled together, often with equal sizes
    keys = pl.DataFrame({"pts": pts, "ets": ets, "oside": s, "osize": q})
    cxl = df.filter(pl.col("msg_type") == "CANCEL").select(
        pl.col("timestamp").cast(pl.Int64).alias("ets"), pl.col("side").cast(pl.Int64).alias("oside")
    ).group_by("ets", "oside").len().rename({"len": "same_ts_cancels"})
    plc = df.filter(pl.col("msg_type") == "PLACE").select(
        pl.col("timestamp").cast(pl.Int64).alias("pts"), pl.col("side").cast(pl.Int64).alias("oside")
    ).group_by("pts", "oside").len().rename({"len": "same_ts_places"})
    keys = keys.with_columns(pl.col("oside").cast(pl.Int64), (pl.col("pts") // 2_000_000_000).alias("b2"))
    twins = keys.group_by("oside", "osize", "b2").len().rename({"len": "same_size_2s"})
    keys = (keys.join(cxl, on=["ets", "oside"], how="left").join(plc, on=["pts", "oside"], how="left")
                .join(twins, on=["oside", "osize", "b2"], how="left").fill_null(0))
    f["same_ts_cancels"] = keys["same_ts_cancels"].to_numpy().astype(np.float64) * f["ended_cancel"]
    f["same_ts_places"] = keys["same_ts_places"].to_numpy().astype(np.float64)
    f["same_size_2s"] = keys["same_size_2s"].to_numpy().astype(np.float64)
    # --- siblings: same-side, never-filled, cancelled orders BORN together AND DYING together
    # (layers of one spoofing episode; found by data review: 73% of spoofs vs 12% of background)
    cxm = f["never_filled_cancel"] > 0
    for wp, we in ((0.5, 0.5), (2.0, 0.5), (5.0, 2.0)):
        cnt, sib_size, span = _colife(pts, ets, s, cxm, q, p, wp * 1e9, we * 1e9)
        f[f"colife_{wp}_{we}"] = cnt
        f[f"colife_size_{wp}_{we}"] = sib_size / med_place_size
        f[f"colife_span_ticks_{wp}_{we}"] = span / tick
    # within-day percentile ranks (robust to instrument / day scale)
    for name in ("size_vs_median", "life_s", "dist_touch_ticks", "opp_trade_vol_life_med"):
        f[f"rank_{name}"] = pl.Series(f[name]).rank("average").to_numpy() / len(f[name])

    day_start, day_end = ts[0], ts[-1]
    f["time_of_day"] = (pts - day_start) / max(day_end - day_start, 1)
    f["is_bid"] = bid.astype(np.float64)

    out = pl.DataFrame({"file_id": [file_id] * o.height, "order_id": o["order_id"]})
    return out.with_columns([pl.Series(k, np.nan_to_num(v.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6))
                             for k, v in f.items()])


def split_features(folder: str) -> pl.DataFrame:
    """Features for every day in a split folder (features/ + files.parquet)."""
    import os
    files = pl.read_parquet(os.path.join(folder, "files.parquet"))
    parts = []
    for r in files.iter_rows(named=True):
        parts.append(day_features(os.path.join(folder, "features", f"{r['file_id']}.parquet"),
                                  r["file_id"], float(r["tick_size"]), int(r["lot_size"])))
    return pl.concat(parts)


FEATURES_EXCLUDE = {"file_id", "order_id", "label", "episode_id"}
