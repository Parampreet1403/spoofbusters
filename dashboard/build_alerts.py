"""Build ranked, explained spoofing alerts for one day -> dashboard/alerts_<file_id>.json

    python dashboard/build_alerts.py                      # default: last train day (has ground truth)
    python dashboard/build_alerts.py --file-id <id>       # any train or public_test day
    python dashboard/build_alerts.py --public 2           # also the first N public_test days
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detector.features import day_features  # noqa: E402

DATA = ROOT / "data"
MODEL = ROOT / "detector" / "model.txt"
OUT = Path(__file__).resolve().parent
TOP_ORDERS = 30
GROUP_S = 2.0
PAD_S = 15.0


def find_day(file_id: str | None):
    for split in ("train", "public_test"):
        files = pl.read_parquet(DATA / split / "files.parquet")
        if file_id is None and split == "train":
            r = files.row(files.height - 1, named=True)
            return split, r
        hit = files.filter(pl.col("file_id") == file_id)
        if hit.height:
            return split, hit.row(0, named=True)
    raise SystemExit(f"unknown file_id {file_id}")


def fmt_n(x: float) -> str:
    return f"{x:,.0f}"


def side_word(s: int) -> str:
    return "bid" if s == 1 else "ask"


def sentence(name: str, v: float, o: dict) -> str | None:
    """Translate a feature + its value into a plain-English reason."""
    sw = side_word(o["side"])
    opp = "sell" if o["side"] == 1 else "buy"
    if name == "dist_touch_ticks":
        return "Placed at the best " + sw if v <= 0.5 else f"Sat {v:.0f} ticks behind the best {sw}"
    if name == "dist_opp_ticks":
        return f"Placed {v:.0f} ticks away from the opposite touch"
    if name == "level":
        return (f"Placed deep in the {sw} book, beyond the 10 visible levels" if v >= 10
                else f"Placed at book level {v + 1:.0f} on the {sw} side")
    if name in ("size_vs_median", "max_size_vs_median", "log_size_lots", "size_pct"):
        return f"Order was {o['size_vs_median']:.1f}x the day's median order size ({fmt_n(o['size'])} shares)"
    if name == "size_frac_level":
        return f"Made up {v * 100:.0f}% of the volume at its price level"
    if name == "size_frac_depth":
        return f"Was {v * 100:.0f}% of all visible {sw} depth when placed"
    if name == "depth_imbalance":
        return f"Book was {'heavily' if abs(v) > 0.3 else 'mildly'} skewed to the {sw} side ({v:+.2f} imbalance) after placement"
    if name in ("life_s", "log_life_s"):
        life = o["life_s"]
        return f"Order lived only {life:.2f} s" if life < 5 else f"Order rested for {life:.1f} s before ending"
    if name in ("ended_cancel", "never_filled_cancel"):
        return "Cancelled without a single share filled" if o["filled"] == 0 else "Ended in a cancel after a partial fill"
    if name == "fill_ratio":
        return f"Only {v * 100:.0f}% of the order was ever filled"
    if name == "n_trade":
        return f"Took {v:.0f} small fill(s) but the rest was still pulled" if v > 0 else "Never traded"
    if name in ("n_place", "n_prices", "reprice_ticks_signed", "n_amend", "n_cancel"):
        k = max(o['n_place'] - 1, 0)
        return "Order was re-priced/modified once" if k == 1 else f"Order was re-priced/modified {k} times"
    if name.startswith("opp_trade_vol_life") or name.startswith("opp_tv_before_end"):
        w = name.rsplit("_", 1)[-1]
        if name.startswith("opp_tv_before_end"):
            return f"Cancelled within {w} s of {fmt_n(o['opp_vol_before_end'])} shares trading on the opposite ({opp}) side"
        return f"{fmt_n(o['opp_vol_life'])} shares traded on the opposite ({opp}) side while it rested"
    if name.startswith("own_trade_vol") or name.startswith("own_tv_before_end"):
        return f"Little trading on its own side while it rested ({fmt_n(o['own_vol_life'])} shares)"
    if name.startswith("mid_move"):
        return f"Mid-price moved {v:+.1f} ticks in the direction this order would push it"
    if name.startswith("same_side_cancels_at_end"):
        w = name.rsplit("_", 1)[-1]
        return f"{v:.0f} other {sw} orders were cancelled within {w} s of this one (coordinated withdrawal)"
    if name.startswith("same_side_places") or name.startswith("same_side_place_vol"):
        w = name.rsplit("_", 1)[-1]
        return f"{o['same_places_2']:.0f} other {sw} orders were placed within 2 s (stacking / layering)"
    if name.startswith("opp_side_places"):
        return f"{v:.0f} opposite-side orders placed around the same time"
    if name == "spread_ticks":
        return f"Spread was {v:.0f} ticks when placed"
    if name == "time_of_day":
        return f"Placed at {v * 100:.0f}% of the way through the trading day"
    if name == "is_bid":
        return None
    return f"{name.replace('_', ' ')} = {v:.2f}"


def clock(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def build(file_id: str | None) -> Path:
    split, info = find_day(file_id)
    file_id = info["file_id"]
    tick, lot = float(info["tick_size"]), int(info["lot_size"])
    path = DATA / split / "features" / f"{file_id}.parquet"
    print(f"[{file_id}] {split} {info['symbol']} {info['date']} - computing features", flush=True)

    X = day_features(str(path), file_id, tick, lot)
    model_path, held_out = MODEL, False
    hold_file = OUT / "holdout_days.json"
    if split == "train" and hold_file.exists() and (OUT / "model_holdout.txt").exists()             and file_id in json.loads(hold_file.read_text()):
        model_path, held_out = OUT / "model_holdout.txt", True
    print(f"[{file_id}] scoring with {model_path.name}" + (" (day held out of training)" if held_out else ""), flush=True)
    booster = lgb.Booster(model_file=str(model_path))
    names = booster.feature_name()
    M = X.select(names).to_numpy()
    score = booster.predict(M)
    contrib = booster.predict(M, pred_contrib=True)[:, :-1]
    X = X.with_columns(pl.Series("score", score), pl.Series("_i", np.arange(X.height)))

    labels = None
    if split == "train":
        labels = pl.read_parquet(DATA / "train" / "labels.parquet").filter(pl.col("file_id") == file_id)
        X = X.join(labels.select("order_id", "label", "episode_id"), on="order_id", how="left")

    msgs = pl.read_parquet(path, columns=["seq", "timestamp", "msg_type", "side", "price", "size", "order_id",
                                          "aggressor_order_id", "bid_price_1", "ask_price_1",
                                          "bid_size_1", "ask_size_1"]).sort("seq")
    msgs = msgs.with_columns(pl.col("timestamp").cast(pl.Int64).alias("ts"))

    top = X.sort("score", descending=True).head(TOP_ORDERS)
    top_ids = top["order_id"].to_list()
    life = (msgs.filter(pl.col("order_id").is_in(top_ids))
            .group_by("order_id").agg(
                pl.col("ts").filter(pl.col("msg_type") == "PLACE").min().alias("pts"),
                pl.col("ts").max().alias("ets"),
                pl.col("side").first().alias("side"),
                pl.col("price").filter(pl.col("msg_type") == "PLACE").first().alias("price"),
                pl.col("size").filter(pl.col("msg_type") == "PLACE").first().alias("size"),
                pl.when(pl.col("msg_type") == "TRADE").then(pl.col("size")).otherwise(0).sum().alias("filled"),
                pl.col("msg_type").sort_by("seq").last().alias("last_type")))
    top = top.join(life, on="order_id", how="left").sort("score", descending=True)
    rows = top.to_dicts()

    # --- group into alerts: same side, placed within GROUP_S and ended within GROUP_S (union-find)
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if (a["side"] == b["side"] and abs(a["pts"] - b["pts"]) <= GROUP_S * 1e9
                    and abs(a["ets"] - b["ets"]) <= max(GROUP_S, 0.1 * max(a["life_s"], b["life_s"])) * 1e9):
                parent[root(j)] = root(i)
    groups: dict[int, list[dict]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(root(i), []).append(r)

    ts_all = msgs["ts"].to_numpy()
    alerts = []
    for g in groups.values():
        g.sort(key=lambda r: -r["score"])
        lead = g[0]
        s = int(lead["side"])
        t0 = min(r["pts"] for r in g)
        t1 = max(r["ets"] for r in g)
        ids = [r["order_id"] for r in g]
        # trades on the opposite side (resting side = -s) while the orders rested
        win = msgs.filter((pl.col("ts") >= t0) & (pl.col("ts") <= t1))
        opp_tr = win.filter((pl.col("msg_type") == "TRADE") & (pl.col("side") == -s))
        lo_e = lead["ets"] - int(2e9)
        opp_end = msgs.filter((pl.col("ts") >= lo_e) & (pl.col("ts") <= lead["ets"])
                              & (pl.col("msg_type") == "TRADE") & (pl.col("side") == -s))["size"].sum()
        own_tr = win.filter((pl.col("msg_type") == "TRADE") & (pl.col("side") == s))["size"].sum()

        # reasons from SHAP of the lead order; feature families deduplicated
        ctx = {"side": s, "size": lead["size"], "size_vs_median": lead["size_vs_median"],
               "life_s": lead["life_s"], "filled": lead["filled"], "n_place": int(lead["n_place"]),
               "opp_vol_life": float(opp_tr.filter(pl.col("ts") <= lead["ets"])["size"].sum() or 0),
               "opp_vol_before_end": float(opp_end or 0), "own_vol_life": float(own_tr or 0),
               "same_places_2": lead.get("same_side_places_2.0", 0) - 1}
        c = contrib[lead["_i"]]
        order = np.argsort(-c)
        reasons, seen = [], set()
        for k in order:
            if c[k] <= 0 or len(reasons) >= 3:
                break
            sent = sentence(names[k], float(lead[names[k]]), ctx)
            fam = names[k].rstrip("0123456789.").rstrip("_")
            if sent and sent not in seen and fam not in seen:
                seen.update((sent, fam))
                reasons.append({"text": sent, "feature": names[k], "value": round(float(lead[names[k]]), 4),
                                "contrib": round(float(c[k]), 3)})

        n = len(g)
        fleeting = all(r["life_s"] < 1.0 for r in g)
        if n >= 2:
            pattern = "Layering" + (" (fleeting)" if fleeting else "")
        elif fleeting:
            pattern = "Fleeting"
        else:
            pattern = "Spoof (single large order)" if lead["size_vs_median"] >= 2 else "Spoof (single order)"

        # price window
        a0, a1 = t0 - int(PAD_S * 1e9), t1 + int(PAD_S * 1e9)
        lo, hi = np.searchsorted(ts_all, a0), np.searchsorted(ts_all, a1, "right")
        pw = msgs.slice(lo, hi - lo).select("ts", "bid_price_1", "ask_price_1")
        step = max(1, pw.height // 800)
        pw = pw.gather_every(step)
        series = [[int(t), b, a] for t, b, a in pw.iter_rows()]

        orders = []
        for r in g:
            hist = msgs.filter(pl.col("order_id") == r["order_id"]).sort("seq")
            orders.append({
                "order_id": r["order_id"], "score": round(float(r["score"]), 4), "side": s,
                "price": r["price"], "size": int(r["size"]), "pts": int(r["pts"]), "ets": int(r["ets"]),
                "life_s": round(float(r["life_s"]), 3), "filled": int(r["filled"]), "end": r["last_type"],
                "dist_touch_ticks": round(float(r["dist_touch_ticks"]), 1),
                "size_vs_median": round(float(r["size_vs_median"]), 2),
                "label": None if r.get("label") is None else int(r["label"]),
                "episode_id": r.get("episode_id"),
                "messages": [{"seq": int(m["seq"]), "ts": int(m["ts"]), "time": clock(m["ts"]),
                              "type": m["msg_type"], "price": m["price"], "size": int(m["size"]),
                              "bid1": m["bid_price_1"], "ask1": m["ask_price_1"]}
                             for m in hist.to_dicts()],
            })
        trades = [{"ts": int(t), "price": p, "size": int(q)} for t, p, q in
                  opp_tr.select("ts", "price", "size").iter_rows()][:500]
        truth = None
        if labels is not None:
            n_sp = sum(1 for o in orders if o["label"] == 1)
            eps = sorted({o["episode_id"] for o in orders if o["episode_id"]})
            truth = {"n_spoof": n_sp, "n_orders": n, "is_hit": n_sp > 0, "episodes": eps}
        alerts.append({
            "score": round(float(lead["score"]), 4), "pattern": pattern, "side": s, "n_orders": n,
            "t0": int(t0), "t1": int(t1), "time": clock(t0), "duration_s": round((t1 - t0) / 1e9, 2),
            "total_size": int(sum(r["size"] for r in g)),
            "opp_trade_vol": int(opp_tr["size"].sum() or 0), "n_opp_trades": opp_tr.height,
            "reasons": reasons, "orders": orders, "opp_trades": trades, "series": series, "truth": truth,
        })

    alerts.sort(key=lambda a: -a["score"])
    for i, a in enumerate(alerts, 1):
        a["rank"] = i

    summary = {"file_id": file_id, "split": split, "symbol": info["symbol"], "exchange": info["exchange"],
               "date": str(info["date"]), "tick": tick, "n_orders": X.height, "n_messages": msgs.height,
               "top_orders": TOP_ORDERS, "n_alerts": len(alerts), "model": model_path.name, "held_out": held_out}
    if labels is not None:
        tot = int(X["label"].fill_null(0).sum())
        hits = int(top["label"].fill_null(0).sum())
        summary.update({
            "total_spoofs": tot, "top_spoofs": hits,
            "order_precision": hits / TOP_ORDERS,
            "alert_precision": sum(a["truth"]["is_hit"] for a in alerts) / max(len(alerts), 1),
            "recall_topk": hits / max(tot, 1),
            "in_sample_note": ("day held out of training: metrics are out-of-sample" if held_out else
                               "model was trained on all train days; train-day metrics are in-sample"),
        })
    out = OUT / f"alerts_{file_id}.json"
    out.write_text(json.dumps({"summary": summary, "alerts": alerts}, default=str))
    print(f"[{file_id}] {len(alerts)} alerts -> {out.name}  "
          + (f"order P@{TOP_ORDERS}={summary['order_precision']:.2f} alert P={summary['alert_precision']:.2f}"
             if labels is not None else ""), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file-id", default=None)
    ap.add_argument("--public", type=int, default=0, help="also build the first N public_test days")
    a = ap.parse_args()
    build(a.file_id)
    if a.public:
        for fid in pl.read_parquet(DATA / "public_test" / "files.parquet")["file_id"].head(a.public):
            build(fid)
