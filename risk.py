"""Monte Carlo (bootstrap over trading days) risk of missed spoofs at a given analyst capacity.

Uses out-of-fold scores (each day scored by a model that never saw it): data/oof_v2.parquet.
For capacity K (orders an analyst reviews per day, highest score first):
  caught = spoofs in the day's top K, missed = spoofs - caught, false alarms = K - caught.
Resample days with replacement 10,000 times -> distribution of the average day.

    python risk.py
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).parent / "data"
CAPACITIES = (25, 50, 100, 200)
N_SIM = 10_000


def per_day(oof: pl.DataFrame, k: int) -> pl.DataFrame:
    return (oof.sort("oof", descending=True)
               .group_by("file_id", maintain_order=True)
               .agg(pl.col("label").sum().alias("spoofs"), pl.col("label").head(k).sum().alias("caught"), pl.len().alias("orders"))
               .with_columns((pl.col("spoofs") - pl.col("caught")).alias("missed"),
                             (k - pl.col("caught")).alias("false_alarms")))


def main():
    oof = pl.read_parquet(DATA / "oof_v2.parquet")
    scored_days = oof.group_by("file_id").agg((pl.col("oof") != 0).any().alias("scored")).filter("scored")["file_id"]
    oof = oof.filter(pl.col("file_id").is_in(scored_days.implode()))
    rng = np.random.default_rng(7)
    out = {"days": int(scored_days.len()), "n_sim": N_SIM, "capacities": {}}
    print(f"{out['days']} out-of-fold days, {N_SIM} bootstrap simulations")
    for k in CAPACITIES:
        d = per_day(oof, k)
        caught, spoofs, missed, fa = (d[c].to_numpy() for c in ("caught", "spoofs", "missed", "false_alarms"))
        idx = rng.integers(0, len(d), size=(N_SIM, len(d)))
        recall = caught[idx].sum(1) / spoofs[idx].sum(1)
        miss_avg = missed[idx].mean(1)
        prec = caught[idx].sum(1) / (k * len(d))
        # single-day risk: chance a random day misses more than X spoofs
        r = {
            "spoofs_per_day": float(spoofs.mean()),
            "recall_mean": float(recall.mean()), "recall_p5": float(np.percentile(recall, 5)), "recall_p95": float(np.percentile(recall, 95)),
            "missed_per_day_mean": float(miss_avg.mean()), "missed_per_day_p5": float(np.percentile(miss_avg, 5)), "missed_per_day_p95": float(np.percentile(miss_avg, 95)),
            "precision_mean": float(prec.mean()),
            "false_alarms_per_day": float(fa.mean()),
            "worst_day_missed": int(missed.max()),
        }
        out["capacities"][k] = r
        print(f"K={k:>3}: catch {r['recall_mean']:.0%} (90% CI {r['recall_p5']:.0%}-{r['recall_p95']:.0%}) of "
              f"{r['spoofs_per_day']:.0f} spoofs/day | miss {r['missed_per_day_mean']:.0f}/day "
              f"(90% CI {r['missed_per_day_p5']:.0f}-{r['missed_per_day_p95']:.0f}) | precision {r['precision_mean']:.0%} | "
              f"false alarms {r['false_alarms_per_day']:.0f}/day")
    (DATA / "risk.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
