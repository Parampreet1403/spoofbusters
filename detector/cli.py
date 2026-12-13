"""Entry point required by Simudyne: predict --input <folder> --output predictions.csv"""
import argparse
from pathlib import Path

import lightgbm as lgb
import polars as pl

from detector.features import split_features

MODEL = Path(__file__).parent / "model.txt"


def predict_folder(folder: str) -> pl.DataFrame:
    X = split_features(folder)
    m = lgb.Booster(model_file=str(MODEL))
    score = m.predict(X.select(m.feature_name()).to_numpy())
    return X.select("file_id", "order_id").with_columns(pl.Series("score", score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    preds = predict_folder(a.input)
    if a.output.endswith(".parquet"):
        preds.write_parquet(a.output)
    else:
        preds.write_csv(a.output)
    print(f"wrote {preds.height} scores to {a.output}")


if __name__ == "__main__":
    main()
