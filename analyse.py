from pathlib import Path
import sqlite3
from detection import FEATURES, evaluate
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def extract(path):
    raw = pd.read_csv(path, dtype=str)
    expected = {"Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))}
    if set(raw) != expected or raw.isna().any().any():
        raise ValueError("Check source columns and missing fields")
    return raw[["Time", "Amount", "Class"] + FEATURES].assign(repeat=raw.duplicated().astype(int))

def clean(frame):
    d = frame[["Time", "Amount", "Class", "repeat"]].apply(pd.to_numeric, errors="raise")
    if d.empty or not np.isfinite(d.to_numpy()).all():
        raise ValueError("Empty file, missing or non-finite value")
    if not d[["Class", "repeat"]].isin([0, 1]).all().all():
        raise ValueError("Class and repeat must be binary")
    if not (d.Time.between(0, 172799) & d.Time.mod(1).eq(0)).all():
        raise ValueError("Expected whole seconds in a 48-hour sample")
    cents = d.Amount * 100
    if (cents < 0).any() or not np.allclose(cents, cents.round(), rtol=0, atol=1e-6):
        raise ValueError("Amounts must be non-negative with at most two decimals")
    return pd.DataFrame(dict(seconds=d.Time, cents=cents.round(), fraud=d.Class, repeat=d["repeat"])).astype("int64").sort_values("seconds")

def main():
    source = extract(sys.argv[1]) if len(sys.argv) > 1 else pd.read_csv(DATA / "transactions.csv.gz")
    if len(sys.argv)>1:
        source[FEATURES] = source[FEATURES].astype(float).round(5)
    tx = clean(source)
    if set(tx.seconds // 21600) != set(range(8)):
        raise ValueError("Missing six-hour period")
    with sqlite3.connect(":memory:") as db:
        tx.to_sql("transactions", db, index=False)
        db.executescript((ROOT / "report.sql").read_text())
        report = pd.read_sql("SELECT * FROM summary ORDER BY period, band_id", db)
        print("Above-average fraud rates, ordered by fraud value")
        print(pd.read_sql("SELECT * FROM priorities ORDER BY value_rank", db).to_string(index=False))

    flagged = tx.fraud.eq(1)
    actual = [report.volume.sum(), report.cases.sum(), round(report.amount.sum()*100), round(report.fraud_amount.sum()*100), report.repeats.sum(), report.repeat_cases.sum()]
    expected = [len(tx), flagged.sum(), tx.cents.sum(), tx.loc[flagged, "cents"].sum(), tx["repeat"].sum(), tx.loc[flagged, "repeat"].sum()]
    if actual != expected or len(report) != 40 or report.duplicated(["period", "band_id"]).any():
        raise ValueError("SQL totals or reporting keys do not reconcile")

    for label, rows in [("All", tx), ("Excluding exact repeats", tx[tx["repeat"] == 0])]:
        fraud = rows.loc[rows.fraud.eq(1), "cents"] / 100
        print(f"{label}: {len(rows):,} rows, {len(fraud)} cases, {rows.fraud.mean():.4%} rate, " f"{fraud.sum():,.2f} fraud amount")
        if len(fraud):
            print("Fraud amount median and P95:", np.percentile(fraud, [50, 95]).round(2))
    evaluate(source,DATA)
    if len(sys.argv) > 1:
        source.to_csv(DATA / "transactions.csv.gz", index=False)
    report.to_csv(DATA / "summary.csv", index=False, float_format="%.2f")
    from dashboard import publish
    publish()

if __name__ == "__main__":
    main()