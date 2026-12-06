"""СИНТЕТИЧНІ дані у форматі Favorita (train.csv, holidays_events.csv, stores.csv).

Лише для перевірки, що код/API/Docker працюють без завантаження з Kaggle.
Метрики на них НЕ є результатом проєкту.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
FAMILIES = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY", "BREAD/BAKERY"]


def main(n_stores: int, out: str):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2013-01-01", "2017-08-15")
    hol = pd.DataFrame({
        "date": pd.to_datetime([f"{y}-{md}" for y in range(2013, 2018) for md in
                                ("01-01", "05-01", "08-10", "11-02", "12-25")]),
        "type": "Holiday", "locale": "National", "locale_name": "Ecuador",
        "description": "Feriado", "transferred": False})
    hol["description"] = ["NewYear", "Labor", "Independence", "Difuntos", "Navidad"] * 5
    hol.to_csv(out / "holidays_events.csv", index=False)
    pd.DataFrame({"store_nbr": range(1, n_stores + 1), "city": "Quito", "state": "Pichincha",
                  "type": "D", "cluster": 1}).to_csv(out / "stores.csv", index=False)

    t = np.arange(len(dates))
    weekly = np.array([0.85, 0.9, 0.95, 1.0, 1.15, 1.35, 1.2])[dates.dayofweek]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear - 60) / 365.25)
    payday = 1 + 0.12 * ((dates.day == 15) | dates.is_month_end)
    holiday = 1 + 0.25 * dates.isin(hol["date"])
    rows = []
    for s in range(1, n_stores + 1):
        for f in FAMILIES:
            base = rng.uniform(40, 400)
            trend = 1 + rng.uniform(0.0, 0.6) * t / len(t)
            promo = np.where(rng.random(len(dates)) < 0.2, rng.integers(1, 20, len(dates)), 0)
            lift = 1 + 0.015 * promo
            sales = base * trend * weekly * yearly * payday * holiday * lift
            sales = rng.poisson(np.clip(sales * rng.lognormal(0, 0.08, len(t)), 0, None)).astype(float)
            rows.append(pd.DataFrame({"date": dates, "store_nbr": s, "family": f,
                                      "sales": sales, "onpromotion": promo}))
    df = pd.concat(rows, ignore_index=True)
    df = df[~((df["date"].dt.month == 12) & (df["date"].dt.day == 25))]   # як у реальних даних
    df.insert(0, "id", range(len(df)))
    df.to_csv(out / "train.csv", index=False)
    print(f"{len(df)} рядків -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", type=int, default=6)
    ap.add_argument("--out", default="data/sample")
    a = ap.parse_args()
    main(a.stores, a.out)
