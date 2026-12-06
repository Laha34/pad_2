"""Прогноз для одного ряду (store, family) на H днів після останньої дати в історії."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .features import make_features


def load_artifacts(path=C.ARTIFACTS_PATH) -> dict:
    return joblib.load(path)


def forecast_series(art: dict, store_nbr: int, family: str,
                    promo: list[float] | None = None) -> pd.DataFrame:
    h = art["horizon"]
    hist = art["history"]
    hist = hist[(hist["store_nbr"] == store_nbr) & (hist["family"] == family)]
    if hist.empty:
        raise KeyError(f"Немає історії для store_nbr={store_nbr}, family={family}")

    last = art["last_date"]
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=h)
    if promo is None:                                   # немає плану акцій -> середнє за тиждень
        promo = [float(hist["onpromotion"].tail(7).mean())] * h
    if len(promo) != h:
        raise ValueError(f"promo має містити {h} значень")

    fut = pd.DataFrame({"date": dates, "store_nbr": store_nbr, "family": family,
                        "sales": np.nan, "onpromotion": promo})
    panel = pd.concat([hist, fut], ignore_index=True)
    feats, _ = make_features(panel, art["holiday_dates"], art["categories"],
                             art["prophet_future"] if art["use_hybrid"] else None)
    x = feats[feats["date"] > last]
    pred = np.expm1(art["model"].predict(x[art["features"]])).clip(0)
    q = art["interval"]
    return pd.DataFrame({"date": x["date"].values, "forecast": pred,
                         "lower": pred * np.exp(q["q10"]), "upper": pred * np.exp(q["q90"])})
