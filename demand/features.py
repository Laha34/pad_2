"""Інженерія ознак для прогнозування попиту.

Ключовий принцип — відсутність витоку даних: усі ознаки на основі продажів
використовують лише значення, відомі за H днів до цільової дати
(лаги >= H, ковзні вікна зсунуті на H). Ознаки, відомі наперед (календар,
свята, промо), беруться «на дату».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

H = C.HORIZON


def make_features(panel: pd.DataFrame, holiday_dates: set, categories: dict,
                  prophet: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """panel: date, store_nbr, family, sales (NaN для майбутніх дат), onpromotion."""
    df = panel.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True).copy()
    keys = [df["store_nbr"], df["family"]]
    df["y"] = np.log1p(df["sales"])          # цільова змінна в лог-шкалі (≈ RMSLE)
    g = df.groupby(["store_nbr", "family"], sort=False)["y"]

    for lag in C.LAGS:
        df[f"lag_{lag}"] = g.shift(lag)

    shifted = g.shift(H)                      # усе, що «бачимо» на момент прогнозу
    for w in C.ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = shifted.groupby(keys).transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = shifted.groupby(keys).transform(
        lambda s: s.rolling(28, min_periods=5).std())
    df["trend_7_28"] = df["roll_mean_7"] - df["roll_mean_28"]

    # Сезонний наївний бейзлайн (у шкалі продажів) — теж доступний як ознака
    df["snaive"] = np.expm1(df[[f"lag_{l}" for l in C.SNAIVE_LAGS]].mean(axis=1))

    # Календар
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["doy"] = d.dt.dayofyear
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["is_payday"] = ((d.dt.day == 15) | d.dt.is_month_end).astype(int)  # виплати в Еквадорі: 15-го і в кінці місяця
    df["is_holiday"] = d.isin(holiday_dates).astype(int)

    # Промо (план акцій відомий наперед)
    df["promo"] = np.log1p(df["onpromotion"])
    df["promo_roll_7"] = df.groupby(["store_nbr", "family"], sort=False)["promo"].transform(
        lambda s: s.rolling(7, min_periods=1).mean())

    for col in C.CATEGORICAL:
        df[col] = pd.Categorical(df[col], categories=categories[col])

    if prophet is not None:
        df = df.merge(prophet[["date", "prophet_yhat"]], on="date", how="left")

    base = (["store_nbr", "family"] + [f"lag_{l}" for l in C.LAGS]
            + [f"roll_mean_{w}" for w in C.ROLL_WINDOWS]
            + ["roll_std_28", "trend_7_28", "dow", "dom", "month", "doy", "weekofyear",
               "is_payday", "is_holiday", "promo", "promo_roll_7"])
    cols = base + (["prophet_yhat"] if prophet is not None else [])
    return df, cols
