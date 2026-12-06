"""Prophet: (1) прогноз сумарних продажів мережі як ознака для LightGBM
(гібрид), (2) бейзлайн на рівні окремих рядів."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from . import config as C

for name in ("cmdstanpy", "prophet"):
    logging.getLogger(name).setLevel(logging.ERROR)


def _holidays_frame(hol: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"ds": hol["date"], "holiday": hol["description"],
                         "lower_window": 0, "upper_window": 0})


def fit_prophet_total(panel: pd.DataFrame, hol: pd.DataFrame, cutoff: pd.Timestamp,
                      horizon: int = C.HORIZON) -> pd.DataFrame:
    """Навчає Prophet на сумарних продажах до cutoff і повертає prophet_yhat
    (лог-шкала) для всіх дат до cutoff+horizon.

    Увага: для дат <= cutoff це in-sample значення (трохи оптимістичні) — відомий
    нюанс стекінгу; для дат > cutoff — справжній позавибірковий прогноз.
    """
    hist = panel[panel["date"] <= cutoff]
    total = hist.groupby("date").agg(sales=("sales", "sum"), promo=("onpromotion", "sum"))
    df = pd.DataFrame({"ds": total.index, "y": np.log1p(total["sales"]).values,
                       "promo_total": np.log1p(total["promo"]).values})
    df.loc[total["sales"].values == 0, "y"] = np.nan        # закриті дні не навчають тренд

    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                changepoint_prior_scale=0.05, holidays=_holidays_frame(hol))
    m.add_regressor("promo_total")
    m.fit(df)

    future = pd.DataFrame({"ds": pd.date_range(df["ds"].min(), cutoff + pd.Timedelta(days=horizon))})
    last_promo = df["promo_total"].tail(28).mean()          # майбутнє промо невідоме -> середнє
    future = future.merge(df[["ds", "promo_total"]], on="ds", how="left")
    future["promo_total"] = future["promo_total"].fillna(last_promo)
    fc = m.predict(future)
    return pd.DataFrame({"date": fc["ds"], "prophet_yhat": fc["yhat"].values})


def prophet_series_baseline(panel: pd.DataFrame, hol: pd.DataFrame, series: list[tuple],
                            cutoff: pd.Timestamp, horizon: int = C.HORIZON) -> pd.DataFrame:
    """Окремий Prophet на кожен ряд (store, family) з регресором промо."""
    out = []
    for store, fam in series:
        s = panel[(panel["store_nbr"] == store) & (panel["family"] == fam)]
        tr, va = s[s["date"] <= cutoff], s[(s["date"] > cutoff) & (s["date"] <= cutoff + pd.Timedelta(days=horizon))]
        df = pd.DataFrame({"ds": tr["date"], "y": np.log1p(tr["sales"]), "promo": np.log1p(tr["onpromotion"])})
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                    holidays=_holidays_frame(hol))
        m.add_regressor("promo")
        m.fit(df)
        fut = pd.DataFrame({"ds": va["date"].values, "promo": np.log1p(va["onpromotion"].values)})
        pred = np.expm1(m.predict(fut)["yhat"].values).clip(0)
        out.append(pd.DataFrame({"date": va["date"].values, "store_nbr": store,
                                 "family": fam, "prophet_series": pred}))
    return pd.concat(out, ignore_index=True)
