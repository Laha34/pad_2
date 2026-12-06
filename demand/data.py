"""Завантаження даних Favorita (Kaggle: Store Sales - Time Series Forecasting)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C


def load_holidays(data_dir: str | Path) -> pd.DataFrame:
    """Національні свята: дата + назва. Враховуємо перенесені (transferred) свята."""
    h = pd.read_csv(Path(data_dir) / "holidays_events.csv", parse_dates=["date"])
    h = h[(h["locale"] == "National") & (h["type"].isin(C.HOLIDAY_TYPES))]
    # transferred=True означає, що в цей день свята фактично НЕ було (його перенесли;
    # реальний день позначений рядком type == "Transfer")
    h = h[~h["transferred"].astype(bool)]
    return h[["date", "description"]].drop_duplicates("date").reset_index(drop=True)


def load_panel(data_dir: str | Path, n_stores: int = 0, n_families: int = 0) -> pd.DataFrame:
    """Повертає повну сітку date x store x family без пропущених дат."""
    df = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["date"],
                     usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
    if n_stores:
        df = df[df["store_nbr"].isin(sorted(df["store_nbr"].unique())[:n_stores])]
    if n_families:
        top = df.groupby("family")["sales"].sum().nlargest(n_families).index
        df = df[df["family"].isin(top)]

    # У Favorita немає рядків за 25 грудня (магазини зачинені) -> заповнюємо нулями
    full = pd.MultiIndex.from_product(
        [pd.date_range(df["date"].min(), df["date"].max()),
         sorted(df["store_nbr"].unique()), sorted(df["family"].unique())],
        names=["date", "store_nbr", "family"])
    df = (df.set_index(["date", "store_nbr", "family"]).reindex(full)
            .fillna({"sales": 0.0, "onpromotion": 0}).reset_index())
    df["sales"] = df["sales"].clip(lower=0)
    return df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
