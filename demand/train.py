"""Rolling-origin бектест + навчання фінальної моделі.

    python -m demand.train --data-dir data/favorita
    python -m demand.train --data-dir data/sample --folds 2   # швидка перевірка
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402
from .data import load_holidays, load_panel  # noqa: E402
from .features import make_features  # noqa: E402
from .metrics import report  # noqa: E402
from .prophet_model import fit_prophet_total, prophet_series_baseline  # noqa: E402

H = C.HORIZON


def new_lgbm() -> LGBMRegressor:
    return LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         min_child_samples=50, random_state=C.RANDOM_STATE,
                         n_jobs=-1, verbose=-1)


def main(a):
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    panel = load_panel(a.data_dir, a.stores, a.families)
    hol = load_holidays(a.data_dir)
    hol_dates = set(hol["date"])
    cats = {c: sorted(panel[c].unique().tolist()) for c in C.CATEGORICAL}
    last_date = panel["date"].max()
    n_series = panel.groupby(["store_nbr", "family"]).ngroups
    print(f"Ряд: {n_series}, дат: {panel['date'].nunique()}, до {last_date.date()}")

    base, cols_plain = make_features(panel, hol_dates, cats)
    cols_hybrid = cols_plain + ["prophet_yhat"]

    top = (panel.groupby(["store_nbr", "family"])["sales"].sum()
                .nlargest(a.prophet_series).index.tolist())

    cutoffs = [last_date - pd.Timedelta(days=H * k) for k in range(a.folds, 0, -1)]
    rows, last_fold = [], None
    for i, cutoff in enumerate(cutoffs, 1):
        end = cutoff + pd.Timedelta(days=H)
        prophet = fit_prophet_total(panel, hol, cutoff)
        feats = base.merge(prophet, on="date", how="left")
        tr = feats[(feats["date"] <= cutoff) & feats["lag_42"].notna()]
        va = feats[(feats["date"] > cutoff) & (feats["date"] <= end)].copy()
        print(f"\n[fold {i}/{len(cutoffs)}] cutoff={cutoff.date()} train={len(tr)} valid={len(va)}")

        preds = {"SeasonalNaive": va["snaive"].fillna(0).values}
        for name, cols in (("LightGBM", cols_plain), ("Prophet+LightGBM", cols_hybrid)):
            m = new_lgbm().fit(tr[cols], tr["y"])
            preds[name] = np.expm1(m.predict(va[cols])).clip(0)
            if name == "Prophet+LightGBM":
                last_fold = (va.assign(pred=preds[name]).copy(), m, cols)

        for name, p in preds.items():
            rows.append({"fold": i, "model": name, "subset": "all", **report(va["sales"].values, p)})

        if top:  # порівняння з Prophet на рівні рядів — лише на топ-K рядах
            pb = prophet_series_baseline(panel, hol, top, cutoff)
            va["pred_lgbm"] = preds["LightGBM"]
            va["family"] = va["family"].astype(str)
            sub = va.merge(pb, on=["date", "store_nbr", "family"])
            for name, p in (("Prophet (per series)", sub["prophet_series"].values),
                            ("LightGBM", sub["pred_lgbm"].values),
                            ("SeasonalNaive", sub["snaive"].fillna(0).values)):
                rows.append({"fold": i, "model": name, "subset": f"top{len(top)}",
                             **report(sub["sales"].values, p)})

    res = pd.DataFrame(rows)
    summary = res.groupby(["subset", "model"])[["RMSLE", "WAPE_%", "MAE", "Bias_%"]].mean().round(4)
    print("\n=== Середнє по фолдах ===")
    print(summary)
    summary.to_csv(C.REPORTS_DIR / "backtest_summary.csv")
    res.to_csv(C.REPORTS_DIR / "backtest_folds.csv", index=False)

    use_hybrid = (summary.loc[("all", "Prophet+LightGBM"), "RMSLE"]
                  <= summary.loc[("all", "LightGBM"), "RMSLE"])
    cols = cols_hybrid if use_hybrid else cols_plain
    print(f"\nФінальна модель: {'Prophet+LightGBM' if use_hybrid else 'LightGBM'}")

    # --- інтервал із залишків останнього фолду (лог-шкала) ---
    va_last, _, _ = last_fold
    resid = np.log1p(va_last["sales"].values) - np.log1p(va_last["pred"].values)
    interval = {"q10": float(np.quantile(resid, 0.10)), "q90": float(np.quantile(resid, 0.90))}

    # --- фінальне навчання на всіх даних ---
    prophet_full = fit_prophet_total(panel, hol, last_date)
    feats = base.merge(prophet_full, on="date", how="left")
    tr = feats[feats["lag_42"].notna()]
    final = new_lgbm().fit(tr[cols], tr["y"])

    keep_from = last_date - pd.Timedelta(days=400)     # для лага 364 + вікон
    artifacts = {
        "model": final, "features": cols, "use_hybrid": bool(use_hybrid),
        "history": panel[panel["date"] > keep_from][["date", "store_nbr", "family", "sales", "onpromotion"]],
        "holiday_dates": hol_dates, "categories": cats, "prophet_future": prophet_full,
        "last_date": last_date, "horizon": H, "interval": interval,
    }
    joblib.dump(artifacts, C.ARTIFACTS_PATH, compress=3)
    json.dump({"use_hybrid": bool(use_hybrid), "horizon": H, "last_date": str(last_date.date()),
               "n_series": int(n_series), "interval": interval,
               "backtest": {f"{s}|{m}": r for (s, m), r in summary.to_dict("index").items()}},
              open(C.METRICS_PATH, "w"), indent=2, ensure_ascii=False)

    # --- графіки ---
    imp = pd.Series(final.feature_importances_, index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6)); imp.plot.barh(ax=ax)
    ax.set_title("Важливість ознак (split count)"); fig.tight_layout()
    fig.savefig(C.REPORTS_DIR / "feature_importance.png", dpi=150); plt.close(fig)

    sel = top[:4] if top else panel.groupby(["store_nbr", "family"]).size().index[:4].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for ax, (s, f) in zip(axes.ravel(), sel):
        h = panel[(panel["store_nbr"] == s) & (panel["family"] == f) &
                  (panel["date"] > cutoffs[-1] - pd.Timedelta(days=60))]
        v = va_last[(va_last["store_nbr"] == s) & (va_last["family"].astype(str) == str(f))]
        ax.plot(h["date"], h["sales"], label="факт", lw=1)
        ax.plot(v["date"], v["pred"], label="прогноз", lw=1.5)
        ax.set_title(f"магазин {s}, {f}", fontsize=9)
    axes[0, 0].legend(); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(C.REPORTS_DIR / "forecast_examples.png", dpi=150); plt.close(fig)

    print(f"\nГотово за {time.time() - t0:.0f} с. Артефакти: {C.ARTIFACTS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/favorita")
    ap.add_argument("--stores", type=int, default=0, help="взяти N перших магазинів (0 = усі)")
    ap.add_argument("--families", type=int, default=0, help="взяти N найбільших категорій (0 = усі)")
    ap.add_argument("--folds", type=int, default=3, help="кількість фолдів rolling-origin бектесту")
    ap.add_argument("--prophet-series", type=int, default=5,
                    help="на скількох топ-рядах порівнювати з Prophet по рядах (0 = пропустити)")
    main(ap.parse_args())
