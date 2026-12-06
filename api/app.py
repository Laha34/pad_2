"""Flask REST API для прогнозу попиту.

GET  /health
GET  /model/info
GET  /series                      — доступні store_nbr та family
POST /forecast                    — {"store_nbr": 1, "family": "BEVERAGES", "promo": [..16 чисел..]}
"""
import json
import logging
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

from demand import config as C
from demand.forecast import forecast_series, load_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("demand-api")

ART_PATH = Path(os.getenv("ARTIFACTS_PATH", C.ARTIFACTS_PATH))
METRICS_PATH = Path(os.getenv("METRICS_PATH", C.METRICS_PATH))

app = Flask(__name__)
art = load_artifacts(ART_PATH)
meta = json.load(open(METRICS_PATH)) if METRICS_PATH.exists() else {}
log.info("Артефакти завантажено, остання дата історії: %s", art["last_date"].date())


@app.get("/health")
def health():
    return jsonify({"status": "ok", "last_date": str(art["last_date"].date()),
                    "horizon": art["horizon"]})


@app.get("/model/info")
def info():
    return jsonify(meta)


@app.get("/series")
def series():
    h = art["history"]
    return jsonify({"store_nbr": sorted(int(s) for s in h["store_nbr"].unique()),
                    "family": sorted(h["family"].unique().tolist())})


@app.get("/history")
def history():
    """Останні N днів фактичних продажів ряду (для графіка в UI)."""
    try:
        store, fam = int(request.args["store_nbr"]), request.args["family"]
        days = int(request.args.get("days", 60))
    except (KeyError, ValueError):
        return jsonify({"error": "потрібні store_nbr (int), family, [days]"}), 400
    h = art["history"]
    h = h[(h["store_nbr"] == store) & (h["family"] == fam)].tail(days)
    return jsonify([{"date": str(d.date()), "sales": float(s)} for d, s in zip(h["date"], h["sales"])])


@app.post("/forecast")
def forecast():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Очікується JSON-об'єкт"}), 400
    try:
        store, fam = int(data["store_nbr"]), str(data["family"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Обов'язкові поля: store_nbr (int), family (str)"}), 400

    promo = data.get("promo")
    if promo is not None:
        if (not isinstance(promo, list) or len(promo) != art["horizon"]
                or not all(isinstance(x, (int, float)) and x >= 0 for x in promo)):
            return jsonify({"error": f"promo — список з {art['horizon']} невід'ємних чисел"}), 400

    try:
        fc = forecast_series(art, store, fam, promo)
    except KeyError as e:
        return jsonify({"error": str(e.args[0])}), 404
    except Exception:  # noqa: BLE001
        log.exception("Помилка прогнозу")
        return jsonify({"error": "Не вдалося обчислити прогноз"}), 500

    log.info("forecast store=%s family=%s sum=%.0f", store, fam, fc["forecast"].sum())
    return jsonify({
        "store_nbr": store, "family": fam, "horizon": art["horizon"],
        "forecast": [{"date": str(d.date()), "forecast": round(float(f), 2),
                      "lower": round(float(lo), 2), "upper": round(float(up), 2)}
                     for d, f, lo, up in zip(fc["date"], fc["forecast"], fc["lower"], fc["upper"])],
        "total_forecast": round(float(fc["forecast"].sum()), 2),
        "interval_note": "інтервал 10–90% із залишків останнього фолду бектесту",
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
