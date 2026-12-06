import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from demand import config as C  # noqa: E402
from demand.data import load_holidays, load_panel  # noqa: E402
from demand.features import make_features  # noqa: E402
from demand.metrics import rmsle, wape  # noqa: E402

SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="module")
def panel():
    return load_panel(SAMPLE, n_stores=2, n_families=3)


def test_metrics():
    y = np.array([10., 20., 30.])
    assert rmsle(y, y) == 0
    assert wape(y, y) == 0
    assert wape(y, y * 1.1) == pytest.approx(10.0)


def test_panel_is_complete_grid(panel):
    n_days = panel["date"].nunique()
    assert (panel.groupby(["store_nbr", "family"]).size() == n_days).all()


def test_no_leakage_in_features(panel):
    """Зміна продажів у день d не повинна впливати на ознаки рядків з date < d + H."""
    hol = set(load_holidays(SAMPLE)["date"])
    cats = {c: sorted(panel[c].unique().tolist()) for c in C.CATEGORICAL}
    f1, cols = make_features(panel, hol, cats)

    d = panel["date"].max() - pd.Timedelta(days=60)
    p2 = panel.copy()
    p2.loc[p2["date"] == d, "sales"] *= 10
    f2, _ = make_features(p2, hol, cats)

    safe = f1["date"] < d + pd.Timedelta(days=C.HORIZON)
    pd.testing.assert_frame_equal(f1.loc[safe, cols].reset_index(drop=True),
                                  f2.loc[safe, cols].reset_index(drop=True))


def test_all_lags_not_below_horizon():
    assert min(C.LAGS) >= C.HORIZON


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module=None):
    out = tmp_path_factory.mktemp("art")
    import os
    env = {**os.environ}
    # навчаємо мінімальну модель у тимчасовий каталог
    code = (
        "import demand.config as C; from pathlib import Path; "
        f"C.MODELS_DIR=Path(r'{out}'); C.REPORTS_DIR=Path(r'{out}'); "
        f"C.ARTIFACTS_PATH=C.MODELS_DIR/'a.joblib'; C.METRICS_PATH=C.MODELS_DIR/'m.json'; "
        "import demand.train as T; import argparse; "
        f"T.main(argparse.Namespace(data_dir=r'{SAMPLE}', stores=2, families=2, folds=1, prophet_series=0))"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, env=env, capture_output=True)
    env_vars = {"ARTIFACTS_PATH": str(out / "a.joblib"), "METRICS_PATH": str(out / "m.json")}
    os.environ.update(env_vars)
    sys.modules.pop("api.app", None)
    return importlib.import_module("api.app").app.test_client()


def test_api_series_and_forecast(client):
    s = client.get("/series").json
    body = {"store_nbr": s["store_nbr"][0], "family": s["family"][0]}
    r = client.post("/forecast", json=body)
    assert r.status_code == 200
    fc = r.json["forecast"]
    assert len(fc) == C.HORIZON
    assert all(x["lower"] <= x["forecast"] <= x["upper"] for x in fc)


def test_api_promo_effect_and_validation(client):
    s = client.get("/series").json
    body = {"store_nbr": s["store_nbr"][0], "family": s["family"][0]}
    assert client.post("/forecast", json={**body, "promo": [1] * 3}).status_code == 400
    assert client.post("/forecast", json={"store_nbr": 999, "family": "X"}).status_code == 404
    assert client.post("/forecast", json={"family": "X"}).status_code == 400
    assert client.post("/forecast", data="oops").status_code == 400
