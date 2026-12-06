"""Метрики прогнозування попиту."""
import numpy as np


def rmsle(y_true, y_pred) -> float:
    """Метрика змагання Kaggle Store Sales."""
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def wape(y_true, y_pred) -> float:
    """Weighted APE = sum|e| / sum(y): стійка до нульових продажів, добре для рітейлу."""
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom else float("nan")


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def bias(y_true, y_pred) -> float:
    """Систематичне зміщення, %: >0 = переоцінюємо попит (надлишок запасів)."""
    denom = np.sum(y_true)
    return float((np.sum(y_pred) - denom) / denom * 100) if denom else float("nan")


def report(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    return {"RMSLE": rmsle(y_true, y_pred), "WAPE_%": wape(y_true, y_pred),
            "MAE": mae(y_true, y_pred), "Bias_%": bias(y_true, y_pred)}
