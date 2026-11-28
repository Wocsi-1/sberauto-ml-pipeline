"""Предсказание. Запуск: python predict.py (тестовый пример).
Загружает data/pipeline.pkl — тот же путь, куда сохраняет pipeline.py."""
import time
from pathlib import Path

import joblib
import pandas as pd

import features

MODEL_PATH = Path("data/pipeline.pkl")
_BUNDLE = None

DEFAULTS = {'visit_number': 1, 'visit_date': '2022-01-01', 'visit_time': '12:00:00',
            'utm_source': 'unknown', 'utm_medium': 'unknown', 'utm_campaign': 'unknown',
            'device_category': 'unknown', 'device_os': 'unknown',
            'device_browser': 'unknown', 'geo_country': 'unknown', 'geo_city': 'unknown'}


def _load():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = joblib.load(MODEL_PATH)  # та же сериализация, что при сохранении
    return _BUNDLE


def predict(data: dict) -> dict:
    """Единственная реализация predict()."""
    t0 = time.time()
    b = _load()
    row = {**DEFAULTS, **(data or {})}
    X = features.make_features(pd.DataFrame([row]), b["freq_maps"])
    for col, (lo, hi) in b["clip_bounds"].items():  # границы из TRAIN, не из входной выборки
        if col in X.columns:
            X[col] = X[col].clip(lo, hi)
    proba = float(b["pipeline"].predict_proba(X)[0, 1])
    return {"prediction": int(proba >= 0.5),
            "probability": round(proba, 4),
            "latency_sec": round(time.time() - t0, 3)}


if __name__ == "__main__":
    print(predict({"utm_source": "MvfHsxITijuriZxsqZqt", "utm_medium": "cpm",
                   "utm_campaign": "FTjNLDyTrXaWYgZymFkV", "device_category": "mobile",
                   "device_os": "Android", "device_browser": "Chrome",
                   "geo_country": "Russia", "geo_city": "Moscow",
                   "visit_number": 1, "visit_date": "2022-02-01", "visit_time": "10:15:00"}))