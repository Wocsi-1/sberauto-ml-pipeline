"""Модуль feature engineering для модели СберАвтоподписки.
Используется и в ноутбуке (обучение), и в app.py (API) — гарантирует одинаковые фичи."""
import pandas as pd

SOCIAL_SOURCES = ['QxAxdyPLuQMEcrdZWdWb','MvfHsxITijuriZxsqZqt','ISrKoXQCxqqYvAZICvjs',
                  'IZEXUFLARCUMynmHNBGo','PlbkrSYoHuZBWfYjYnfw','gVRrcxiDQubJiljoTbGm']
ORGANIC_MEDIUM = ['organic', 'referral', '(none)']
CAT_COLS = ['utm_medium', 'device_category', 'device_os', 'device_browser']

def make_features(df: pd.DataFrame, freq_maps=None) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    # Числовые и бинарные интерпретируемые признаки
    X['visit_number'] = pd.to_numeric(df['visit_number'], errors='coerce').fillna(1).astype(int)
    dt = pd.to_datetime(df['visit_date'].astype(str) + ' ' + df['visit_time'].astype(str), errors='coerce')
    X['hour'] = dt.dt.hour.fillna(12).astype(int)
    X['day_of_week'] = dt.dt.dayofweek.fillna(3).astype(int)
    X['is_organic'] = df['utm_medium'].isin(ORGANIC_MEDIUM).astype(int)          # органический трафик (глоссарий)
    X['is_social'] = df['utm_source'].isin(SOCIAL_SOURCES).astype(int)          # реклама в соцсетях (глоссарий)
    X['is_mobile'] = (df['device_category'] == 'mobile').astype(int)
    X['is_msk_spb'] = df['geo_city'].astype(str).str.contains(
        'Moscow|Moskva|Petersburg|Peterburg', case=False, na=False).astype(int) # города присутствия
    # Frequency-encoding высококардинальных колонок (популярность канала/кампании/города)
    if freq_maps:
        for col, m in freq_maps.items():
            X[f'freq_{col}'] = df[col].map(m).fillna(0.0)
    # Категориальные колонки под One-Hot
    for col in CAT_COLS:
        X[col] = df[col].fillna('unknown').astype(str)
    return X
