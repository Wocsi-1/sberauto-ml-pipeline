"""Полный цикл обучения. Запуск: python pipeline.py
Артефакт: data/pipeline.pkl — ЕДИНЫЙ путь для pipeline.py и predict.py.
Версионная копия: data/models/model_<timestamp>.pkl.
Сериализация: joblib и при сохранении, и при загрузке."""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import features

MODEL_PATH = Path("data/pipeline.pkl")
MODELS_DIR = Path("data/models")
CLIP_COLS = ["visit_number"]  # числовые фичи с выбросами
FREQ_COLS = ["utm_source", "utm_campaign", "geo_city"]
CAT_FILL = ['utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent',
            'device_category', 'device_os', 'device_brand', 'device_browser',
            'geo_country', 'geo_city']
TARGET_ACTIONS = [
    'sub_car_claim_click', 'sub_car_claim_submit_click',
    'sub_open_dialog_click', 'sub_custom_question_submit_click',
    'sub_call_number_click', 'sub_callback_submit_click',
    'sub_submit_success', 'sub_car_request_submit_click']


def load_data():
    if Path("ga_sessions.pkl").exists():
        return pd.read_pickle("ga_sessions.pkl"), pd.read_pickle("ga_hits.pkl")
    sessions = pd.read_csv("ga_sessions.csv")
    hits = pd.read_csv("ga_hits.csv", usecols=["session_id", "event_action"])
    return sessions, hits


def make_dataset(sessions, hits):
    hits = hits.copy()
    hits["is_target"] = hits["event_action"].isin(TARGET_ACTIONS).astype(int)
    tgt = hits.groupby("session_id")["is_target"].max().reset_index(name="target")
    df = sessions.merge(tgt, on="session_id", how="left")
    df["target"] = df["target"].fillna(0).astype(int)
    df = df.drop_duplicates(subset=["session_id"])
    df = df.drop(columns=[c for c in ["device_model", "utm_keyword"] if c in df.columns])
    for col in CAT_FILL:
        df[col] = df[col].fillna("unknown").astype(str)
    df["visit_dt"] = pd.to_datetime(
        df["visit_date"].astype(str) + " " + df["visit_time"].astype(str), errors="coerce")
    return df


def main():
    t0 = time.time()
    sessions, hits = load_data()
    df = make_dataset(sessions, hits)

    split = df["visit_dt"].quantile(0.8)  # разбиение по времени
    train_df = df[df["visit_dt"] < split].copy()
    test_df = df[df["visit_dt"] >= split].copy()

    freq_maps = {c: train_df[c].value_counts(normalize=True) for c in FREQ_COLS}
    X_train = features.make_features(train_df, freq_maps)
    X_test = features.make_features(test_df, freq_maps)

    # Границы выбросов считаем ТОЛЬКО на train и сохраняем в бандле
    clip_bounds = {c: (float(X_train[c].quantile(0.01)), float(X_train[c].quantile(0.99)))
                   for c in CLIP_COLS}
    for c, (lo, hi) in clip_bounds.items():
        X_train[c] = X_train[c].clip(lo, hi)
        X_test[c] = X_test[c].clip(lo, hi)

    num_cols = [c for c in X_train.columns if c not in features.CAT_COLS]
    model = Pipeline([
        ("pre", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), features.CAT_COLS),
            ("num", "passthrough", num_cols)])),
        ("clf", HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.07, class_weight="balanced", random_state=42))])
    model.fit(X_train, train_df["target"])
    auc = roc_auc_score(test_df["target"], model.predict_proba(X_test)[:, 1])

    bundle = {"pipeline": model, "freq_maps": freq_maps, "clip_bounds": clip_bounds,
              "cat_cols": features.CAT_COLS, "num_cols": num_cols, "roc_auc": float(auc)}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)                      # активная модель
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / f"model_{time.strftime('%Y%m%d_%H%M%S')}.pkl")
    print(f"ROC-AUC(test)={auc:.4f} | модель: {MODEL_PATH} | {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()