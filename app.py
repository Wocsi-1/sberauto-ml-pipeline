"""API для предсказания целевого действия СберАвтоподписки.
Запуск:  pip install -r requirements.txt  ->  python app.py
Проверка: см. README.md (curl-пример)."""
from flask import Flask, request, jsonify
import joblib, time
import pandas as pd
import features

app = Flask(__name__)
BUNDLE = joblib.load('car_subscription_model.pkl')
MODEL, FREQ = BUNDLE['pipeline'], BUNDLE['freq_maps']

DEFAULTS = {'visit_number': 1, 'visit_date': '2022-01-01', 'visit_time': '12:00:00',
            'utm_source': 'unknown', 'utm_medium': 'unknown', 'utm_campaign': 'unknown',
            'utm_adcontent': 'unknown', 'device_category': 'unknown', 'device_os': 'unknown',
            'device_brand': 'unknown', 'device_browser': 'unknown',
            'geo_country': 'unknown', 'geo_city': 'unknown'}

@app.route('/predict', methods=['POST', 'GET'])
def predict():
    t0 = time.time()
    data = request.get_json(silent=True) or request.args.to_dict()
    for k, v in DEFAULTS.items():
        data.setdefault(k, v)
    X = features.make_features(pd.DataFrame([data]), FREQ)
    proba = float(MODEL.predict_proba(X)[0, 1])
    return jsonify({'prediction': int(proba >= 0.5),   # 0|1 по требованию ТЗ
                    'probability': round(proba, 4),
                    'latency_sec': round(time.time() - t0, 3)})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
