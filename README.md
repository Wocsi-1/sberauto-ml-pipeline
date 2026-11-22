%%writefile README.md
# Финальная работа «СберАвтоподписка» — трек ML-инженер

## Задача
Предсказать, совершит ли визит на сайт целевое действие (заявка, звонок и т.д. по глоссарию).
Метрика: ROC-AUC (ориентир ~0.65). Результат: **0.635** при бейзлайнах Dummy=0.500, LogReg=0.613.

## Файлы
- `main.ipynb` — EDA, feature engineering, обучение, оценка, важность фич
- `features.py` — модуль фич (общий для ноутбука и API — гарантирует одинаковые признаки)
- `app.py` — Flask API: вход utm_*/device_*/geo_* → выход 0|1
- `car_subscription_model.pkl` — обученный пайплайн + freq-карты
- `requirements.txt` — зависимости

## Локальный запуск API
```bash
pip install -r requirements.txt
python app.py
