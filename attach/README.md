# СберАвтоподписка: предсказание целевого действия (ML-инженер)

По логам GA (1.86 млн визитов, 15.7 млн событий) предсказываем, совершит ли визит
целевое действие (заявка/звонок). CR ≈ 2.7%, разбиение по времени, метрика ROC-AUC.

## Структура
- `main.ipynb` — EDA, feature engineering, сравнение моделей (исследование)
- `features.py` — общий модуль фич для обучения и инференса
- `pipeline.py` — обучение: данные → фичи → HGB → `data/pipeline.pkl` (+ копия в `data/models/`)
- `predict.py` — инференс: загружает `data/pipeline.pkl`, одна функция `predict()`
- `app.py` — Flask API (`/predict`, `/health`), использует `predict.predict`
- `dags/sberauto_dag.py` — Airflow DAG: train → predict

## Гарантии пайплайна
- Единый путь модели `data/pipeline.pkl` в pipeline.py и predict.py.
- Сериализация joblib и при сохранении, и при загрузке.
- Границы выбросов (квантили 1%/99% для visit_number) считаются на TRAIN,
  сохраняются в бандле и применяются при инференсе.
- Frequency-encoding считается только на train (защита от утечки).

## Запуск
pip install -r requirements.txt
python pipeline.py     # обучение, ~1 мин
python predict.py      # тестовое предсказание
python app.py          # API на 127.0.0.1:5000

curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"utm_medium\":\"cpm\",\"device_category\":\"mobile\",\"geo_city\":\"Moscow\"}"

## Airflow
1. Смонтируйте проект в контейнер (например, /opt/airflow/project) и папку dags в /opt/airflow/dags.
2. docker compose up -d; в UI запустите DAG sberauto_ml_cycle (или
   airflow dags test sberauto_ml_cycle 2026-01-01).
3. Оба таска (train, predict) должны завершиться success.

## Результат
ROC-AUC(test) = 0.6349 (Dummy 0.500, LogReg 0.613). Время ответа API < 0.2 сек.
Датасеты в репозиторий не входят (см. .gitignore).