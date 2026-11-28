import os
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = os.getenv("PROJECT_DIR", "/opt/airflow/project")

with DAG("sberauto_ml_cycle", start_date=datetime(2026, 1, 1),
         schedule=None, catchup=False) as dag:
    train = BashOperator(task_id="train",
                         bash_command=f"cd {PROJECT_DIR} && python pipeline.py")
    predict = BashOperator(task_id="predict",
                           bash_command=f"cd {PROJECT_DIR} && python predict.py")
    train >> predict