# isort: skip_file
# fmt: off
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from airflow.models.dag import DAG
from airflow.providers.standard.operators.python import PythonOperator

# fmt: on

PROJECT_ROOT = Path(__file__).parent.parent

DEFAULT_ARGS = {
    "owner": "airflow",
    "depends_on_past": False,
    "email": ["admin@example.com"],
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(seconds=30),
    "start_date": datetime(2024, 1, 1),
}


sys.path.append(str(PROJECT_ROOT))


def split_data_function() -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.config import RAW_DATA_DIR
    from src.dataset.split import split_raw

    return split_raw(RAW_DATA_DIR / "titanic.csv")


def train_function() -> None:
    from src.modeling.train import main as train_main

    train_main()


with DAG(
    "titanic_ml_pipeline",
    default_args=DEFAULT_ARGS,
    description="Titanic ML pipelne",
    schedule=timedelta(days=1),
    catchup=False,
    tags=["ml", "titanic"],
) as dag:
    split_data_task = PythonOperator(
        task_id="split_data",
        python_callable=split_data_function,
        dag=dag,
    )

    train_task = PythonOperator(
        task_id="train",
        python_callable=train_function,
        dag=dag,
    )

    split_data_task >> train_task
