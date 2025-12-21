from typing import Any

import mlflow
import pandas as pd
from loguru import logger
from mlflow.exceptions import MlflowException
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

MODEL_CONFIGS = {
    "random_forest": {
        "class": RandomForestClassifier,
        "default_params": {
            "n_estimators": 1,
            "max_depth": 1,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "random_state": 42,
            "n_jobs": -1,
        },
    },
    "logistic_regression": {
        "class": LogisticRegression,
        "default_params": {
            "C": 0.2,
            "max_iter": 1,
            "random_state": 42,
            "n_jobs": -1,
        },
    },
    "svm": {
        "class": SVC,
        "default_params": {
            "C": 0.2,
            "kernel": "rbf",
            "probability": True,
            "random_state": 42,
        },
    },
    "knn": {
        "class": KNeighborsClassifier,
        "default_params": {
            "n_neighbors": 1,
            "n_jobs": -1,
        },
    },
    "decision_tree": {
        "class": DecisionTreeClassifier,
        "default_params": {
            "max_depth": 50,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
    },
    "gradient_boosting": {
        "class": GradientBoostingClassifier,
        "default_params": {
            "n_estimators": 1,
            "learning_rate": 0.001,
            "max_depth": 50,
            "random_state": 42,
        },
    },
    "adaboost": {
        "class": AdaBoostClassifier,
        "default_params": {
            "n_estimators": 1,
            "learning_rate": 0.01,
            "random_state": 42,
        },
    },
    "xgboost": {
        "class": XGBClassifier,
        "default_params": {
            "n_estimators": 1,
            "max_depth": 50,
            "learning_rate": 0.001,
            "random_state": 42,
            "n_jobs": -1,
            "use_label_encoder": False,
            "eval_metric": "logloss",
        },
    },
}


def get_or_create_experiment(experiment_name: str) -> Any:
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)

        if experiment is None:
            logger.info(f"Experiment '{experiment_name}' does not exist. Creating...")
            experiment_id = mlflow.create_experiment(experiment_name)
            experiment = mlflow.get_experiment(experiment_id)
        elif experiment.lifecycle_stage == "deleted":
            logger.warning(f"Experiment '{experiment_name}' is deleted. Creating new experiment...")
            new_experiment_name = f"{experiment_name}_{int(pd.Timestamp.now().timestamp())}"
            logger.info(f"Creating new experiment: {new_experiment_name}")
            experiment_id = mlflow.create_experiment(new_experiment_name)
            experiment = mlflow.get_experiment(experiment_id)

        logger.info(f"Using experiment: {experiment.name} (ID: {experiment.experiment_id})")
        return experiment.experiment_id

    except MlflowException as e:
        if "RESOURCE_DOES_NOT_EXIST" in str(e):
            logger.info(f"Experiment '{experiment_name}' does not exist. Creating...")
            return mlflow.create_experiment(experiment_name)

        if "Cannot set a deleted experiment" in str(e):
            logger.warning(f"Experiment '{experiment_name}' is deleted. Creating new experiment...")
            new_experiment_name = f"{experiment_name}_{int(pd.Timestamp.now().timestamp())}"
            logger.info(f"Creating new experiment: {new_experiment_name}")
            return mlflow.create_experiment(new_experiment_name)

        raise
