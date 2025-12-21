import json
import pickle  # nosec: B403
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from mlflow.models.signature import infer_signature
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RUNS_ARTIFACTS
from src.modeling import MODEL_CONFIGS, get_or_create_experiment

app = typer.Typer()


def load_data(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(processed_dir / "train.csv"), pd.read_csv(processed_dir / "test.csv")


def preprocess_data(
    df: pd.DataFrame,
    is_train: bool = True,
    scaler: StandardScaler | None = None,
    encoders: LabelEncoder | None = None,
) -> tuple[pd.DataFrame, StandardScaler | None, LabelEncoder | None]:
    df = df.copy()

    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Fare"].fillna(df["Fare"].median(), inplace=True)

    df["FamilySize"] = df["Siblings/Spouses Aboard"] + df["Parents/Children Aboard"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    df["Title"] = df["Title"].replace(
        ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"],
        "Rare",
    )
    df["Title"] = df["Title"].replace("Mlle", "Miss")
    df["Title"] = df["Title"].replace("Ms", "Miss")
    df["Title"] = df["Title"].replace("Mme", "Mrs")

    df.drop(["Name", "Siblings/Spouses Aboard", "Parents/Children Aboard"], axis=1, inplace=True)

    if is_train:
        scaler = StandardScaler()
        label_encoders = {}

        categorical_cols = ["Sex", "Title", "Pclass"]
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

        numerical_cols = ["Age", "Fare", "FamilySize"]
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

        return df, scaler, label_encoders

    if scaler is None or encoders is None:
        raise ValueError("scaler and encoders must be provided when is_train=False")

    categorical_cols = ["Sex", "Title", "Pclass"]

    for col in categorical_cols:
        if col in encoders:
            le = encoders[col]

            unique_values = df[col].unique()
            unseen_values = [val for val in unique_values if val not in le.classes_]

            if len(unseen_values) > 0:
                df[col] = df[col].apply(lambda x: -1 if x not in le.classes_ else x)  # noqa: B023

                le_classes = list(le.classes_)
                le_classes.append(-1)
                le.classes_ = np.array(le_classes)

            df[col] = le.transform(df[col])

    numerical_cols = ["Age", "Fare", "FamilySize"]
    df[numerical_cols] = scaler.transform(df[numerical_cols])

    return df, None, None


def create_model(model_type: str, model_params: Any) -> Any:
    if model_type not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model type: {model_type}. Available types: {list(MODEL_CONFIGS.keys())}"
        )

    config = MODEL_CONFIGS[model_type]
    model_class = config["class"]

    default_params = config["default_params"].copy()
    default_params.update(model_params)

    return model_class(**default_params)


def train_single_model(
    model_type: str,
    model_params: Any,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    scaler: StandardScaler,
    encoders: LabelEncoder,
) -> Any:
    model = create_model(model_type, model_params)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_val)

    y_pred_proba = model.predict_proba(x_val)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 3),
        "precision": round(float(precision_score(y_val, y_pred)), 3),
        "recall": round(float(recall_score(y_val, y_pred)), 3),
        "f1_score": round(float(f1_score(y_val, y_pred)), 3),
    }

    if y_pred_proba is not None:
        metrics["roc_auc"] = round(float(roc_auc_score(y_val, y_pred_proba)), 3)

    y_test_pred = model.predict(x_test)
    test_metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 3),
        "test_precision": round(float(precision_score(y_test, y_test_pred)), 3),
        "test_recall": round(float(recall_score(y_test, y_test_pred)), 3),
        "test_f1_score": round(float(f1_score(y_test, y_test_pred)), 3),
    }

    feature_importance = None
    if hasattr(model, "feature_importances_"):
        feature_importance = pd.DataFrame(
            {"feature": x_train.columns, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)

    model_data = {
        "model": model,
        "scaler": scaler,
        "encoders": encoders,
        "feature_columns": list(x_train.columns),
        "model_type": model_type,
        "model_params": model_params,
    }

    return {
        "model": model,
        "metrics": metrics,
        "test_metrics": test_metrics,
        "feature_importance": feature_importance,
        "model_data": model_data,
    }


@app.command()
def main(
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    experiment_name: str = "titanic-survival-prediction",
    test_size: float = 0.2,
    random_state: int = 42,
    model_types: list[str] = typer.Option(list(MODEL_CONFIGS.keys())),  # noqa: B008
    custom_params: Any = None,
) -> None:
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Models to train: {model_types}")

    if model_types == ["all"]:
        model_types = list(MODEL_CONFIGS.keys())

    experiment_id = get_or_create_experiment(experiment_name)
    mlflow.set_experiment(experiment_id=experiment_id)

    train_df, test_df = load_data(processed_dir)

    logger.info(f"Train data shape: {train_df.shape}")
    logger.info(f"Test data shape: {test_df.shape}")

    x = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )

    x_train_processed, scaler, encoders = preprocess_data(x_train, is_train=True)
    x_val_processed, _, _ = preprocess_data(x_val, is_train=False, scaler=scaler, encoders=encoders)

    x_test = test_df.drop("Survived", axis=1)
    y_test = test_df["Survived"]
    x_test_processed, _, _ = preprocess_data(
        x_test, is_train=False, scaler=scaler, encoders=encoders
    )

    model_params_dict = {}
    if custom_params:
        model_params_dict = json.loads(custom_params)

    for model_type in model_types:
        if model_type not in MODEL_CONFIGS:
            logger.warning(f"Unknown model type: {model_type}, skipping...")
            continue

        logger.info(f"\n{'='*50}")
        logger.info(f"Training {model_type}...")

        base_params = MODEL_CONFIGS[model_type]["default_params"].copy()

        if model_type in model_params_dict:
            base_params.update(model_params_dict[model_type])

        run_name = f"{model_type}_{random_state}"

        with mlflow.start_run(run_name=run_name) as run:
            logger.info(f"MLflow Run ID: {run.info.run_id}")

            mlflow.log_params(
                {
                    "test_size": test_size,
                    "random_state": random_state,
                    "model_type": model_type,
                    **base_params,
                }
            )

            result = train_single_model(
                model_type=model_type,
                model_params=base_params,
                x_train=x_train_processed,
                y_train=y_train,
                x_val=x_val_processed,
                y_val=y_val,
                x_test=x_test_processed,
                y_test=y_test,
                scaler=scaler,
                encoders=encoders,
            )

            mlflow.log_metrics(result["metrics"])
            mlflow.log_metrics(result["test_metrics"])

            mlflow.log_artifact(str(processed_dir / "train.csv"), "data")
            mlflow.log_artifact(str(processed_dir / "test.csv"), "data")

            if result["feature_importance"] is not None:
                importance_path = RUNS_ARTIFACTS / f"feature_importance_{model_type}.csv"
                result["feature_importance"].to_csv(str(importance_path), index=False)
                mlflow.log_artifact(str(importance_path))

            signature = infer_signature(
                x_train_processed, result["model"].predict(x_train_processed)
            )
            mlflow.sklearn.log_model(
                sk_model=result["model"],
                artifact_path=f"model_{model_type}",
                signature=signature,
                input_example=x_train_processed.iloc[:5],
                registered_model_name=f"titanic-survival-{model_type}",
            )

            model_path = models_dir / f"model_{model_type}.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(result["model_data"], f)

            mlflow.log_artifact(str(model_path), "local_model")

            y_test_pred = result["model"].predict(x_test_processed)
            cm = confusion_matrix(y_test, y_test_pred)

            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix - {model_type}")

            cm_path = RUNS_ARTIFACTS / f"confusion_matrix_{model_type}.png"
            plt.savefig(str(cm_path))
            mlflow.log_artifact(str(cm_path))
            plt.close()

            mlflow.set_tag("dataset", "titanic")
            mlflow.set_tag("model_type", model_type)
            mlflow.set_tag("author", "Pavel Lyulchak")

            logger.info(f"{model_type} metrics: {result['metrics']}")
            logger.info(f"{model_type} test metrics: {result['test_metrics']}")


if __name__ == "__main__":
    app()
