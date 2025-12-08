import pickle  # nosec: B403
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestClassifier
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

app = typer.Typer()


def load_data(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(processed_dir / "train.csv"), pd.read_csv(processed_dir / "test.csv")


def preprocess_data(
    df: pd.DataFrame,
    is_train: bool = True,
    scaler: StandardScaler | None = None,
    encoders: dict[str, LabelEncoder] | None = None,
) -> tuple[pd.DataFrame, StandardScaler | None, dict[str, LabelEncoder] | None]:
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
        label_encoders: dict[str, LabelEncoder] = {}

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


@app.command()
def main(
    processed_dir: Path = PROCESSED_DATA_DIR,
    model_path: Path = MODELS_DIR / "model.pkl",
    experiment_name: str = "titanic-survival-prediction",
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    logger.info(f"Experiment: {experiment_name}")

    mlflow.set_experiment(experiment_name)

    train_df, test_df = load_data(processed_dir)

    logger.info(f"Train data shape: {train_df.shape}")
    logger.info(f"Test data shape: {test_df.shape}")

    x = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )

    with mlflow.start_run() as run:
        logger.info(f"MLflow Run ID: {run.info.run_id}")

        x_train_processed, scaler, encoders = preprocess_data(x_train, is_train=True)

        x_val_processed, _, _ = preprocess_data(
            x_val, is_train=False, scaler=scaler, encoders=encoders
        )

        params = {
            "test_size": test_size,
            "random_state": random_state,
            "model_type": "RandomForest",
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
        }

        mlflow.log_params(params)

        model = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=random_state,
            n_jobs=-1,
        )

        model.fit(x_train_processed, y_train)

        y_pred = model.predict(x_val_processed)
        y_pred_proba = model.predict_proba(x_val_processed)[:, 1]

        metrics = {
            "accuracy": round(float(accuracy_score(y_val, y_pred)), 3),
            "precision": round(float(precision_score(y_val, y_pred)), 3),
            "recall": round(float(recall_score(y_val, y_pred)), 3),
            "f1_score": round(float(f1_score(y_val, y_pred)), 3),
            "roc_auc": round(float(roc_auc_score(y_val, y_pred_proba)), 3),
        }

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(str(processed_dir / "train.csv"), "data")
        mlflow.log_artifact(str(processed_dir / "test.csv"), "data")

        feature_importance = pd.DataFrame(
            {"feature": x_train_processed.columns, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)

        feature_importance.to_csv(str(RUNS_ARTIFACTS / "feature_importance.csv"), index=False)
        mlflow.log_artifact(str(RUNS_ARTIFACTS / "feature_importance.csv"))

        signature = infer_signature(x_train_processed, model.predict(x_train_processed))
        mlflow.sklearn.log_model(
            sk_model=model,
            name="titanic-model",
            signature=signature,
            input_example=x_train_processed.iloc[:5],
            registered_model_name="titanic-survival-model",
        )

        model_data = {
            "model": model,
            "scaler": scaler,
            "encoders": encoders,
            "feature_columns": list(x_train_processed.columns),
        }

        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)

        mlflow.log_artifact(str(model_path), "local_model")

        mlflow.set_tag("dataset", "titanic")
        mlflow.set_tag("model_type", "random_forest")
        mlflow.set_tag("author", "your_name")

        x_test = test_df.drop("Survived", axis=1)
        y_test = test_df["Survived"]

        x_test_processed, _, _ = preprocess_data(
            x_test, is_train=False, scaler=scaler, encoders=encoders
        )
        y_test_pred = model.predict(x_test_processed)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        mlflow.log_metric("test_accuracy", test_accuracy)

        cm = confusion_matrix(y_test, y_test_pred)
        _, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")

        plt.savefig(str(RUNS_ARTIFACTS / "confusion_matrix.png"))
        mlflow.log_artifact(str(RUNS_ARTIFACTS / "confusion_matrix.png"))
        plt.close()

        class_dist = y.value_counts().to_dict()
        mlflow.log_dict(class_dist, "class_distribution.json")

        logger.info(f"Training metrics: {metrics}")
        logger.info(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    app()
