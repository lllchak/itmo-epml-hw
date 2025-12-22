from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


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
