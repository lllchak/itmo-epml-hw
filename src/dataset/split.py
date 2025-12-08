from typing import Tuple
from pathlib import Path

import typer

from loguru import logger

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

TEST_SIZE = 0.1

app = typer.Typer()


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def split(input_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_raw(input_path)

    train, test = train_test_split(
        raw,
        test_size=TEST_SIZE,
        random_state=42,
        stratify=raw["Survived"],
    )

    return train, test

@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "titanic.csv",
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    test_path: Path = PROCESSED_DATA_DIR / "test.csv"
) -> None:
    train, test = split(input_path)

    logger.info(f"Train size: {train.shape}; Test size: {test.shape} (test size ratio = {TEST_SIZE})")

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    logger.info(f"Successfully wrote train dataset to {train_path}")
    logger.info(f"Successfully wrote test dataset to {test_path}")


if __name__ == "__main__":
    app()
