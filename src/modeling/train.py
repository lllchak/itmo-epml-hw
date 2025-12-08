from pathlib import Path

import typer
from loguru import logger

from src.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "features.csv",
    labels_path: Path = PROCESSED_DATA_DIR / "labels.csv",
    model_path: Path = MODELS_DIR / "model.pkl",
) -> None:
    logger.info("Training model...")

    ###

    logger.success("Training complete.")


if __name__ == "__main__":
    app()
