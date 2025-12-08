from pathlib import Path

import typer
from loguru import logger

from src.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "test_features.csv",
    model_path: Path = MODELS_DIR / "model.pkl",
    predictions_path: Path = PROCESSED_DATA_DIR / "test_predictions.csv",
) -> None:
    logger.info("Infering model...")

    ###

    logger.success("Inference complete.")


if __name__ == "__main__":
    app()
