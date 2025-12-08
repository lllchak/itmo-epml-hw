from pathlib import Path

import typer
from loguru import logger

from src.config import PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    output_path: Path = PROCESSED_DATA_DIR / "features.csv",
) -> None:
    logger.info("Generating features...")

    ###

    logger.success("Generation complete.")


if __name__ == "__main__":
    app()
