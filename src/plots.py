from pathlib import Path

import typer
from loguru import logger

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    output_path: Path = FIGURES_DIR / "plot.png",
) -> None:
    logger.info("Generating plots...")

    ###

    logger.success("Generation complete.")


if __name__ == "__main__":
    app()
