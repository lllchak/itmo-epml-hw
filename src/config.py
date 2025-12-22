from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


def _get_proj_root() -> Path:
    return Path(__file__).resolve().parents[1]


class PathsConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EPML_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    proj_root: Path = Field(
        default_factory=_get_proj_root,
        description="Корневая директория проекта",
    )

    @property
    def data_dir(self) -> Path:
        """Директория с данными."""
        return self.proj_root / "data"

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_data_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def external_data_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def models_dir(self) -> Path:
        return self.proj_root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.proj_root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def runs_artifacts(self) -> Path:
        return self.proj_root / "mlruns/artifacts"


_config = PathsConfig()

PROJ_ROOT = _config.proj_root
DATA_DIR = _config.data_dir
RAW_DATA_DIR = _config.raw_data_dir
INTERIM_DATA_DIR = _config.interim_data_dir
PROCESSED_DATA_DIR = _config.processed_data_dir
EXTERNAL_DATA_DIR = _config.external_data_dir
MODELS_DIR = _config.models_dir
REPORTS_DIR = _config.reports_dir
FIGURES_DIR = _config.figures_dir
RUNS_ARTIFACTS = _config.runs_artifacts

try:
    from tqdm import tqdm

    logger.remove(0)
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass
