from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from src.logger import get_logger

logger = get_logger(__name__)


# Schema definitions for validation
class DataIngestionConfig(BaseModel):
    bucket_name: str
    object_name: str
    storage_path: str
    train_ratio: float = Field(ge=0, le=1)
    artifact_dir: str


class DataProcessingConfig(BaseModel):
    shift: int


class ModelTrainingConfig(BaseModel):
    n_estimators: int
    max_samples: float
    n_jobs: int


class WebConfig(BaseModel):
    host: str
    port: int
    model_output_dir: str
    model_name: str


class Config(BaseModel):
    """Main configuration model for the project."""

    data_ingestion: DataIngestionConfig
    data_processing: DataProcessingConfig
    model_training: ModelTrainingConfig
    web: WebConfig


def read_config(config_path: str = "config/config.yaml") -> Config:
    """
    Read and validate the YAML configuration file.
    """
    path = Path(config_path)

    if not path.exists():
        logger.error(f"Configuration file not found at: {config_path}")
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    try:
        with open(path, "r") as f:
            raw_config = yaml.safe_load(f)

        # Validate data structure using Pydantic
        config_obj = Config(**raw_config)
        logger.info("Configuration loaded and validated successfully.")
        return config_obj

    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file: {e}")
        raise
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading configuration: {e}")
        raise
