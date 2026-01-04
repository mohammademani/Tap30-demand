import sys
import time

from src.config_reader import read_config
from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src.logger import get_logger
from src.model_training import ModelTraining

logger = get_logger(__name__)


def run_pipeline(config_path: str):
    """
    Executes the end-to-end ML pipeline with timing and error handling.
    """
    try:
        start_time = time.time()
        logger.info(f"Pipeline execution started with config: {config_path}")

        # 1. Load Configuration
        config = read_config(config_path)

        # 2. Data Ingestion
        logger.info("Stage 1/3: Starting Data Ingestion...")
        ingestion = DataIngestion(config)
        ingestion.run()

        # 3. Data Processing
        logger.info("Stage 2/3: Starting Data Processing...")
        processing = DataProcessing(config)
        processing.run()

        # 4. Model Training
        logger.info("Stage 3/3: Starting Model Training...")
        training = ModelTraining(config)
        training.run()

        total_duration = time.time() - start_time
        logger.info(f"Pipeline completed successfully in {total_duration:.2f} seconds.")

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        # Exit with error code for CI/CD tools to detect failure
        sys.exit(1)


if __name__ == "__main__":
    # Allow passing config path from command line, default to standard path
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml"
    run_pipeline(cfg_path)
