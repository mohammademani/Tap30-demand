from pathlib import Path

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


class DataProcessing:
    def __init__(self, config):
        """
        Initialize Data Processing with validated configuration.
        """
        self.config = config
        self.proc_config = config.data_processing

        # Path management using Pathlib
        artifact_dir = Path(self.config.data_ingestion.artifact_dir)
        self.raw_dir = artifact_dir / "raw"
        self.processed_dir = artifact_dir / "processed"

        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_raw_data(self):
        """Load the split datasets from the raw directory."""
        try:
            logger.info(f"Loading raw datasets from {self.raw_dir}")
            train = pd.read_csv(self.raw_dir / "train.csv")
            val = pd.read_csv(self.raw_dir / "validation.csv")
            test = pd.read_csv(self.raw_dir / "test.csv")
            return train, val, test
        except FileNotFoundError as e:
            logger.error(f"Raw data files not found: {e}")
            raise

    def _process_single_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineers temporal features: hour_of_day and day,
        applying the best_shift found during analysis.
        """
        # Ensure correct order before processing
        df = df.sort_values(by=["time", "row", "col"]).reset_index(drop=True)

        # Applying time shift to align peak demands
        df["time"] = df["time"] + self.proc_config.shift

        # Feature Engineering
        df["hour_of_day"] = df["time"] % 24
        df["day"] = df["time"] // 24

        # Remove the raw time column as it's no longer needed for training
        return df.drop(columns=["time"])

    def process_data(self, train, val, test):
        """Apply processing to all splits consistently."""
        logger.info("Applying feature engineering to all splits...")
        train_proc = self._process_single_dataset(train)
        val_proc = self._process_single_dataset(val)
        test_proc = self._process_single_dataset(test)
        return train_proc, val_proc, test_proc

    def save_processed_data(self, train, val, test):
        """Save the final engineered features to the processed directory."""
        column_order = ["hour_of_day", "day", "row", "col", "demand"]

        datasets = {"train": train, "validation": val, "test": test}

        for name, df in datasets.items():
            output_path = self.processed_dir / f"{name}.csv"
            # Reorder columns and save
            df[column_order].to_csv(output_path, index=False)
            logger.info(f"Saved processed {name} data to {output_path}")

    def run(self):
        """Orchestrate the data processing pipeline."""
        logger.info("Data Processing pipeline started.")

        train_raw, val_raw, test_raw = self.load_raw_data()

        train_proc, val_proc, test_proc = self.process_data(
            train_raw, val_raw, test_raw
        )

        self.save_processed_data(train_proc, val_proc, test_proc)

        logger.info("Data Processing pipeline completed successfully.")
