import random
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    DEMAND_VALUE_WITHHELD = -1

    def __init__(self, config):
        """
        Initialize Data Ingestion with validated configuration.
        """
        # دسترسی به کانفیگ از طریق شیء جدیدی که در مرحله قبل ساختیم
        self.config = config.data_ingestion
        self.url = f"https://{self.config.bucket_name}.{self.config.storage_path}/{self.config.object_name}"

        self.raw_dir = Path(self.config.artifact_dir) / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def download_raw_data(self) -> str:
        """Download raw data from the configured URL."""
        try:
            logger.info(f"Downloading data from: {self.url}")
            with urlopen(self.url) as response:
                return response.read().decode("utf-8")
        except Exception as e:
            logger.error(f"Failed to download data from {self.url}: {e}")
            raise

    def parse_and_split(self, raw_data: str):
        """Parse raw string into structured format and split into sets."""
        try:
            numbers = [int(x) for x in raw_data.strip().split()]
            total_periods, n_cols, n_rows = numbers[:3]
            data_values = numbers[3:]

            logger.info(f"Metadata: {total_periods} periods, {n_rows}x{n_cols} grid")

            structured_data = []
            test_data = []

            for t in range(total_periods):
                offset = t * n_rows * n_cols
                for row in range(n_rows):
                    for col in range(n_cols):
                        demand = data_values[offset + row * n_cols + col]
                        record = [t, row, col, demand]

                        if demand == self.DEMAND_VALUE_WITHHELD:
                            test_data.append(record)
                        else:
                            structured_data.append(record)

            # Shuffle for better training distribution
            random.shuffle(structured_data)

            split_idx = int(len(structured_data) * self.config.train_ratio)
            train_data = structured_data[:split_idx]
            val_data = structured_data[split_idx:]

            return train_data, val_data, test_data
        except Exception as e:
            logger.error(f"Error during data parsing and splitting: {e}")
            raise

    def save_data(self, train, val, test):
        """Save datasets to CSV using Pandas for efficiency."""
        columns = ["time", "row", "col", "demand"]
        datasets = {"train": train, "validation": val, "test": test}

        for name, data in datasets.items():
            output_path = self.raw_dir / f"{name}.csv"
            pd.DataFrame(data, columns=columns).to_csv(output_path, index=False)
            logger.info(f"Saved {name} set to {output_path} ({len(data)} records)")

    def run(self):
        """Orchestrate the ingestion process."""
        logger.info("Starting Data Ingestion pipeline...")

        raw_content = self.download_raw_data()
        train, val, test = self.parse_and_split(raw_content)
        self.save_data(train, val, test)

        logger.info("Data Ingestion pipeline completed successfully.")
