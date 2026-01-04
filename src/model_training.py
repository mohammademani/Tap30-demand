from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

from src.logger import get_logger

logger = get_logger(__name__)


class ModelTraining:
    def __init__(self, config):
        """
        Initialize Model Training with validated configuration.
        """
        self.config = config
        self.train_config = config.model_training

        artifact_dir = Path(self.config.data_ingestion.artifact_dir)
        self.processed_dir = artifact_dir / "processed"
        self.model_output_dir = artifact_dir / "models"
        self.model_output_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        """Load processed datasets."""
        try:
            logger.info("Loading processed data for training...")
            self.train_path = self.processed_dir / "train.csv"
            self.val_path = self.processed_dir / "validation.csv"

            train_df = pd.read_csv(self.train_path)
            val_df = pd.read_csv(self.val_path)
            return train_df, val_df
        except Exception as e:
            logger.error(f"Failed to load processed data: {e}")
            raise

    def build_model(self):
        """Build Random Forest model based on config parameters."""
        logger.info(
            f"Building model with n_estimators={self.train_config.n_estimators}"
        )
        return RandomForestRegressor(
            n_estimators=self.train_config.n_estimators,
            max_samples=self.train_config.max_samples,
            n_jobs=self.train_config.n_jobs,
            oob_score=True,  # فعال‌سازی امتیاز Out-of-Bag
        )

    def train_and_evaluate(self, model, train_df, val_df):
        """Train and evaluate the model, logging results to MLflow."""
        X_train = train_df.drop(columns=["demand"])
        y_train = train_df["demand"]
        X_val = val_df.drop(columns=["demand"])
        y_val = val_df["demand"]

        logger.info("Starting model training...")
        model.fit(X_train, y_train)

        # Evaluation
        y_pred = model.predict(X_val)
        # Using continuous values for RMSE calculation
        rmse = root_mean_squared_error(y_val, y_pred)
        oob_score = model.oob_score_

        logger.info(f"Training completed. RMSE: {rmse:.4f}, OOB Score: {oob_score:.4f}")
        return rmse, oob_score

    def save_model(self, model):
        """Save model using joblib and MLflow."""
        model_path = self.model_output_dir / self.config.web.model_name
        joblib.dump(model, model_path, compress=("lzma", 3))
        logger.info(f"Model saved locally at {model_path}")
        return model_path

    def run(self):
        """Orchestrate the MLflow experiment and training pipeline."""
        mlflow.set_experiment("tap30_ride_demand")

        with mlflow.start_run() as run:
            logger.info(f"Active MLflow Run ID: {run.info.run_id}")

            # Log tags and parameters
            mlflow.set_tag("developer", "python_expert")
            mlflow.log_params(self.train_config.model_dump())

            train_df, val_df = self.load_data()
            model = self.build_model()

            rmse, oob_score = self.train_and_evaluate(model, train_df, val_df)

            # Log metrics
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("oob_score", oob_score)

            # Log model to MLflow (Modern approach)
            mlflow.sklearn.log_model(model, "model")

            # Save locally for FastAPI
            self.save_model(model)

            logger.info("Model Training and MLflow logging completed.")
