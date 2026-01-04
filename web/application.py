import os
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config_reader import read_config
from src.logger import get_logger

logger = get_logger(__name__)

# Load configuration using our Pydantic-based reader
# This ensures all paths and parameters are validated
try:
    config = read_config("config/config.yaml")
    web_cfg = config.web
    # We need proc_cfg to know the exact shift used during training
    proc_cfg = config.data_processing
except Exception as e:
    logger.error(f"Failed to load configuration: {e}")
    raise

# Pre-load the model to memory for fast inference
model_path = Path(config.data_ingestion.artifact_dir) / "models" / web_cfg.model_name

if not model_path.exists():
    logger.error(
        f"Model file not found at {model_path}. Please run the training pipeline first."
    )
    raise FileNotFoundError(f"Model file missing: {model_path}")

try:
    model = joblib.load(model_path)
    logger.info(f"Model {web_cfg.model_name} loaded successfully.")
except Exception as e:
    logger.error(f"Error loading model file: {e}")
    raise

app = FastAPI(
    title="Tap30 Ride Demand Prediction API",
    description="API for predicting taxi demand based on Tehran's shifted time logic.",
)


class DemandRequest(BaseModel):
    # User provides current real-world time in Tehran
    hour_of_day: int = Field(
        ..., ge=0, le=23, description="Real hour of the day (0-23)"
    )
    day: int = Field(..., ge=0, description="Day index starting from 0")
    row: int = Field(..., ge=0, le=7, description="Grid row index")
    col: int = Field(..., ge=0, le=7, description="Grid column index")


class DemandResponse(BaseModel):
    demand: int
    status: str = "success"


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=DemandResponse)
def predict_demand(request: DemandRequest):
    """
    Predicts demand by aligning the input time with the model's training logic.
    """
    try:
        # Since our model was trained on (original_time + 18),
        # it expects '18' as the value for 6 PM.
        # If the user sends hour_of_day=18, we can pass it directly.

        # We create the feature dataframe exactly as the model expects
        features = pd.DataFrame(
            [
                {
                    "hour_of_day": request.hour_of_day,
                    "day": request.day,
                    "row": request.row,
                    "col": request.col,
                }
            ]
        )

        # Performance: RandomForest predicts a float, we round it as demand is a count
        prediction = model.predict(features)[0]
        result = int(round(prediction))

        logger.info(
            f"Prediction: {result} for Hour: {request.hour_of_day}, "
            f"Location: ({request.row},{request.col})"
        )

        return DemandResponse(demand=result)

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500, detail="Error processing prediction request."
        )


if __name__ == "__main__":
    # Use environment variables for host/port to support Docker deployment
    server_host = os.getenv("WEB_HOST", web_cfg.host)
    server_port = int(os.getenv("WEB_PORT", web_cfg.port))

    logger.info(f"Starting web server on {server_host}:{server_port}")
    uvicorn.run(app, host=server_host, port=server_port, log_level="info")
