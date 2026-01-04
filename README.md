# Tap30 Ride Demand Prediction (MLOps Pipeline)

This project implements an end-to-end MLOps pipeline to predict taxi ride demand in Tehran. It features a complete lifecycle from data ingestion from S3 cloud storage to model serving via FastAPI.

## 🏗 System Architecture
The project is designed with a modular architecture:
1. **Data Ingestion**: Syncs data from ArvanCloud S3.
2. **Data Processing**: Applies 18-hour time shift for Tehran traffic alignment.
3. **Model Training**: Uses Random Forest with MLflow tracking.
4. **Model Serving**: FastAPI endpoint for real-time inference.



##  Quick Start

### 1. Running with Docker (Recommended)
Use this if you want to run the whole project quickly:

```bash
docker-compose up --build
```
## 2. Local Development (Manual Setup)
If you want to run the code step-by-step on your machine:
Install the project as a package:
```bash
pip install -e . 

```
## 3.Run the training pipeline: 
```bash
python pipeline/run.py
```
## 4.Start the API server:
```bash
python web/application.py 
```
## Experiment Tracking
After training, you can visualize the results and metrics by running:
```bash
mlflow ui
```
## Once the server is running, go to: http://localhost:8080/docs

## Example Request Body:
Use this JSON to test the /predict endpoint:
JSON
{
  "hour_of_day": 18,
  "day": 5,
  "row": 3,
  "col": 4
}

