from src.config_reader import read_config
from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src.logger import get_logger
from src.model_training import ModelTraining

logger = get_logger(__name__)

data_ingestion = DataIngestion(read_config("config/config.yaml"))
data_ingestion.run()

data_processing = DataProcessing(read_config("config/config.yaml"))
data_processing.run()

model_training = ModelTraining(read_config("config/config.yaml"))
model_training.run()
