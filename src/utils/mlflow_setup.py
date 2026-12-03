import os 
import sys
import mlflow

from omegaconf import DictConfig
from src.logger import get_logger
from src.exceptions import MlflowSetupError

logger = get_logger(__name__)


def setup_mlflow() -> None:
    try:
        # Set the MLflow tracking URI to the local mlruns directory
        uri = os.getenv("MLFLOW_TRACKING_URI")
        username = os.getenv("MLFLOW_TRACKING_USERNAME")
        password = os.getenv("MLFLOW_TRACKING_PASSWORD")
        
        if not all([uri, username, password]):
            raise MlflowSetupError(
                "Missing MLflow credentials. Check your .env file for:\n"
                "  MLFLOW_TRACKING_URI\n"
                "  MLFLOW_TRACKING_USERNAME\n"
                "  MLFLOW_TRACKING_PASSWORD", sys
            )
        # Set the global tracking URI and credentials
        mlflow.set_tracking_uri(uri)
        os.environ["MLFLOW_TRACKING_USERNAME"] = username
        os.environ["MLFLOW_TRACKING_PASSWORD"] = password
        
        logger.info(f"MLflow tracking URI set to -> {uri}")
        
    except MlflowSetupError:
        raise
    except Exception as e:
        raise MlflowSetupError(f"MLflow setup failed: {str(e)}", sys) from e