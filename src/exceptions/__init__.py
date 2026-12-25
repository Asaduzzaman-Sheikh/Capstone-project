"""
Exceptions package for the Capstone Project.
Allows for clean imports: from src.exceptions import DataIngestionError
"""

from .custom_exception import (
    CustomException,
    DataIngestionError,
    DataPreprocessingError,
    DataValidationError,
    FeatureEngineeringError,
    MlflowSetupError,
    ModelEvaluationError,
    ModelRegistryError,
    ModelTrainingError,
)

# __all__ explicitly defines what is exported when someone uses `from src.exceptions import *`
__all__ = [
    "CustomException",
    "DataIngestionError",
    "DataValidationError",
    "DataPreprocessingError",
    "FeatureEngineeringError",
    "ModelTrainingError",
    "ModelEvaluationError",
    "ModelRegistryError",
    "MlflowSetupError",
]
