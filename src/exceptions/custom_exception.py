import sys
from src.logger import get_logger

# Create a logger for this module
logger = get_logger(__name__)

class CustomException(Exception):
    """
    Base exception class for the Capstone Project.
    
    This class automatically:
    1. Extracts the exact file name and line number where the error occurred.
    2. Logs the detailed error message to the console and log file.
    3. Returns a clean error message for the user.
    """
    def __init__(self, error_message: str, error_detail: sys = sys):
        super().__init__(error_message)
        
        # sys.exc_info() returns a tuple of 3 items: (type, value, traceback)
        # We only care about the traceback (exc_tb), so we use _ for the others
        _, _, exc_tb = error_detail.exc_info()
        
        # Check if the exception was actaully raised inside an except block
        if exc_tb is not None:
            # Get the file name where the error happened
            file_name = exc_tb.tb_frame.f_code.co_filename
            
            # Get the exact line number where the error happened
            line_number = exc_tb.tb_lineno
            
            # Format the detailed error message
            self.error_message = (
                f"Error occurred in python script: [{file_name}] "
                f"at line number [{line_number}] "
                f"with message: [{error_message}]"
            )
        else:
            # Fallback if the exception is raised outside an except block
            self.error_message = error_message
        
        # Automatically log the error message (No need to call logger.error() elsewhere)
        logger.error(self.error_message)
    
    def __str__(self):
        """
        This method tells Python what to print when you do:
        print(error)
        or
        raise CustomException("Something broke")
        """
        return self.error_message
    
    
# =============================================================================================
#  SPECIFIC EXCEPTIONS (Inherit from CustomException for more specific error handling)
# ===============================================================================================

class DataIngestionError(CustomException):
    """Exception raised for errors during data ingestion."""
    pass

class DataValidationError(CustomException):
    """Exception raised for errors during data validation."""
    pass
class DataPreprocessingError(CustomException):
    """Exception raised for errors during data preprocessing."""
    pass
class FeatureEngineeringError(CustomException):
    """Exception raised for errors during feature engineering."""
    pass
class ModelTrainingError(CustomException):
    """Exception raised for errors during model training."""
    pass
class ModelEvaluationError(CustomException):
    """Exception raised for errors during model evaluation."""
    pass
class MlflowSetupError(CustomException):
    """Exception raised for errors during MLflow setup."""
    pass
class ModelRegistryError(CustomException):
    """Exception raised for errors during model registry operations."""
    pass