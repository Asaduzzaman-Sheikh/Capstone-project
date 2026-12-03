import pandas as pd
import sys
from omegaconf import DictConfig
from pathlib import Path

from src.logger import get_logger
from src.exceptions import DataValidationError
from src.utils.paths import resolve_path

logger = get_logger(__name__)

class DataValidator:
    def __init__(self, config: DictConfig):
        self.config = config
        
        # Where to read from...
        self.interim_dir = resolve_path(self.config.output.raw_artifact.interim_data_dir)
        self.train_file = self.config.output.raw_artifact.train_data_file
        self.test_file = self.config.output.raw_artifact.test_data_file
        
        
        # Validation rules:
        self.required_columns = list(self.config.data.validation.required_columns)
        self.min_rows = self.config.data.validation.min_rows
        self.max_null_fraction = self.config.data.validation.max_null_fraction
        self.expected_data_types = dict(self.config.data.validation.expected_data_types)
        
    
    def _validate_schema(self, df: pd.DataFrame, split_name: str) -> None:
        missing_columns = [col for col in self.required_columns if col not in df.columns]
        if missing_columns:
            raise DataValidationError(
                f"{split_name}: missing required columns: {missing_columns}. "
                f"Found columns: {list(df.columns)}", sys
            )
        for col, expected_dtype in self.expected_data_types.items():
            actual_dtype = str(df[col].dtype)
            if actual_dtype != expected_dtype:
                raise DataValidationError(
                    f"{split_name}: column '{col}' has dtype '{actual_dtype}', "
                    f"expected '{expected_dtype}'",
                    sys,
                )
        logger.info(f"{split_name}: schema OK ({len(df.columns)} columns)")
    
    def _validate_nulls(self, df: pd.DataFrame, split_name: str) -> None:
        null_fractions = df.isnull().mean()
        bad_columns = null_fractions[null_fractions > self.max_null_fraction]
        
        if not bad_columns.empty:
            raise DataValidationError(
                f"{split_name}: columns with null fraction exceeding {self.max_null_fraction}: "
                f"{bad_columns.to_dict()}", sys
            )
        logger.info(f"{split_name}: null fraction OK (max {null_fractions.max():.2%})")
        
    def _validate_row_count(self, df: pd.DataFrame, split_name: str) -> None:
        num_rows = len(df)
        if num_rows < self.min_rows:
                        raise DataValidationError(
                f"{split_name}: only {len(df)} rows (min required: {self.min_rows})",
                sys,
            )
        logger.info(f"{split_name}: row count OK ({len(df)} rows)")
        
    def _validate_split(self, df: pd.DataFrame, split_name: str) -> None:
        self._validate_schema(df, split_name)
        self._validate_nulls(df, split_name)
        self._validate_row_count(df, split_name)
        
    def run(self) -> None:
        try:
            for split_name, file_name in [("train", self.train_file), ("test", self.test_file)]:
                path = self.interim_dir / file_name
                
                if not path.exists():
                    raise DataValidationError(
                        f"Missing {split_name} file: {path}. Run ingestion first.",
                        sys,
                    )
                df = pd.read_csv(path)
                logger.info(f"Validating {split_name}: {path} (shape={df.shape})")
                self._validate_split(df, split_name)
                
            logger.info("Data validation passed for all splits.")
        except DataValidationError as e:
            raise 
        except Exception as e:
            raise DataValidationError(f"Validation failed: {str(e)}", sys) from e

if __name__ == "__main__":
    import hydra 
    from omegaconf import DictConfig
    
    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(config: DictConfig):
        logger.info("Starting Data Validation Process...")
        validator = DataValidator(config)
        validator.run()
        logger.info("Data Validation Process Completed Successfully.")
    
    main()  