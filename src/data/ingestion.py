import pandas as pd 
import shutil 
import sys
from pathlib import Path
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from src.logger import get_logger
from src.exceptions import DataIngestionError
from src.utils.paths import resolve_path 

logger = get_logger(__name__)

class DataIngestor:
    def __init__(self, config: DictConfig):
        # Source Configs (Where data comes from)
        self.source_dir = resolve_path(config.data.data_source.raw_data_dir)
        self.source_file = config.data.data_source.raw_data_file
        
        # Destination Configs (Where data will be stored)
        self.raw_dir = resolve_path(config.output.raw_artifact.raw_data_dir)
        self.raw_file = config.output.raw_artifact.raw_data_file
        
        
        # Interim Configs (Where split data will be stored)
        self.interim_dir = resolve_path(config.output.raw_artifact.interim_data_dir)
        self.train_file = config.output.raw_artifact.train_data_file
        self.test_file = config.output.raw_artifact.test_data_file
        
        # Split Configs
        self.test_size = config.data.split.test_size
        self.random_state = config.data.split.random_state
        
    def _fetch_to_raw(self) -> Path:
        source_path = self.source_dir / self.source_file
        destination_path = self.raw_dir / self.raw_file
        
        try:
            logger.info(f"Fetching raw data from source: {source_path}...")
            if not source_path.exists():
                raise FileNotFoundError(f"Source file not found at: {source_path}")
            # Ensure the raw data directory exists
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination_path)
            logger.info(f"Successfully saved raw artifact to: {destination_path}")
            
            return destination_path
        except Exception as e:
            raise DataIngestionError(f"Failed to fetch raw data: {str(e)}", sys) from e
        
    def _process_and_split(self):
        """ Process the raw data and split it into training and testing datasets."""
        """ Then save the split datasets to the interim directory."""
        
        try:
            # Ensure the raw data file exists
            raw_path = self.raw_dir / self.raw_file
            if not raw_path.exists():
                logger.warning(f"Raw data missing at: {raw_path}. Triggering fetch...")
                self._fetch_to_raw()
                
            # Read the raw data
            logger.info(f"Reading raw data from: {raw_path}")
            df = pd.read_csv(raw_path)
            
            if df.empty:
                raise ValueError("The raw data file is empty. Cannot proceed with splitting!")
            
            # Split the data into training and testing sets
            logger.info(
                f"Splitting data with test_size = {self.test_size}, "
                f"Random state = {self.random_state}..."
            )
            train_df, test_df = train_test_split(
                df, test_size=self.test_size, random_state=self.random_state, shuffle=True
            )
            
            # Save the split datasets to the interim directory
            self.interim_dir.mkdir(parents=True, exist_ok=True)
            
            train_path = self.interim_dir / self.train_file
            test_path = self.interim_dir / self.test_file
            
            logger.info(f"Saving training data to: {train_path} with {len(train_df)} records.")
            train_df.to_csv(train_path, index=False)
            
            logger.info(f"Saving testing data to: {test_path} with {len(test_df)} records.")
            test_df.to_csv(test_path, index=False)
            
            logger.info("Data ingestion pipeline completed successfully.")
            
        except Exception as e:
            raise DataIngestionError(f"Data ingestion failed: {str(e)}", sys) from e
            
            
        
if __name__ == "__main__":
    import hydra
    from omegaconf import DictConfig
    
    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(config: DictConfig):
        logger.info("Starting Data Ingestion Process...")
        ingestor = DataIngestor(config)
        ingestor._fetch_to_raw()
        ingestor._process_and_split()
        logger.info("Data Ingestion Process Completed Successfully.")
    
    main()