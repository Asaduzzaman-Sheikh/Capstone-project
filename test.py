import sys
import hydra
from omegaconf import DictConfig
from pathlib import Path
import pandas as pd

from src.logger import get_logger, setup_logging
from src.data.ingestion import DataIngestor
from src.exceptions import DataIngestionError
from src.utils.paths import resolve_path

setup_logging()
logger = get_logger(__name__)

@hydra.main(config_path="configs", config_name="config", version_base=None)
def run_test(config: DictConfig):
    logger.info("=" * 60)
    logger.info("Starting Data Ingestion Test")
    logger.info("=" * 60)
    
    source_csv = resolve_path(config.data.data_source.raw_data_dir) / config.data.data_sorce.raw_data_file
    logger.info(f"Source CSV path: {source_csv}")
    if not source_csv.exists():
        logger.critical(
            f"❌ Source file missing at {source_csv}. "
            f"Ingestion cannot be tested without real source data."
        )
        sys.exit(1)
    real_source_df = pd.read_csv(source_csv)
    logger.info(f"Real source data shape: {real_source_df.shape}")
    
    try:
        # Clean up any existing data artifacts
        raw_dir = resolve_path(config.output.raw_artifact.raw_data_dir)
        raw_file_path = config.output.raw_artifact.raw_data_file
        raw_file = raw_dir / raw_file_path
        if raw_file.exists():
            logger.info(f"Removing existing raw data file: {raw_file}")
            raw_file.unlink() # The unlin() method removes the file from the filesystem.
            
        interim_dir = resolve_path(config.output.raw_artifact.interim_data_dir)
        
        for f in interim_dir.glob("*.csv"): # glob() method returns an iterator of all files matching the pattern
            f.unlink()  # Remove interim files if they exist
            logger.info(f"Removing existing interim data file: {f}")
        
        try:
            ingestor = DataIngestor(config)
            ingestor._fetch_to_raw()
            ingestor._process_and_split()
            
            # Verify artifacts against the real source data
            assert raw_file.exists(), f"Raw artifact missing at {raw_file}"
            logger.info(f"✅ Raw artifact exists at {raw_file}")
            
            
        
        except DataIngestionError as e:
            logger.critical(f"❌ Data Ingestion Test Failed: {e}")
            sys.exit(1)
    except Exception as e:
        logger.critical(f"❌ Error during cleanup: {e}")
        sys.exit(1)
    
        