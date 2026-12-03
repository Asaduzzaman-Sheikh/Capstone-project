import pandas as pd
import sys
from omegaconf import DictConfig

from src.logger import get_logger
from src.exceptions import DataValidationError
from src.utils.paths import resolve_path
from src.utils.text_cleaner import clean_text

logger = get_logger(__name__)


class DataPreprocessor:
    def __init__(self, config: DictConfig):
        """
        Preprocesses interim splits:
        - Cleans text (URL, digits, punctuation, stopwords, lemmatization)
        - Filters valid labels
        - Encodes labels to integers
        - Writes to data/processed/
        """
        # Input Configs (Matching your raw_artifact YAML structure)
        self.interim_dir = resolve_path(config.output.raw_artifact.interim_data_dir)
        self.train_file = config.output.raw_artifact.train_data_file
        self.test_file = config.output.raw_artifact.test_data_file
        
        # Output Configs
        self.processed_dir = resolve_path(config.output.processed_artifact.processed_data_dir)
        self.train_file_out = config.output.processed_artifact.train_processed_file
        self.test_file_out = config.output.processed_artifact.test_processed_file
        
        # Rules
        self.text_column = config.data.preprocessing.text_column
        self.target_column = config.data.preprocessing.target_column
        self.valid_labels = list(config.data.preprocessing.valid_labels) # Fixed typo
        self.label_mapping = dict(config.data.preprocessing.label_mapping)
        self.min_word_count = int(config.data.preprocessing.min_word_count)
        
    def _clean_and_encode(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """ Filter valid labels, clean text, and encode labels to integers """
        logger.info(f"Preprocessing {split_name} (input shape: {df.shape})")
        
        # Schema check
        for col in (self.text_column, self.target_column):
            if col not in df.columns:
                
                raise DataValidationError(
                    f"'{col}' missing in {split_name}. Found: {list(df.columns)}", sys
                )
                    
        before_filtering = len(df)
        
        # Filter valid labels
        df = df[df[self.target_column].isin(self.valid_labels)].copy()
        logger.info(f"Label filter: {before_filtering} -> {len(df)} rows")
        
        # Clean text
        df[self.text_column] = df[self.text_column].apply(clean_text)
        logger.info(f"Text cleaning applied to '{self.text_column}' column")
        
        # Drop rows with too few words
        df["word_count"] = df[self.text_column].str.split().str.len()
        df = df[df["word_count"] >= self.min_word_count].drop(columns=["word_count"])
        logger.info(f"Min-word filter: (>= {self.min_word_count}): {len(df)} rows remain")
        
        if df.empty:
            raise DataValidationError(
                f"All rows removed in {split_name} after preprocessing.", sys
            )
            
        # Encode labels
        df[self.target_column] = df[self.target_column].map(self.label_mapping)
        if df[self.target_column].isnull().any():
            raise DataValidationError(
                f"Label encoding produced nulls in {split_name}. "
                f"Check label_mapping vs valid_labels.", sys
            )
        logger.info(f"Encoded '{self.target_column}' -> {self.label_mapping}")
        
        return df  
        
    def run(self) -> None:
        """ Run preprocessing on train and test splits """
        try:
            self.processed_dir.mkdir(parents=True, exist_ok=True)
            
            for split_name, in_file, out_file in [
                ("train", self.train_file, self.train_file_out),
                ("test", self.test_file, self.test_file_out)
            ]:
                in_path = self.interim_dir / in_file
                if not in_path.exists():
                    raise DataValidationError(
                        f"Missing interim file: {in_path}. Run ingestion first.", sys
                    )
                    
                df = pd.read_csv(in_path)
                df = self._clean_and_encode(df, split_name)
                
                out_path = self.processed_dir / out_file
                df.to_csv(out_path, index=False)
                logger.info(f"Saved processed {split_name} to {out_path}")
                
            logger.info("Preprocessing pipeline completed successfully.")

        except DataValidationError:
            raise 
        except Exception as e:
            raise DataValidationError(f"Preprocessing failed: {str(e)}", sys) from e
        
if __name__ == "__main__":
    import hydra 
    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(config: DictConfig):
        logger.info("Starting Data Preprocessing Process...")
        preprocessor = DataPreprocessor(config)
        preprocessor.run()
        logger.info("Data Preprocessing Process Completed Successfully.")
    main()