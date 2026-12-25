import sys

import joblib
import pandas as pd
from omegaconf import DictConfig
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.exceptions import FeatureEngineeringError
from src.logger import get_logger
from src.utils.paths import resolve_path

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Transforms preprocessed text into numerical features.
    Fits on TRAIN only (no data leakage), transforms both splits.
    Saves the fitted vectorizer for production inference.
    """

    def __init__(self, config: DictConfig):
        # --- Inputs (Processed Data) ---
        self.processed_dir = resolve_path(
            config.output.processed_artifact.processed_data_dir
        )
        self.train_file = config.output.processed_artifact.train_processed_file
        self.test_file = config.output.processed_artifact.test_processed_file

        # --- Outputs (Features & Labels) ---
        self.features_dir = resolve_path(config.output.features_artifact.features_dir)
        self.train_features_file = config.output.features_artifact.train_features_file
        self.test_features_file = config.output.features_artifact.test_features_file
        self.train_labels_file = config.output.features_artifact.train_labels_file
        self.test_labels_file = config.output.features_artifact.test_labels_file

        # --- Outputs (Model Artifacts) ---
        self.models_dir = resolve_path(config.output.features_artifact.models_dir)
        self.vectorizer_file = config.output.features_artifact.vectorizer_file

        # --- Vectorizer Config (DOUBLE 'features' because YAML has it nested) ---
        self.vectorizer_type = config.features.features.vectorizer
        self.max_features = config.features.features.max_features
        self.ngram_range = tuple(config.features.features.ngram_range)
        self.min_df = config.features.features.min_df
        self.max_df = config.features.features.max_df
        self.lowercase = config.features.features.lowercase
        self.stop_words = config.features.features.stop_words

        # --- Columns ---
        self.text_column = config.data.preprocessing.text_column
        self.target_column = config.data.preprocessing.target_column

    def _get_vectorizer(self):
        """Initialize the vectorizer according to the configuration."""
        kwargs = dict(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            lowercase=self.lowercase,
            stop_words=self.stop_words,
        )
        if self.vectorizer_type == "tfidf":
            logger.info(f"Initializing TfidfVectorizer with params -> {kwargs}")
            return TfidfVectorizer(**kwargs)
        elif self.vectorizer_type == "count":
            logger.info(f"Initializing CountVectorizer with params -> {kwargs}")
            return CountVectorizer(**kwargs)
        else:
            raise FeatureEngineeringError(
                f"Unsupported vectorizer type: {self.vectorizer_type}. "
                "Supported types are 'tfidf' and 'count'.",
                sys,
            )

    def run(self) -> None:
        """Fit on training data, transform both, save features + vectorizer."""
        try:
            # 1. Verify inputs exist
            train_path = self.processed_dir / self.train_file
            test_path = self.processed_dir / self.test_file

            if not train_path.exists() or not test_path.exists():
                raise FeatureEngineeringError(
                    f"Processed data missing. Run preprocessing first. "
                    f"Looked in -> {self.processed_dir}",
                    sys,
                )

            # 2. Load processed data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logger.info(
                f"Loaded processed data. Train: {train_df.shape}, Test: {test_df.shape}"
            )

            # 3. Separate X and y
            X_train_text = train_df[self.text_column].fillna("")
            y_train = train_df[self.target_column]
            X_test_text = test_df[self.text_column].fillna("")
            y_test = test_df[self.target_column]

            # 4. Fit on TRAIN only (no data leakage)
            vectorizer = self._get_vectorizer()
            logger.info("Fitting vectorizer on training data...")
            X_train_vec = vectorizer.fit_transform(X_train_text)

            logger.info("Transforming test data...")
            X_test_vec = vectorizer.transform(X_test_text)

            logger.info(
                f"Feature shapes -> Train: {X_train_vec.shape}, Test: {X_test_vec.shape}"
            )

            # 5. Save vectorizer to models/
            self.models_dir.mkdir(parents=True, exist_ok=True)
            vectorizer_path = self.models_dir / self.vectorizer_file
            joblib.dump(vectorizer, vectorizer_path)
            logger.info(f"Saved vectorizer -> {vectorizer_path}")

            # 6. Save features (sparse .npz) and labels (csv)
            self.features_dir.mkdir(parents=True, exist_ok=True)

            save_npz(self.features_dir / self.train_features_file, X_train_vec)
            save_npz(self.features_dir / self.test_features_file, X_test_vec)
            logger.info(
                f"Saved train features -> {self.features_dir / self.train_features_file}"
            )
            logger.info(
                f"Saved test features  -> {self.features_dir / self.test_features_file}"
            )

            y_train.to_csv(self.features_dir / self.train_labels_file, index=False)
            y_test.to_csv(self.features_dir / self.test_labels_file, index=False)
            logger.info(
                f"Saved train labels -> {self.features_dir / self.train_labels_file}"
            )
            logger.info(
                f"Saved test labels  -> {self.features_dir / self.test_labels_file}"
            )

            logger.info("Feature engineering pipeline completed successfully.")

        except FeatureEngineeringError:
            raise
        except Exception as e:
            raise FeatureEngineeringError(
                f"Feature engineering failed: {str(e)}", sys
            ) from e


# --- Debug entry point (run with: python src/features/engineering.py) ---
if __name__ == "__main__":
    import hydra

    from src.logger import setup_logging

    setup_logging()

    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(config: DictConfig):
        logger.info("Starting Feature Engineering Process...")
        engineer = FeatureEngineer(config)
        engineer.run()
        logger.info("Feature Engineering Process Completed Successfully.")

    main()
