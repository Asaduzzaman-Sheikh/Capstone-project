import pandas as pd
import sys
import joblib
import mlflow
import mlflow.sklearn

from dotenv import load_dotenv
from omegaconf import DictConfig
from scipy.sparse import load_npz
from src.utils.mlflow_setup import setup_mlflow
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import  accuracy_score, f1_score, precision_score, recall_score

from src.exceptions import ModelTrainingError
from src.logger import get_logger
from src.utils.paths import resolve_path

logger = get_logger(__name__)

class ModelTrainer:
    def __init__(self, config: DictConfig):
        
        # Inputs Configs
        self.features_dir = resolve_path(config.output.features_artifact.features_dir)
        self.train_features_file = config.output.features_artifact.train_features_file
        self.test_features_file = config.output.features_artifact.test_features_file
        self.train_labels_file = config.output.features_artifact.train_labels_file
        self.test_labels_file = config.output.features_artifact.test_labels_file
        
        # Ouputs Configs
        self.models_dir = resolve_path(config.output.model_artifact.model_dir)
        self.cadidate_model_file = config.output.model_artifact.candidate_model_file
        self.best_model_file = config.output.model_artifact.best_model_file
        
        # Model Configs
        self.model_type = config.model.model.type
        self.random_state = config.model.model.random_state
        self.cv_folds = config.model.model.cv_folds
        self.scoring = config.model.model.scoring
        self.param_grid = {k: list(v) for k, v in config.model.model.param_grid.items()}
        self.validation_size = config.model.model.validation_size
    def run(self):
        try:
            logger.info(f"Loading features matrix...")
            X_train_full = load_npz(self.features_dir / self.train_features_file)
            X_test = load_npz(self.features_dir / self.test_features_file)
            y_train_full = pd.read_csv(self.features_dir / self.train_labels_file).iloc[:, 0]
            y_test = pd.read_csv(self.features_dir / self.test_labels_file).iloc[:, 0]
            
            logger.info(f"Data loaded -> X_train: {X_train_full.shape}, X_test: {X_test.shape}")
            logger.info(f"Splitting training data into train/validation sets (val_size = {self.validation_size})...")
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full, y_train_full,
                test_size = self.validation_size,
                random_state = self.random_state,
                stratify = y_train_full
            )
            logger.info(
                f"Train/Validation split -> X_train: {X_train.shape}, X_val: {X_val.shape}, "
                f"X_test: {X_test.shape}, y_train: {y_train.shape}, y_val: {y_val.shape}, y_test: {y_test.shape}"
            )
            
            # Base Model
            if self.model_type != "xgboost":
                raise ModelTrainingError(
                    f"Unsupported model type: {self.model_type}. Currently, only 'xgboost' is supported."
                )
            base_model = XGBClassifier(
                use_label_encoder = False,
                eval_metric = "logloss",
                random_state = self.random_state
            )
            
            # Grid Search
            logger.info(f"Starting GridSearchCV (cv={self.cv_folds}, scoring={self.scoring})...")
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=self.param_grid,
                cv=self.cv_folds,
                scoring=self.scoring,
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            logger.info(f"Best Params: {grid_search.best_params_}")
            logger.info(f"Best CV Score: {grid_search.best_score_:.4f}")
            
            # Log every combination to MLflow (as nested runs)
            for params, mean_score, std_score in zip(
                grid_search.cv_results_['params'],
                grid_search.cv_results_['mean_test_score'],
                grid_search.cv_results_['std_test_score']
            ):
                with mlflow.start_run(run_name = f"XGB Trial: {params}", nested = True):
                    mlflow.log_params(params)
                    mlflow.log_metric("cv_mean_score", mean_score)
                    mlflow.log_metric("cv_std_score", std_score)
                    
            # Evaluate candidate on test set (just for tracking, not the final gate)
            best_model = grid_search.best_estimator_
            ypred = best_model.predict(X_val)
            
            validation_metrics = {
                "test_accuracy": accuracy_score(y_val, ypred),
                "test_precision": precision_score(y_val, ypred),
                "test_recall": recall_score(y_val, ypred),
                "test_f1": f1_score(y_val, ypred),
            }
            logger.info(f"Validation Metrics: {validation_metrics}")
            
            # Log the best candidate model to MLflow
            with mlflow.start_run(run_name = "Candidate Model"):
                mlflow.log_params(grid_search.best_params_)
                mlflow.log_metrics(validation_metrics)
                
                input_example = X_test[:5].toarray()
                
                mlflow.sklearn.log_model(
                    best_model,
                    "candidate_model",
                    input_example = input_example,
                    skops_trusted_types = ["xgboost.core.Booster", "xgboost.sklearnXGBClassifier"]
                    
                )
                
                # Save the candidate model locally
                self.models_dir.mkdir(parents=True, exist_ok=True)
                candidate_model_path = self.models_dir / self.cadidate_model_file
                joblib.dump(best_model, candidate_model_path)
                
                logger.info(f"Candidate model saved -> {candidate_model_path}")
                logger.info(f"Training complete. Model is ready for independent evaluation")
                
        except ModelTrainingError:
            raise
        except Exception as e:
            raise ModelTrainingError(f"Training failed: {str(e)}", sys) from e
        
        
if __name__ == "__main__":
    import hydra
    load_dotenv()
    @hydra.main(config_path ="../../configs", config_name = "config", version_base = None)
    def main(config: DictConfig):
        setup_mlflow()
        experiment_name = config.model.model.experiment_name
        mlflow.set_experiment(experiment_name)
        logger.info(f"Starting Model Training. Experiment: {experiment_name}")
        
        with mlflow.start_run(run_name = "Model Training"):
            trainer = ModelTrainer(config)
            trainer.run()
        logger.info(f"Model Training completed. Experiment: {experiment_name}") 
        
    main()
        