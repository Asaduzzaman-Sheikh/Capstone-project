import pandas as pd
import sys 
import joblib
import json
import mlflow

from dotenv import load_dotenv
from omegaconf import DictConfig
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score, 
    confusion_matrix,
)
from src.utils.paths import resolve_path
from src.logger import get_logger
from src.exceptions import ModelEvaluationError
from src.utils.mlflow_setup import setup_mlflow

logger = get_logger(__name__)

class ModelEvaluator:
    def __init__(self, config: DictConfig):
        # Inputs Configs
        self.features_dir = resolve_path(config.output.features_artifact.features_dir)
        self.test_features_file = config.output.features_artifact.test_features_file
        self.test_labels_file = config.output.features_artifact.test_labels_file
        
        # Model Configs
        self.model_dir = resolve_path(config.output.model_artifact.model_dir)
        self.candidate_model_file = config.output.model_artifact.candidate_model_file
        
        # Outputs Configs
        self.evaluation_dir = resolve_path(config.output.evaluation_artifact.evaluation_dir)
        self.report_file = config.output.evaluation_artifact.evaluation_report_file
        
        # Mlflow Configs
        self.evaluation_experiment_name = config.model.evaluation.evaluation_experiment_name
        
        # Gates
        self.min_f1_threshold = config.model.evaluation.min_f1_threshold
        self.min_accuracy_threshold = config.model.evaluation.min_accuracy_threshold
        
    def run(self) -> dict:
        try:
            setup_mlflow()
            mlflow.set_experiment(self.evaluation_experiment_name)
            
            candidate_path = self.model_dir / self.candidate_model_file
            if not candidate_path.exists():
                raise ModelEvaluationError(f"Candidate model file not found at {candidate_path}", sys)
            
            model = joblib.load(candidate_path)
            X_test = load_npz(self.features_dir / self.test_features_file)
            y_test = pd.read_csv(self.features_dir / self.test_labels_file).iloc[:, 0]
            logger.info(f"Evaluating on test set -> X_test: {X_test.shape}, y_test: {y_test.shape}")
            
            # Make predictions
            ypred = model.predict(X_test)
            metrics = {
                "accuracy": float(accuracy_score(y_test, ypred)),
                "precision": float(precision_score(y_test, ypred)),
                "recall": float(recall_score(y_test, ypred)),
                "f1_score": float(f1_score(y_test, ypred)),
                "confusion_matrix": confusion_matrix(y_test, ypred).tolist()
            }
            logger.info(f"Test Metrics: {metrics}")
            
            # Apply Quality Gates
            passed = True
            reasons = []
            
            if metrics["f1_score"] < self.min_f1_threshold:
                passed = False
                # Fixed the double curly braces here
                reasons.append(
                    f"F1 ({metrics['f1_score']:.4f}) < threshold ({self.min_f1_threshold})"
                )
                
            if metrics["accuracy"] < self.min_accuracy_threshold:
                passed = False
                # Fixed the double curly braces here
                reasons.append(
                    f"Accuracy ({metrics['accuracy']:.4f}) < threshold ({self.min_accuracy_threshold})"
                )
                
            report = {
                "passed": passed,
                "reasons": reasons,
                "metrics": metrics,
                "gates": {
                    "min_f1_threshold": self.min_f1_threshold,
                    "min_accuracy_threshold": self.min_accuracy_threshold
                },
            }
            
            # Save the report
            self.evaluation_dir.mkdir(parents=True, exist_ok=True)
            report_path = self.evaluation_dir / self.report_file
            report_path.write_text(json.dumps(report, indent=2))
            logger.info(f"Evaluation report saved -> {report_path}")
            
            with mlflow.start_run(run_name="model_evaluation"):
                mlflow.log_metrics({
                    "test_accuracy": metrics["accuracy"],
                    "test_precision": metrics["precision"],
                    "test_recall": metrics["recall"],
                    "test_f1_score": metrics["f1_score"]
                })
                mlflow.set_tag("evaluation_passed", str(passed))
                if not passed:
                    mlflow.set_tag("evaluation_reasons", "; ".join(reasons))
                
                mlflow.log_artifact(str(report_path))
                logger.info(f"Logged evaluation metrics to experiment -> {self.evaluation_experiment_name}")
                
            if not passed:
                raise ModelEvaluationError(
                    f"Model evaluation failed. Reasons: {'; '.join(reasons)}", sys
                )
                
            logger.info("Quality gate passed. Model is eligible for registration.")
            return report
            
        except ModelEvaluationError:
            raise
        except Exception as e:
            raise ModelEvaluationError(f"Evaluation failed: {str(e)}", sys) from e
        
        

if __name__ == "__main__":
    import hydra
    
    
    load_dotenv()
    
    

    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(cfg: DictConfig):
        evaluator = ModelEvaluator(cfg)
        report = evaluator.run()
        print(json.dumps(report, indent=2))
        
    main()