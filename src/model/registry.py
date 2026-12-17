import json
import sys
import joblib
import mlflow
import mlflow.sklearn
from omegaconf import DictConfig

from src.exceptions import ModelRegistryError
from src.logger import get_logger
from src.utils.paths import resolve_path
from src.utils.mlflow_setup import setup_mlflow

logger = get_logger(__name__)


class ModelRegister:
    def __init__(self, config: DictConfig):
        # Input Configs
        self.model_dir = resolve_path(config.output.model_artifact.model_dir)
        self.candidate_model_file = config.output.model_artifact.candidate_model_file

        self.evaluation_dir = resolve_path(config.output.evaluation_artifact.evaluation_dir)
        self.report_file = config.output.evaluation_artifact.evaluation_report_file

        # Output Configs
        self.best_model_file = config.output.registry_artifact.best_model_file

        # Registry Configs
        self.model_name = config.model.registry.model_name
        self.stage = config.model.registry.stage
        self.description = config.model.registry.description
        self.experiment_name = config.model.evaluation.evaluation_experiment_name

    def run(self) -> None:
        try:
            # Verify the evaluation report exists
            report_path = self.evaluation_dir / self.report_file
            if not report_path.exists():
                raise ModelRegistryError(
                    f"Evaluation report missing at {report_path}. Run evaluation first",
                    sys,
                )

            report = json.loads(report_path.read_text())
            if not report.get("passed", False):
                raise ModelRegistryError(
                    "Refusing to register: Quality gate did not pass", sys
                )

            logger.info("Evaluation report passed -> proceeding with registration")

            # Load the candidate model
            candidate_model_path = self.model_dir / self.candidate_model_file
            if not candidate_model_path.exists():
                raise ModelRegistryError(
                    f"Candidate model missing at {candidate_model_path}. Run training first",
                    sys,
                )

            model = joblib.load(candidate_model_path)

            # Setup MLflow
            setup_mlflow()
            mlflow.set_experiment(self.experiment_name)

            # Register the model
            logger.info(
                f"Registering model as -> {self.model_name} with alias -> {self.stage.lower()}"
            )

            with mlflow.start_run(run_name="Model Registry Promotion"):
                # Filter metrics to only include scalar values (int/float)
                all_metrics = report.get("metrics", {})
                scalar_metrics = {
                    k: v
                    for k, v in all_metrics.items()
                    if isinstance(v, (int, float))
                }
                mlflow.log_metrics(scalar_metrics)

                mlflow.set_tag("stage", self.stage)
                mlflow.set_tag("description", self.description)

                # Log the full report as an artifact to preserve the confusion matrix
                mlflow.log_artifact(str(report_path))

                # Register model
                mlflow.sklearn.log_model(
                    sk_model=model,
                    name="model",
                    registered_model_name=self.model_name,
                    skops_trusted_types=[
                        "xgboost.core.Booster",
                        "xgboost.sklearn.XGBClassifier",
                    ],
                )

                # Modern MLflow alias-based promotion
                client = mlflow.tracking.MlflowClient()

                # Find the just-registered version (no alias / unassigned)
                latest_versions = client.get_latest_versions(
                    self.model_name, stages=["None"]
                )
                if not latest_versions:
                    raise ModelRegistryError(
                        "Could not find newly registered model version", sys
                    )

                latest_version = latest_versions[0].version
                alias_name = self.stage.lower()  # e.g., "staging"

                # Set alias (replaces deprecated stage transition)
                client.set_registered_model_alias(
                    name=self.model_name,
                    alias=alias_name,
                    version=latest_version,
                )

                logger.info(
                    f"Model {self.model_name} version {latest_version} "
                    f"assigned alias '{alias_name}'"
                )

                # Optionally update description on the registered model
                client.update_registered_model(
                    name=self.model_name,
                    description=self.description,
                )

            logger.info(f"Model {self.model_name} registered successfully")

            best_model_path = self.model_dir / self.best_model_file
            joblib.dump(model, best_model_path)
            logger.info(f"Best model saved locally at -> {best_model_path}")

        except ModelRegistryError:
            raise
        except Exception as e:
            raise ModelRegistryError(
                f"Error during model registration: {e}", sys
            )


if __name__ == "__main__":
    import hydra
    from dotenv import load_dotenv

    load_dotenv()

    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(config: DictConfig):
        logger.info("Starting model registry...")
        registry = ModelRegister(config)
        registry.run()
        logger.info("Model Registry Completed Successfully")

    main()