from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    app_env: str = "local"

    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_experiment_name: str = "demo-iris"
    mlflow_model_name: str = "iris-model"
    mlflow_model_stage: str = "Production"
    mlflow_model_version: str | None = None
    mlflow_register_model: bool = True
    mlflow_promote_to_production: bool = False

    min_accuracy_threshold: float = 0.8
    min_f1_threshold: float = 0.8

    mlflow_backend_store_uri: str | None = None
    mlflow_artifact_root: str | None = None

    mlflow_s3_endpoint_url: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None

    fastapi_host: str = "0.0.0.0"
    fastapi_port: int = 8000

    prefect_api_url: str | None = None

    app_db_user: str = "app"
    app_db_password: str = "app"
    app_db_name: str = "app"
    app_db_host: str = "app-db"
    app_db_port: int = 5432
    data_registry_db_dsn: str | None = None
    data_registry_default_version: str = "latest"


def get_settings() -> Settings:
    return Settings()
