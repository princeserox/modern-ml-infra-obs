from __future__ import annotations

from prefect import flow

from ml_pipeline.orchestration.model_projects_flow import model_projects_flow


@flow(name="ml-pipeline-flow")
def ml_pipeline_flow(
    selected_models: list[str] | None = None,
    promote_on_pass: bool = False,
):
    # Backward-compatible flow entrypoint that now uses the model-project flow contract.
    return model_projects_flow(selected_models=selected_models, promote_on_pass=promote_on_pass)


if __name__ == "__main__":
    print(ml_pipeline_flow(promote_on_pass=False))
