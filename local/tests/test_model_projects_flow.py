import pytest

pytest.importorskip("prefect")

from ml_pipeline.orchestration import model_projects_flow as mpf


def test_model_projects_flow_evaluates_exact_candidate(monkeypatch):
    def fake_load_yaml(path):
        if path.name == "metadata.yaml":
            return {
                "entrypoints": {
                    "train": "models/iris/train.py",
                    "evaluate": "models/iris/evaluate.py",
                }
            }
        return {
            "model_name": "iris-model",
            "default_stage": "Production",
            "quality_gates": {"min_accuracy": 0.8, "min_f1_macro": 0.8},
        }

    eval_args_captured = {}

    def fake_run_model_entrypoint(
        model_id, entrypoint_path, args=None, runner="trainer", requirements_path=None
    ):
        if entrypoint_path.endswith("train.py"):
            return {"model_version": "42", "accuracy": 0.95, "f1_macro": 0.95}
        eval_args_captured["args"] = args or []
        eval_args_captured["runner"] = runner
        eval_args_captured["requirements_path"] = requirements_path
        return {"accuracy": 0.91, "f1_macro": 0.9}

    monkeypatch.setattr(mpf, "_load_yaml", fake_load_yaml)
    monkeypatch.setattr(mpf, "run_model_entrypoint", fake_run_model_entrypoint)
    monkeypatch.setattr(
        mpf,
        "gate_model",
        lambda model_id, eval_result, min_accuracy, min_f1_macro: {
            "model_id": model_id,
            "accuracy": eval_result["accuracy"],
            "f1_macro": eval_result["f1_macro"],
            "min_accuracy": min_accuracy,
            "min_f1_macro": min_f1_macro,
            "passed": True,
        },
    )

    result = mpf.model_projects_flow(selected_models=["iris"], promote_on_pass=False)

    assert result["models"]["iris"]["evaluate"]["accuracy"] == 0.91
    assert eval_args_captured["args"] == [
        "--model-name",
        "iris-model",
        "--model-version",
        "42",
    ]
    assert eval_args_captured["runner"] == "tester"
    assert eval_args_captured["requirements_path"] == "models/iris/requirements.txt"
