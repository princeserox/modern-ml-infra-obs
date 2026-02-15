import argparse

from ml_pipeline.common.config import get_settings
from ml_pipeline.promotion.run import promote_version
from ml_pipeline.testing.run import evaluate
from ml_pipeline.training.run import train


def run_pipeline(promote_on_pass: bool = False):
    settings = get_settings()

    train_result = train()
    model_version = train_result.get("model_version")

    if not model_version:
        raise RuntimeError("Training did not produce a registered model version")

    test_result = evaluate(model_version=model_version)
    promotion_result = None

    if promote_on_pass and test_result["passed"]:
        promotion_result = promote_version(model_version=model_version, stage="Production")

    return {
        "train": train_result,
        "test": test_result,
        "promotion": promotion_result,
        "promote_on_pass": promote_on_pass,
        "configured_auto_promote": settings.mlflow_promote_to_production,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote-on-pass", action="store_true")
    args = parser.parse_args()

    print(run_pipeline(promote_on_pass=args.promote_on_pass))


if __name__ == "__main__":
    main()
