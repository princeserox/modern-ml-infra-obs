#!/usr/bin/env python3
from __future__ import annotations

import argparse

from prefect.deployments import Deployment

from ml_pipeline.orchestration.model_projects_flow import model_projects_flow


def main() -> int:
    parser = argparse.ArgumentParser(description="Register Prefect deployment for model-projects flow.")
    parser.add_argument("--name", default="model-projects", help="Deployment name")
    parser.add_argument("--work-pool", default="default-agent-pool", help="Prefect work pool name")
    parser.add_argument("--promote-on-pass", action="store_true", help="Default deployment parameter")
    args = parser.parse_args()

    deployment = Deployment.build_from_flow(
        flow=model_projects_flow,
        name=args.name,
        work_pool_name=args.work_pool,
        parameters={"promote_on_pass": args.promote_on_pass},
        tags=["ml", "models", "training"],
        description="Run train/evaluate/promote for model projects in models/<model_id>/",
    )
    deployment.apply()
    print(f"Registered deployment: {model_projects_flow.name}/{args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
