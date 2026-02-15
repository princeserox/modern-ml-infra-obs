from prometheus_client import Counter, Gauge, Histogram


HTTP_REQUESTS_TOTAL = Counter(
    "fastapi_http_requests_total",
    "Total HTTP requests handled by FastAPI.",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "fastapi_http_request_duration_seconds",
    "HTTP request duration in seconds for FastAPI endpoints.",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

PREDICT_REQUESTS_TOTAL = Counter(
    "fastapi_predict_requests_total",
    "Prediction requests by model and outcome.",
    ["model_id", "model_uri", "outcome"],
)

PREDICT_DURATION_SECONDS = Histogram(
    "fastapi_predict_duration_seconds",
    "Prediction endpoint latency by model and model URI.",
    ["model_id", "model_uri"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

MODEL_LOAD_TOTAL = Counter(
    "fastapi_model_load_total",
    "Model load attempts by model URI and outcome.",
    ["model_uri", "outcome"],
)

MODEL_LOADED_URI = Gauge(
    "fastapi_loaded_model_uri",
    "Loaded model URI cache membership. 1 means URI is currently loaded.",
    ["model_uri"],
)

INPUT_FEATURE_VALUE = Histogram(
    "fastapi_input_feature_value",
    "Observed input feature values by model and feature.",
    ["model_id", "feature"],
    buckets=(
        -1_000.0,
        -100.0,
        -10.0,
        -1.0,
        0.0,
        1.0,
        10.0,
        50.0,
        100.0,
        500.0,
        1_000.0,
    ),
)

INPUT_MISSING_TOTAL = Counter(
    "fastapi_input_missing_total",
    "Missing payload fields by model and feature.",
    ["model_id", "feature"],
)

VALIDATION_ERRORS_TOTAL = Counter(
    "fastapi_validation_errors_total",
    "Validation errors for request payloads.",
    ["model_id"],
)

FEATURE_DRIFT_ZSCORE = Gauge(
    "fastapi_feature_drift_zscore",
    "Absolute z-score of rolling serving mean against reference baseline per feature.",
    ["model_id", "feature"],
)

PREDICTION_OUTPUT_TOTAL = Counter(
    "fastapi_prediction_output_total",
    "Predicted class/value count per model.",
    ["model_id", "prediction"],
)

FEEDBACK_TOTAL = Counter(
    "fastapi_feedback_total",
    "Feedback outcomes by model.",
    ["model_id", "outcome"],
)

FEEDBACK_LAG_SECONDS = Histogram(
    "fastapi_feedback_lag_seconds",
    "Lag in seconds between prediction and feedback arrival.",
    ["model_id"],
    buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 21600, 86400),
)

ORCHESTRATION_RUNS_TOTAL = Counter(
    "orchestration_runs_total",
    "Orchestration run attempts for train/evaluate entrypoints.",
    ["model_id", "runner", "mode", "outcome"],
)

ORCHESTRATION_RUN_DURATION_SECONDS = Histogram(
    "orchestration_run_duration_seconds",
    "Runtime for train/evaluate entrypoints.",
    ["model_id", "runner", "mode", "outcome"],
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800),
)

ORCHESTRATION_DEP_INSTALL_TOTAL = Counter(
    "orchestration_dependency_install_total",
    "Dependency installation outcomes for model entrypoint runs.",
    ["model_id", "runner", "outcome"],
)

ORCHESTRATION_CONTAINER_EVENTS_TOTAL = Counter(
    "orchestration_container_events_total",
    "Lifecycle events for short-lived orchestration containers.",
    ["model_id", "runner", "event"],
)
