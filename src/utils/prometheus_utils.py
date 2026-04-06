from prometheus_client import Histogram, Counter

# latency (WITH labels)
INFERENCE_LATENCY = Histogram(
    "model_inference_seconds",
    "Time spent in inference",
    ["model_name", "endpoint"]
)

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total API requests",
    ["endpoint", "status"]
)

# prediction distribution (histogram > gauge)
PREDICTION_DISTRIBUTION = Histogram(
    "prediction_distribution",
    "Distribution of model predictions",
    ["model_name"]
)