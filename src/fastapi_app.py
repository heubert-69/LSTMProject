import fastapi
from fastapi import FastAPI
import asyncio
from utils.prometheus_utils import *
import os
import string
import pydantic
import numpy as np
import pandas as pd
import joblib
from typing import Optional
import json
import time
from utils.db_utils import *
from utils.pydantic_utils import *
from utils.queue_utils import *
from prometheus_client import make_asgi_app
import eli5
from pathlib import Path

app = FastAPI()
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


PROJECT_ROOT = Path(__file__).resolve().parents[1]  

MODEL_PATH = PROJECT_ROOT / "Models" / "XGBClassifier.pkl"

model = joblib.load(MODEL_PATH)


@app.post("/predict")
def predict(data: PredictionInput):
    REQUEST_COUNT.labels(endpoint="/predict", status="started").inc()

    X = np.array(data.features).reshape(1, -1)

    with INFERENCE_LATENCY.labels(
        model_name="GeometricEnsemble",
        endpoint="/predict"
    ).time():
        pred = model.predict(X)[0]

    REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()

    return {"prediction": int(pred)}


@app.post("/explain")
def explain(data):
    features = np.array(data.features).reshape(1, -1)

    explanation = eli5.explain_prediction(model, features[0])

    return {
        "feature_names": [f.feature for f in explanation.targets[0].feature_weights.pos],
        "weights": [f.weight for f in explanation.targets[0].feature_weights.pos]
    }
