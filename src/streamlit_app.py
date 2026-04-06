import streamlit as st
import requests
import pandas as pd
import time
import matplotlib.pyplot as plt
import os
import sys
import subprocess
from utils.feature_engineer_utils import engineer_features
from pathlib import Path

def start_backend():
    try:
        requests.get("http://localhost:8001/docs", timeout=1)
        return
    except:
        pass

    BASE_DIR = Path(__file__).resolve().parent  # src/

    subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "fastapi_app:app",
            "--host", "0.0.0.0",
            "--port", "8001",
            "--app-dir", str(BASE_DIR),
        ],
        cwd=str(BASE_DIR.parent),  # IMPORTANT (project root)
        env={
            **dict(**__import__("os").environ),
            "PYTHONPATH": str(BASE_DIR),
        }
    )

    time.sleep(3)

start_backend()


st.set_page_config(page_title="ML Control Panel", layout="wide")

st.markdown("""
    <style>
    .stApp {
        background-color: #0B0F14;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Stock Forecasting Control Panel")
st.subheader("Model Selection")

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "Models"

model_files = [f.name for f in MODELS_DIR.iterdir() if f.suffix in [".pkl", ".joblib"]]

selected_model = st.selectbox("Choose Model", model_files)
st.write(f"Selected model: {selected_model}")


if "latency_history" not in st.session_state:
    st.session_state.latency_history = []

def get_latency():
    try:
        res = requests.get(
            "http://localhost:9090/api/v1/query",
            params={"query": "rate(model_inference_seconds_sum[1m])"}
        )
        data = res.json()
        return float(data["data"]["result"][0]["value"][1])
    except:
        return 0.0

def get_explanation(features):
    try:
        res = requests.post(
            "http://localhost:8001/explain",
            json={"features": features}
        )
        return res.json()
    except:
        return None

latency = get_latency()
st.session_state.latency_history.append(latency)
st.session_state.latency_history = st.session_state.latency_history[-20:]

col1, col2, col3 = st.columns(3)

col1.metric("Latency", f"{latency:.4f}")
col2.metric("Requests/sec", "LIVE")
col3.metric("Queue Size", "LIVE")

st.divider()

st.subheader("Latency Trend")

fig, ax = plt.subplots()
ax.plot(st.session_state.latency_history)
ax.set_title("Inference Latency")
ax.set_xlabel("Time")
ax.set_ylabel("Latency")

st.pyplot(fig)

st.divider()

st.subheader("Run Prediction")

user_input = st.text_input("Enter comma-separated features")

if st.button("Predict"):
    try:
        features = list(map(float, user_input.split(",")))

        res = requests.post(
            "http://localhost:8001/predict",
            json={"features": features}
        )

        prediction = res.json()["prediction"]

        st.success(f"Prediction: {prediction}")

        explanation = get_explanation(features)

        if explanation:
            st.subheader("ELI5 Explanation")

            exp_df = pd.DataFrame({
                "Feature": explanation["feature_names"],
                "Contribution": explanation["weights"]
            }).sort_values(by="Contribution", key=abs, ascending=False)

            st.bar_chart(exp_df.set_index("Feature"))

            st.dataframe(exp_df)

    except Exception as e:
        st.error(str(e))

st.divider()

st.subheader("Recent Predictions")

try:
    logs = requests.get("http://localhost:8001/logs").json()
    df = pd.DataFrame(logs)
    st.dataframe(df)
except:
    st.warning("Logs not available")

time.sleep(3)
st.rerun()
