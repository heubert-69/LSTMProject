FROM python:3.12-slim

# Prevent Python from writing .pyc files + force stdout logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies (important for ML stacks)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy full project
COPY . .

# Set Python path so imports like "utils.*" work
ENV PYTHONPATH=/app/src

# Expose ports
EXPOSE 8001 8501

# Run both FastAPI + Streamlit
CMD ["bash", "-c", "\
uvicorn fastapi_app:app --host 0.0.0.0 --port 8001 --app-dir src & \
streamlit run src/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 \
"]
