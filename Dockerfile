# App image: pipeline jobs, FastAPI and Streamlit all run from this one image.
FROM python:3.11-slim
WORKDIR /opt/project
ENV PYTHONPATH=/opt/project/src BCP_ROOT=/opt/project BCP_DATA=/opt/project/data \
    PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
RUN apt-get update && apt-get install -y --no-install-recommends make libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
