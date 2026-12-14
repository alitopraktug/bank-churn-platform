# One-command pipeline. Airflow runs the same steps on a schedule (see dags/).
PY ?= python
export PYTHONPATH := src
export BCP_DATA ?= $(CURDIR)/data
export MLFLOW_DISABLE_TELEMETRY := true
export DO_NOT_TRACK := true

.PHONY: all generate ingest transform train score monitor drift-demo api app test lint clean

all: generate ingest transform train score monitor

generate:   ; $(PY) -m bcp.generate
ingest:     ; $(PY) -m bcp.ingest
transform:  ; cd dbt && dbt build --profiles-dir .
train:      ; $(PY) -m bcp.train
score:      ; $(PY) -m bcp.score
monitor:    ; $(PY) -m bcp.monitor
kb:         ; $(PY) -m bcp.genai.rag --build

# Simulate a new month whose population has shifted, then watch monitoring flag it.
drift-demo:
	$(PY) -m bcp.generate --drift 1.0 && $(PY) -m bcp.ingest && cd dbt && dbt build --profiles-dir . && cd .. && $(PY) -m bcp.score && $(PY) -m bcp.monitor

api:  ; uvicorn api.main:app --reload --port 8000
app:  ; streamlit run app/streamlit_app.py
test: ; $(PY) -m pytest -q
lint: ; ruff check src api app tests dags
clean: ; rm -rf data dbt/target dbt/logs mlruns
