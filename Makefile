PYTHON := .venv/Scripts/python.exe

.PHONY: install generate train test api dashboard simulate-normal simulate-zeroday simulate-drift docker-up docker-down

install:
	$(PYTHON) -m pip install --cache-dir ./.cache/pip -e ".[dev]"

generate:
	$(PYTHON) -m scam_guard.data.generate_data

train:
	$(PYTHON) -m scam_guard.training.run_pipeline

test:
	$(PYTHON) -m pytest tests/unit/ tests/integration/ -v

api:
	$(PYTHON) -m uvicorn scam_guard.api.main:app --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py --server.port 8501

simulate-normal:
	$(PYTHON) simulator/replay.py --mode normal --count 60 --trigger-drift

simulate-zeroday:
	$(PYTHON) simulator/replay.py --mode zero_day --count 80 --trigger-drift

simulate-drift:
	$(PYTHON) simulator/replay.py --mode drift --count 180 --trigger-drift

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
