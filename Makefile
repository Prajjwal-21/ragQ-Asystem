.PHONY: help install dev api ui test test-integration lint format eval docker-up docker-down

help:  ## Show available commands
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime + frontend dependencies
	pip install -r requirements.txt -r frontend/requirements.txt

dev:  ## Install everything (tests, eval, linters) and the git hooks
	pip install -r requirements-dev.txt
	pre-commit install

api:  ## Run the API with auto-reload on :8000
	uvicorn api.main:app --reload

ui:  ## Run the Streamlit UI on :8501
	streamlit run frontend/app.py

test:  ## Run the test suite (no Ollama needed)
	pytest -v --cov --cov-report=term-missing

test-integration:  ## Run only the tests that use a real Ollama server
	pytest -v -m integration

lint:  ## Check lint and formatting
	ruff check .
	ruff format --check .

format:  ## Auto-fix lint and formatting
	ruff check --fix .
	ruff format .

eval:  ## Run the judged evaluation, benchmarks and chunking analysis (needs Ollama)
	python -m eval.evaluate_rag
	python -m eval.benchmark
	python -m eval.chunking_analysis

docker-up:  ## Build and start Ollama, API and UI
	docker compose up --build -d

docker-down:  ## Stop the stack (data volumes are kept)
	docker compose down
