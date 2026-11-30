.PHONY: install train test lint format serve docker-build docker-run

install:        ## Install the package and dev tools in the current environment
	pip install -r requirements-dev.txt && pip install --no-deps -e .

train:          ## Train on data/Reviews.csv and regenerate models/ + reports/
	python -m review_sentiment.train --data data/Reviews.csv

test:           ## Run the test-suite with coverage
	pytest --cov --cov-report=term-missing

lint:           ## Static checks
	ruff check src tests && ruff format --check src tests

format:
	ruff format src tests && ruff check --fix src tests

serve:          ## Run the API with auto-reload on http://localhost:8000
	uvicorn review_sentiment.api:app --reload

docker-build:
	docker build -t review-sentiment-api .

docker-run:
	docker run --rm -p 8000:8000 review-sentiment-api
