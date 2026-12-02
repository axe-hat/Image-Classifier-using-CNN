.PHONY: help install train train-lenet evaluate smoke test clean

PYTHON ?= python3

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

install: ## Install the dependencies (and pytest)
	$(PYTHON) -m pip install -r requirements.txt pytest

train: ## Train the default CNN on CIFAR-10
	$(PYTHON) run.py train

train-lenet: ## Train the small original baseline
	$(PYTHON) run.py train --arch lenet --output checkpoints/lenet.pth

evaluate: ## Test-set metrics for the trained model, with a confusion-matrix image
	$(PYTHON) run.py evaluate --plot checkpoints/confusion.png

smoke: ## One quick epoch on random images (no download): checks the whole pipeline runs
	$(PYTHON) run.py train --dataset fake --epochs 1 --limit 256 --workers 0 --output checkpoints/smoke.pth

test: ## Run the tests
	$(PYTHON) -m pytest -q

clean: ## Remove checkpoints, downloads and caches
	rm -rf data/ checkpoints/ .pytest_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
