.PHONY: help install train train-lenet evaluate calibrate smoke test test-real lint clean

PYTHON ?= python3

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

install: ## Install the dependencies (and pytest, ruff)
	$(PYTHON) -m pip install -r requirements.txt pytest ruff

train: ## Train the default CNN on CIFAR-10
	$(PYTHON) run.py train

train-lenet: ## Train the small original baseline
	$(PYTHON) run.py train --arch lenet --output checkpoints/lenet.pth

evaluate: ## Test-set metrics for the trained model, with a confusion-matrix image
	$(PYTHON) run.py evaluate --plot checkpoints/confusion.png

calibrate: ## Fit confidence temperatures on the validation split (checkpoints trained before this existed)
	$(PYTHON) run.py calibrate

smoke: ## One quick epoch on random images (no download): checks the whole pipeline runs
	$(PYTHON) run.py train --dataset fake --epochs 1 --limit 256 --workers 0 --output checkpoints/smoke.pth

test: ## Run the tests
	$(PYTHON) -m pytest -q

test-real: ## Also check the trained checkpoint on the real CIFAR-10 test set (TTA and calibration)
	CNN_REAL_E2E=1 $(PYTHON) -m pytest -q tests/test_e2e_cli.py

lint: ## Lint with ruff
	$(PYTHON) -m ruff check .

clean: ## Remove checkpoints, downloads and caches
	rm -rf data/ checkpoints/ .pytest_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
