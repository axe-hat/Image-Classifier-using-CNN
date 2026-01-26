.PHONY: train evaluate predict clean help

PYTHON ?= python3

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

train: ## Train the CNN model on CIFAR-10
	cd src && $(PYTHON) train.py

evaluate: ## Evaluate a trained model on the test set
	cd src && $(PYTHON) -c "import torch; from model import ConvNet; from data import get_test_loader; from evaluate import print_metrics; from config import MODEL_PATH; \
		device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); \
		model = ConvNet().to(device); \
		ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True); \
		model.load_state_dict(ckpt.get('model_state_dict', ckpt)); \
		print_metrics(model, get_test_loader(), device)"

clean: ## Remove model files, data downloads, and Python caches
	rm -rf data/
	rm -f cnn.pth
	rm -f src/cnn.pth
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
