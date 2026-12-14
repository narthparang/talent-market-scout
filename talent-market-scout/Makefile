.PHONY: install test samples run graph clean

install:
	pip install -r requirements-dev.txt

test:
	python -m pytest tests -q

# Regenerate the two committed sample runs (offline: no key, no network).
samples:
	python scripts/run_samples.py

# Same two runs against the live API and the real model.
samples-live:
	python scripts/run_samples.py --live

run:
	python -m scout.cli run --request "$(REQUEST)"

graph:
	python -m scout.cli graph --offline

clean:
	rm -rf .pytest_cache **/__pycache__ __pycache__
