PYTHON ?= .venv/bin/python

.PHONY: setup run test notebook

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements-dev.txt -e .

run:
	$(PYTHON) -m capacity_forecast.run

test:
	$(PYTHON) -m pytest

notebook:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
