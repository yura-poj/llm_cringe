PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: venv install install-optional run doctor test fmt

venv:
	python3 -m venv .venv

install:
	$(PIP) install -r requirements.txt

install-optional:
	$(PIP) install -r requirements-optional.txt

run:
	$(PYTHON) app.py --config config.yaml

doctor:
	$(PYTHON) app.py --config config.yaml --doctor

test:
	$(PYTHON) -m pytest -q

fmt:
	@echo "No formatter configured yet."

