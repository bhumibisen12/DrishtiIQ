PYTHON ?= python

.PHONY: install run test coverage lint format

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

run:
	$(PYTHON) -m streamlit run src/drishtiiq/ui/app.py

test:
	$(PYTHON) -m pytest -v

coverage:
	$(PYTHON) -m pytest --cov=drishtiiq --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

