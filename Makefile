PY := PYTHONPATH=src python3

.PHONY: all data build analyse figures verify test today clean
all: data build analyse figures verify

data:
	$(PY) -m peakhunter.download

build:
	$(PY) -m peakhunter.build

analyse:
	$(PY) -m peakhunter.truth
	$(PY) -m peakhunter.economics
	$(PY) -m peakhunter.pipeline
	$(PY) -m peakhunter.inference
	$(PY) -m peakhunter.emissions

figures:
	$(PY) -m peakhunter.report
	$(PY) scripts/build_dashboard.py

verify:
	$(PY) scripts/verify_claims.py

test:
	$(PY) -m pytest tests -q

today:
	$(PY) -m peakhunter.today --budget-remaining 3 --curtailable-mw 5

clean:
	rm -rf data/processed/* reports/figures/*
