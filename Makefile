IMAGE ?= callguard:latest

.PHONY: run build docker-run test bench clean

## The single command the brief asks for.
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

docker-run: run

## Local, without Docker.
test:
	PYTHONPATH=src python3 -m pytest tests/ -q

bench:
	PYTHONPATH=src python3 -m callguard.cli -n 2000

clean:
	rm -rf .pytest_cache **/__pycache__ verdicts.jsonl

docs:
	python3 docs/build_pdf.py

docs-pdf:
	python3 docs/build_pdf.py --no-figures

.PHONY: docs docs-pdf
