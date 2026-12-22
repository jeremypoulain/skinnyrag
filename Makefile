.PHONY: install check lint format typecheck test build clean

install:
	python -m pip install -e ".[dev]"
	pre-commit install --hook-type pre-commit --hook-type commit-msg

check: lint typecheck test

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy

test:
	python -m pytest -m "not gpu" -n 4 --cov --cov-report=term-missing

build:
	python -m build

clean:
	rm -rf dist build .pytest_cache .ruff_cache .mypy_cache .coverage
