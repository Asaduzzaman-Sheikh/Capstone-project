.PHONY: install format lint test train serve docker-build docker-run clean help

#################################################################################
# GLOBALS
#################################################################################

PROJECT_DIR := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))
PROJECT_NAME = Capstone

#################################################################################
# COMMANDS
#################################################################################

## Install Python dependencies and the editable package
install:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

## Auto-format code with Black and isort
format:
	black src app.py tests
	isort src app.py tests

## Run static checks (same as CI)
lint:
	black --check src app.py tests
	isort --check-only src app.py tests
	flake8 src app.py tests

## Run tests
test:
	pytest tests/ -v

## Run the DVC pipeline end-to-end
train:
	dvc repro

## Run FastAPI locally
serve:
	python app.py

## Build Docker image
docker-build:
	docker build --no-cache -t capstone-api:latest .

## Run Docker container locally (hardened)
docker-run:
	docker run --rm \
		-p 8000:8000 \
		--env-file .env \
		--read-only \
		--tmpfs /tmp \
		--cap-drop=ALL \
		--security-opt no-new-privileges \
		capstone-api:latest

## Clean local caches
clean:
	rm -rf .pytest_cache .mypy_cache .coverage htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} +

#################################################################################
# Self Documenting Commands
#################################################################################

.DEFAULT_GOAL := help

.PHONY: help
help:
	@echo "Available rules:"
	@echo
	@sed -n -e "/^## / { \
		h; \
		s/.*//; \
		:doc" \
		-e "H; \
		n; \
		s/^## //; \
		t doc" \
		-e "s/:.*//; \
		G; \
		s/\\n## /---/; \
		s/\\n/ /g; \
		p; \
	}" ${MAKEFILE_LIST} \
	| LC_ALL='C' sort --ignore-case \
	| awk -F '---' \
		-v ncol=$$(tput cols) \
		-v indent=19 \
		-v col_on="$$(tput setaf 6)" \
		-v col_off="$$(tput sgr0)" \
	'{ \
		printf "%s%*s%s ", col_on, -indent, $$1, col_off; \
		n = split($$2, words, " "); \
		line_length = ncol - indent; \
		for (i = 1; i <= n; i++) { \
			line_length -= length(words[i]) + 1; \
			if (line_length <= 0) { \
				line_length = ncol - indent - length(words[i]) - 1; \
				printf "\n%*s ", -indent, " "; \
			} \
			printf "%s ", words[i]; \
		} \
		printf "\n"; \
	}'