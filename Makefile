Q ?=
ARGS ?=
PROFILES ?= bielik-q4,bielik-q8,qwen-9b-q4,qwen-9b-q8
STAGE ?= e3-tools
COMPOSE ?= $(shell docker compose version >/dev/null 2>&1 && echo "docker compose" || echo docker-compose)

.PHONY: install
install: ## Install the virtual environment and pre-commit hooks
	@uv sync
	@uv run pre-commit install

.PHONY: setup
setup: install ## Alias of install

.PHONY: pull
pull: ## Pull every model profile into Ollama
	@uv run python scripts/pull_models.py

.PHONY: up
up: ## Start Qdrant and the API
	@$(COMPOSE) up -d --build

.PHONY: down
down: ## Stop services, keeping data
	@$(COMPOSE) down

.PHONY: doctor
doctor: ## Check Ollama, models, Qdrant, W&B and prompts
	@uv run tla doctor

.PHONY: ask
ask: ## Ask a question: make ask Q="..."
	@test -n "$(Q)" || (echo 'Usage: make ask Q="..."' && exit 1)
	@uv run tla ask "$(Q)" $(ARGS)

.PHONY: eval
eval: ## Run the benchmark on the active profile
	@uv run tla eval run --stage $(STAGE) $(ARGS)

.PHONY: eval-all
eval-all: ## Run the benchmark on all profiles
	@uv run tla eval run --stage $(STAGE) --models $(PROFILES) $(ARGS)

.PHONY: lint
lint: ## Run ruff without changing files
	@uv run ruff check --no-fix src tests scripts
	@uv run ruff format --check src tests scripts

.PHONY: check
check: ## Run code quality tools
	@uv lock --locked
	@uv run pre-commit run -a
	@uv run ty check
	@uv run deptry src

.PHONY: test
test: ## Run unit tests
	@uv run python -m pytest --doctest-modules

.PHONY: build
build: clean-build ## Build wheel file
	@uvx --from build pyproject-build --installer uv

.PHONY: clean-build
clean-build: ## Clean build artifacts
	@uv run python -c "import shutil; import os; shutil.rmtree('dist') if os.path.exists('dist') else None"

.PHONY: help
help:
	@uv run python -c "import re; \
	[[print(f'\033[36m{m[0]:<20}\033[0m {m[1]}') for m in re.findall(r'^([a-zA-Z_-]+):.*?## (.*)$$', open(makefile).read(), re.M)] for makefile in ('$(MAKEFILE_LIST)').strip().split()]"

.DEFAULT_GOAL := help
