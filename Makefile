ENV ?= dev

.PHONY: test run test-data oneshot

oneshot: test-data test

test-data:
	python3 scripts/make_fixtures.py

test:
	python3 -m pytest -q && python3 eval.py

test-coverage:
	python3 -m pytest --cov=lab_ai --cov-branch --cov-report=term-missing --cov-report=html

run:
ifeq ($(ENV),prod)
	@printf "Starting production server...\n\nSoon anjay\n"
else ifeq ($(ENV),dev)
	@echo "Starting development server..."
	uvicorn lab_ai.server:app --port 6969 --reload --env-file .env
else
	$(error Unknown ENV '$(ENV)'. Use 'dev' or 'prod')
endif