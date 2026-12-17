PY ?= python
COMPOSE ?= docker compose

.PHONY: up down logs install test verify reproduce clean report

up:            ## core profile: api + redis
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down -v

logs:
	$(COMPOSE) logs -f api

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest

verify:        ## consistency tables + leakage probe
	$(PY) -m verify.consistency_check
	$(PY) -m verify.leakage_probe

reproduce:     ## recompute every number in the report
	$(PY) -m experiments.reproduce

report:
	$(PY) -m experiments.report

clean:
	rm -rf runs report/*.png report/*.md
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
