.PHONY: help lock setup doctor run digest week verify review test coverage smoke smoke-quick clean

# The interpreter every target runs. Bare `python` is right once the venv is
# activated and in CI; elsewhere pass the venv's explicitly:
#   make coverage PYTHON=.venv/bin/python
PYTHON ?= python

help:
	@echo "make setup    install dependencies"
	@echo "make lock     resolve requirements/*.txt again (needs uv; UPGRADE=1 for newest)"
	@echo "make doctor   preflight everything"
	@echo "make run      process the inbox"
	@echo "make digest   combined digest to stdout"
	@echo "make week     write this week's digest to data/outbox"
	@echo "make verify   confirm every artifact still opens"
	@echo "make review   what the review cadence says is due"
	@echo "make test     run the test suite"
	@echo "make coverage the suite with line+branch coverage, failing under the floor"
	@echo "make smoke    drive every CLI route against a throwaway project"
	@echo "make smoke-quick  the same routes, one check each"
	@echo "make clean    remove work scratch and caches"

setup:
	$(PYTHON) -m pip install --require-hashes -r requirements/runtime.txt

# Resolve the lock files again, for every platform and Python the project runs on.
# UPGRADE=1 also moves to the newest versions the ranges allow.
lock:
	cd requirements && for name in runtime dev windows; do \
		uv pip compile $$name.in -o $$name.txt --universal --python-version 3.11 \
			--generate-hashes $(if $(UPGRADE),--upgrade) --quiet || exit 1; \
	done

doctor:
	$(PYTHON) run.py doctor

run:
	$(PYTHON) run.py run

digest:
	$(PYTHON) run.py digest

week:
	$(PYTHON) run.py digest --days 7 --out data/outbox/digest-$$(date +%Y-%m-%d).md

week-html:
	$(PYTHON) run.py digest --days 7 --format html --out data/outbox/digest-$$(date +%Y-%m-%d).html

verify:
	$(PYTHON) run.py verify

review:
	$(PYTHON) run.py review

test:
	$(PYTHON) -m pytest tests/ -q

# Line AND branch coverage, and a floor CI enforces. The number is the last
# measured value rounded down, never a hope: raise it when the measurement
# rises, and never lower it to make a build pass.
coverage:
	$(PYTHON) -m pytest tests/ -q --cov=src/plaud_bridge --cov-branch \
		--cov-report=term-missing --cov-fail-under=$(COVERAGE_FLOOR)

# Measured 2026-12-24 without ffmpeg: 12163 statements, 22 missed; 3982 branches,
# 80 partial; 99.37% combined. Rounded down to a tenth, and it only moves up.
COVERAGE_FLOOR ?= 99.3

smoke:
	$(PYTHON) scripts/smoke.py

smoke-quick:
	$(PYTHON) scripts/smoke.py --quick

clean:
	rm -rf data/work .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
