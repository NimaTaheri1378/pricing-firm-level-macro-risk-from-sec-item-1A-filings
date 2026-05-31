.PHONY: bootstrap smoke full audit test demo clean

PYTHON ?= python
RUN_ID ?= local

bootstrap:
	$(PYTHON) -m sec_risk_pricing.cli bootstrap

smoke:
	$(PYTHON) -m sec_risk_pricing.cli smoke --run-id smoke_$(RUN_ID)

full:
	$(PYTHON) -m sec_risk_pricing.cli full --run-id full_$(RUN_ID)

audit:
	$(PYTHON) -m sec_risk_pricing.cli audit-public
	git status --short --ignored

test:
	pytest -q

demo:
	$(PYTHON) scripts/build_public_demo.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
