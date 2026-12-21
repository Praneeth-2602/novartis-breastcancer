.PHONY: help cv train blend submit test verify clean

PYTHON ?= python
NOTEBOOK_DIR := notebooks
SRC_DIR := src
EXPERIMENTS := experiments
TESTS_DIR := tests

help:
	@echo "Novartis Breast Cancer Progression"
	@echo ""
	@echo "Targets:"
	@echo "  cv        Run 10x5-fold paired CV evaluation harness"
	@echo "  train     Train a model member"
	@echo "  blend     Run nested-CV blend / selection"
	@echo "  submit    Produce a submission file"
	@echo "  test      Run the test suite"
	@echo "  clean     Remove generated artifacts"

cv:
	$(PYTHON) -m $(SRC_DIR).evaluation.harness

train:
	$(PYTHON) -m $(SRC_DIR).models.tabpfn

blend:
	$(PYTHON) -m $(SRC_DIR).submission.blend

submit:
	$(PYTHON) -m $(SRC_DIR).submission.select

test:
	$(PYTHON) -m pytest $(TESTS_DIR) -v

verify:
	$(PYTHON) verify_baseline.py

clean:
	rm -rf $(EXPERIMENTS)/runs/* outputs/predictions/* outputs/submissions/*
