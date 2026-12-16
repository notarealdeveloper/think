SEEDS = 20 21 22 23 24
.PHONY: build train summarize check
build:
	$(MAKE) -C .. all
train: build
	@set -e; for s in $(SEEDS); do \
		python3 run.py $$s; \
		python3 separate.py $$s; \
		python3 absent.py $$s; \
	done
	python3 report.py --merge > results.txt
summarize:
	python3 report.py
check: build
	python3 -c 'from run import *; [check((tr.ROOT/b/"vocab.txt").read_text(encoding="utf8").splitlines(),20) for b in BOOKS]'
	python3 -c 'from separate import gradient_check; gradient_check()'
	python3 report.py | diff -u results.txt -
	mkdir -p raw
	python3 gate/gate.py > raw/gate.csv 2> raw/gate.txt
	diff -u gate/raw.csv raw/gate.csv
	diff -u gate/summary.txt raw/gate.txt
