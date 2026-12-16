CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Wpedantic
spans.so: spans.c ../../../bits.h
	$(CC) $(CFLAGS) -shared -fPIC spans.c -o $@
.PHONY: run
run: spans.so
	$(MAKE) -C .. packed.so
	python3 encode.py > encode.txt
	python3 gold.py
	python3 transparency.py
	python3 compounds.py > compounds.txt
	python3 cuts.py > cuts.txt
	python3 negation.py > negation.txt
	python3 spans.py > spans.txt
