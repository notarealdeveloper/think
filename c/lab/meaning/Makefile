CFLAGS ?= -std=c99 -Wall -Wextra -Wpedantic -O3 -march=native -fopenmp
packed.so: packed.c ../../think.c ../../think.h ../../bits.h
	$(CC) $(CFLAGS) -fPIC -shared packed.c ../../think.c -o $@

.PHONY: reproduce check
reproduce: packed.so
	python3 build.py sudo
	python3 build.py webster
	python3 build.py webster --scrub
	python3 build.py webster --scrub --seed 20
	python3 build.py webster --scrub --seed 21
	python3 measure.py
	python3 depth.py > depths.txt
	python3 depth.py --center > center.txt
	python3 replicate.py > replicate.txt
	python3 dual.py > dual.txt
	$(MAKE) check

check: packed.so
	python3 check.py
	python3 reasoning.py
