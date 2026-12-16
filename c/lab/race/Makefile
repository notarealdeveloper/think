CC ?= cc
CFLAGS ?= -O3 -march=native
F = -std=c99 -Wall -Wextra -Wpedantic $(CFLAGS)
LIB = ../../think.c ../../think.h ../../text.h ../../bits.h
SEEDS = 20 21 22 23 24
.PHONY: all data check dictionary chords words scores packed clean
all: encode.so definition.so

encode.so: encode.c $(LIB)
	$(CC) $(F) -fPIC -shared encode.c ../../think.c -o $@
definition.so: definition.c $(LIB)
	$(CC) $(F) -fPIC -shared definition.c ../../think.c -o $@
data:
	python3 music.py
check: all data
	python3 race.py --check
	python3 -c 'from words import check; check()'

dictionary:
	python3 dictionary.py "$(SUDOCODE)"

chords: all data
	mkdir -p raw/input raw/long
	@set -e; for i in $(SEEDS); do python3 race.py $$i; done
	@set -e; for i in $(SEEDS); do python3 race.py $$i --link input --modes random think --steps 300 --out raw/input; done
	@set -e; for i in $(SEEDS); do python3 race.py $$i --link frozen --modes random think --out raw/long; done

words: all
	python3 dictionary.py
	python3 readback.py
	@set -e; for i in $(SEEDS); do python3 words.py $$i; done
scores:
	python3 scores.py --merge
packed: data
	$(CC) $(F) packed/attention.c encode.c ../../think.c -o packed/attention
	cd packed && python3 fixtures.py | ./attention > raw.csv && python3 check.py && python3 summary.py
clean:
	rm -f encode.so definition.so packed/attention
