CC ?= cc
CFLAGS ?= -O3 -march=native
F = -std=c99 -Wall -Wextra -Wpedantic $(CFLAGS)
CORE = seq.c episode.c
HDR = seq.h episode.h ../../bits.h
ROLE = roles/native.c roles/exchange.c roles/exchange.h
.PHONY: all check data control compare warm probes compact native clean

all: predict
predict: predict.c $(CORE) $(HDR) $(ROLE) ../../think.c ../../think.h ../../text.h
	$(CC) $(F) predict.c $(CORE) roles/exchange.c ../../think.c -o $@
check: check.c $(CORE) $(HDR)
	$(CC) $(F) check.c $(CORE) -o check
	./check
data:
	python3 prepare.py
seq.so: batch.c $(CORE) $(HDR)
	$(CC) $(F) -shared -fPIC batch.c $(CORE) -o $@
roles/exchange.so: roles/exchange.c roles/exchange.h
	$(CC) $(F) -shared -fPIC roles/exchange.c -o $@
roles/native: $(ROLE) seq.c $(HDR)
	$(CC) $(F) roles/native.c roles/exchange.c seq.c -o $@
native: roles/native
	@set -e; for d in austen shake torah; do ./roles/native data/$$d 2 --matrix; done
	python3 roles/verify.py
control:
	python3 kn.py shake austen torah
	python3 -u transformer.py --save-prob austen shake torah
compare: seq.so roles/exchange.so
	python3 -u roles/roles.py --all --final --matrix
	python3 roles/transfer.py
	python3 roles/neighbors.py
	python3 roles/shuffle.py
	python3 -u run.py
	python3 -u run.py --reuse --methods literal+roles+transformer
	python3 paired.py
warm: roles/exchange.so
	python3 -u warm.py austen shake torah
	python3 -u warm.py --early austen shake torah
probes:
	$(CC) $(F) probe/probe.c -o probe/probe
	./probe/probe
compact:
	$(CC) $(F) -fPIC -shared compact/read.c -o compact/read.so
	python3 compact/pack.py ./compact/read.so shake austen torah
clean:
	rm -f check predict seq.so roles/exchange.so roles/native compact/read.so probe/probe
