CC ?= cc
CFLAGS ?= -O3 -march=native
FLAGS = -std=c99 -Wall -Wextra -Wpedantic -I.. $(CPPFLAGS) $(CFLAGS)
HEADERS = ../think.h ../bits.h ../text.h
CORE = ../think.c $(HEADERS)

.PHONY: check train transfer calibrate freeze attention recall tree infer types all clean
check: route/check infer
	./route/check
	$(MAKE) -C type check

init/encode: init/encode.c $(CORE)
	$(CC) $(FLAGS) $< ../think.c -o $@
init/encoded.tsv: init/encode init/files.tsv
	./init/encode <init/files.tsv >$@
init/transfer.tsv: init/encode init/files.tsv init/docs.tsv
	(head -n 1024 init/files.tsv && cat init/docs.tsv) | ./init/encode >$@
init/calibrated.tsv: init/encode init/calibration.tsv init/docs.tsv
	cat init/calibration.tsv init/calibration.tsv init/docs.tsv | ./init/encode >$@
init/infer: init/infer.c ../bits.h
	$(CC) $(FLAGS) $< -o $@
infer: init/infer init/encoded.tsv
	./init/infer <init/encoded.tsv
train: init/encoded.tsv
	python3 -u init/train.py
freeze: init/encoded.tsv
	python3 -u init/train.py --freeze
transfer: init/transfer.tsv
	python3 -u init/train.py --transfer
calibrate: init/transfer.tsv init/calibrated.tsv
	python3 -u init/train.py --calibrate

route/check: route/keys.c ../bits.h
	$(CC) $(FLAGS) -DCHECK $< -o $@
route/keys.so: route/keys.c ../bits.h
	$(CC) $(FLAGS) -fPIC -shared $< -o $@
attention: route/keys.so
	python3 -u route/learn.py
route/jump: route/jump.c $(CORE)
	$(CC) $(FLAGS) $< ../think.c -o $@
tree: route/jump
	./route/jump route/icons.txt
recall/mqar: recall/mqar.c ../bits.h
	$(CC) $(FLAGS) $< -o $@
recall: recall/mqar
	./recall/mqar
types:
	$(MAKE) -C type run
	cd type && python3 short.py && python3 repeat.py
all: check tree recall train freeze transfer calibrate attention
clean:
	rm -f init/encode init/infer init/encoded.tsv init/transfer.tsv init/calibrated.tsv
	rm -f route/check route/keys.so route/jump recall/mqar
	$(MAKE) -C type clean
.DELETE_ON_ERROR:
