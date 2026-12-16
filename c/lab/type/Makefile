CC ?= cc
CFLAGS ?= -O3 -march=native
FLAGS = -std=c99 -Wall -Wextra -Wpedantic -I../.. $(CFLAGS)
SRC = ../../think.c prefix.c
.PHONY: run check clean
run: prefix.so check
	python3 -u run.py
prefix.so: $(SRC) ../../think.h ../../bits.h ../../text.h
	$(CC) $(FLAGS) -fPIC -shared $(SRC) -o $@
check: test
	./test
test: test.c $(SRC) ../../think.h ../../bits.h ../../text.h
	$(CC) $(FLAGS) ../../think.c test.c -o $@
clean:
	rm -f prefix.so test
