CC ?= cc
AR ?= ar
CFLAGS ?= -Os
FLAGS = -std=c99 -Wall -Wextra -Wpedantic -I. $(CPPFLAGS) $(CFLAGS)
OUT ?= build
HEADERS = $(wildcard *.h)
TESTS = $(patsubst tests/%.c,$(OUT)/test-%,$(wildcard tests/*.c))
DEMO = $(OUT)/demo $(OUT)/one

.PHONY: all test demo check portable sanitize clean
all: $(OUT)/libthink.a

$(OUT):
	mkdir -p $@

$(OUT)/think.o: think.c $(HEADERS) Makefile | $(OUT)
	$(CC) $(FLAGS) -ffreestanding -fno-builtin -c $< -o $@

$(OUT)/libthink.a: $(OUT)/think.o
	$(AR) rcs $@ $<

$(OUT)/test-%: tests/%.c $(OUT)/libthink.a $(HEADERS)
	$(CC) $(FLAGS) $< $(OUT)/libthink.a $(LDFLAGS) -o $@

$(OUT)/%: examples/%.c $(OUT)/libthink.a $(HEADERS)
	$(CC) $(FLAGS) $< $(OUT)/libthink.a $(LDFLAGS) -o $@

test: $(TESTS)
	@set -e; for t in $(TESTS); do "$$t"; echo "ok $$t"; done

demo: $(DEMO)
	./$(OUT)/demo
	./$(OUT)/one

check: test demo

portable:
	$(MAKE) OUT=build/portable CFLAGS="-Os -DTH_PORTABLE -Werror" check

sanitize:
	$(MAKE) OUT=build/sanitize CFLAGS="-O1 -g -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie" LDFLAGS="-no-pie" check

clean:
	rm -rf build
