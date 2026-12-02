# Each node builds its own binaries (the Mac VM is aarch64, the laptops are x86_64).
CC      ?= gcc
ARCH    := $(shell uname -m)
ifeq ($(ARCH),aarch64)
  TUNE  := -mcpu=native
else
  TUNE  := -march=native
endif
CFLAGS  ?= -O3 $(TUNE) -fopenmp -Wall -Wextra -std=gnu11 -Iinclude
LDLIBS  := -lm

BIN     := bin
COMMON  := src/graph.c src/sampler.c src/kadabra.c src/kadabra_omp.c src/brandes.c
HDRS    := $(wildcard include/*.h)

all: $(BIN)/kadabra $(BIN)/kadabra_seq $(BIN)/brandes

# bin/kadabra: S1 / P1 / P2 selected with -v (default P2)
$(BIN)/kadabra: src/main_kadabra.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -DDEFAULT_VERSION='"P2"' -o $@ src/main_kadabra.c $(COMMON) $(LDLIBS)

# bin/kadabra_seq: same program, default S1 (used by the Phase 1 scripts)
$(BIN)/kadabra_seq: src/main_kadabra.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/main_kadabra.c $(COMMON) $(LDLIBS)

$(BIN)/brandes: src/main_brandes.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/main_brandes.c $(COMMON) $(LDLIBS)

$(BIN):
	mkdir -p $(BIN)

test: all
	bash tests/run_tests.sh
	bash tests/run_tests_omp.sh

.PHONY: all test clean
