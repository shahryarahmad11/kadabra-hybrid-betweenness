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
MPICC   ?= mpicc

BIN     := bin
COMMON  := src/graph.c src/sampler.c src/kadabra.c src/kadabra_omp.c src/brandes.c
HDRS    := $(wildcard include/*.h)

all: $(BIN)/kadabra_seq $(BIN)/kadabra_omp $(BIN)/brandes $(BIN)/kadabra_mpi

$(BIN)/kadabra_seq: src/main_kadabra.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/main_kadabra.c $(COMMON) $(LDLIBS)

$(BIN)/kadabra_omp: src/main_omp.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/main_omp.c $(COMMON) $(LDLIBS)

$(BIN)/kadabra_mpi: src/kadabra_mpi.c $(COMMON) $(HDRS) | $(BIN)
	$(MPICC) $(CFLAGS) -o $@ src/kadabra_mpi.c $(COMMON) $(LDLIBS)

$(BIN)/brandes: src/main_brandes.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/main_brandes.c $(COMMON) $(LDLIBS)

$(BIN):
	mkdir -p $(BIN)

test: all
	bash tests/run_tests.sh

clean:
	rm -rf $(BIN)

.PHONY: all test clean
