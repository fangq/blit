################################################################################
#  Blit: tests and benchmark of the header-only block QMR solver
#
#  make            build and run the host tests (and the blqmr.m cross-check when
#                  octave is installed)
#  make ocl        build and run the tests with the OpenCL backend (-DBLIT_OPENCL)
#  make fortran    also cross-check with Blit's Fortran solver, built from ../../src
#                  into build/fortran (needs gfortran, UMFPACK, LAPACK and BLAS)
#  make cuda       the tests with the CUDA backend (-DBLIT_CUDA; CUDA_PATH, default /usr/local/cuda)
#  make blas       the host tests with -DBLIT_USE_BLAS (BLASLIB, default -lopenblas)
#  make bench      timing: host (1 thread, OpenMP) vs the OpenCL device
#  make quick      the OpenCL tests on smaller systems
#  make clean
#
#  Blit - An open-source library for block iterative sparse linear solvers
#  Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
################################################################################

CXX      ?= g++
FC       ?= gfortran
CC       ?= gcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
INCLUDE  := -I../../include
BINDIR   := bin
FBUILD   := build/fortran
SRCDIR   := ../../src
HEADERS  := ../../include/blit_blqmr.hpp ../../include/blit_blqmr_ocl.hpp systems.hpp

ifeq ($(FC),f77)
    FC := gfortran
endif

FSRC     := blit_const blit_matrixutil blit_sparseutil blit_ilupcond blit_blqmr blit_blqmr_f2py
FOBJS    := $(addprefix $(FBUILD)/, $(addsuffix .o, $(FSRC))) $(FBUILD)/umf4_f77wrapper.o $(FBUILD)/blit_blas_threads.o
FLIBS    := -lumfpack -llapack -lblas -lgfortran
BLASLIB  ?= -lopenblas
CUDA_PATH ?= /usr/local/cuda
CUDAFLAGS := -isystem $(CUDA_PATH)/include
CUDALIBS  := -L$(CUDA_PATH)/lib64 -lcudart -lcublas -lcusparse -lnvrtc -lcuda

all: test

test: $(BINDIR)/blqmr_test
	./$(BINDIR)/blqmr_test

cuda: $(BINDIR)/blqmr_test_cuda
	./$(BINDIR)/blqmr_test_cuda

blas: $(BINDIR)/blqmr_test_blas
	./$(BINDIR)/blqmr_test_blas

ocl: $(BINDIR)/blqmr_test_ocl
	./$(BINDIR)/blqmr_test_ocl

quick: $(BINDIR)/blqmr_test_ocl
	./$(BINDIR)/blqmr_test_ocl --quick

fortran: $(BINDIR)/blqmr_test_fortran $(BINDIR)/jacobi_test
	./$(BINDIR)/blqmr_test_fortran
	./$(BINDIR)/jacobi_test

bench: $(BINDIR)/blqmr_bench
	./$(BINDIR)/blqmr_bench

$(BINDIR):
	mkdir -p $(BINDIR)

$(BINDIR)/blqmr_test: blqmr_test.cpp $(HEADERS) | $(BINDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDE) -o $@ $<

$(BINDIR)/blqmr_test_cuda: blqmr_test.cpp $(HEADERS) ../../include/blit_blqmr_cuda.hpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -DBLIT_CUDA $(CUDAFLAGS) $(INCLUDE) -o $@ $< $(CUDALIBS)

$(BINDIR)/blqmr_test_blas: blqmr_test.cpp $(HEADERS) | $(BINDIR)
	$(CXX) $(CXXFLAGS) -DBLIT_USE_BLAS $(INCLUDE) -o $@ $< $(BLASLIB)

$(BINDIR)/blqmr_test_ocl: blqmr_test.cpp $(HEADERS) | $(BINDIR)
	$(CXX) $(CXXFLAGS) -DBLIT_OPENCL $(INCLUDE) -o $@ $< -ldl

$(BINDIR)/blqmr_test_fortran: blqmr_test.cpp $(HEADERS) $(FBUILD)/libblitf.a | $(BINDIR)
	$(CXX) $(CXXFLAGS) -DBLIT_OPENCL -DBLIT_FORTRAN_CHECK $(INCLUDE) -o $@ $< $(FBUILD)/libblitf.a $(FLIBS) -fopenmp -ldl

$(BINDIR)/blqmr_bench: blqmr_bench.cpp $(HEADERS) | $(BINDIR)
	$(CXX) $(CXXFLAGS) -fopenmp -DBLIT_OPENCL $(INCLUDE) -o $@ $< -ldl

# Blit's Fortran library, built out of tree for the cross-check
$(FBUILD):
	mkdir -p $(FBUILD)

$(FBUILD)/%.o: $(SRCDIR)/%.f90 | $(FBUILD)
	$(FC) -cpp -O2 -fopenmp -I$(SRCDIR) -J$(FBUILD) -c $< -o $@

$(FBUILD)/%.o: $(SRCDIR)/%.c | $(FBUILD)
	$(CC) -O2 -I/usr/include/suitesparse -c $< -o $@

# module order
$(FBUILD)/blit_matrixutil.o: $(FBUILD)/blit_const.o
$(FBUILD)/blit_sparseutil.o: $(FBUILD)/blit_matrixutil.o
$(FBUILD)/blit_ilupcond.o: $(FBUILD)/blit_sparseutil.o
$(FBUILD)/blit_blqmr.o: $(FBUILD)/blit_ilupcond.o
$(FBUILD)/blit_blqmr_f2py.o: $(FBUILD)/blit_blqmr.o

$(FBUILD)/blit_blqmr.o: $(SRCDIR)/blit_blqmr_sub.f90
$(FBUILD)/blit_matrixutil.o: $(SRCDIR)/blit_matrixutil_sub.f90
$(FBUILD)/blit_sparseutil.o: $(SRCDIR)/blit_sparseutil_sub.f90

$(FBUILD)/libblitf.a: $(FOBJS)
	ar rcs $@ $^

# two Jacobi-preconditioned Fortran solvers alive at once
$(BINDIR)/jacobi_test: jacobi_test.f90 $(FBUILD)/libblitf.a | $(BINDIR)
	$(FC) -O2 -fopenmp -fcheck=all -I$(FBUILD) -J$(BINDIR) -o $@ $< $(FBUILD)/libblitf.a $(FLIBS)

clean:
	rm -rf $(BINDIR) build

.PHONY: all test ocl quick fortran bench clean
