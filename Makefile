# Build the examples:  make
# Objective forms:     make test
# Check against Rtwalk: make check   (needs R with Rtwalk and Rcpp)

CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
LDLIBS    = -lgsl -lgslcblas -lm
HEADERS   = include/twalk/twalk.hpp include/twalk/gsl_rng.hpp include/twalk/penalty.hpp

all: build/normal build/mixture

# Objective as f(vector) and as f(const double*, int) must give the same chain
build/pointer_target: tests/pointer_target.cpp $(HEADERS)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $< -o $@ $(LDFLAGS) $(LDLIBS)

test: build/pointer_target
	./build/pointer_target

build/%: examples/%.cpp $(HEADERS)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $< -o $@ $(LDFLAGS) $(LDLIBS)

check:
	Rscript tests/compare_with_rtwalk.R

clean:
	rm -rf build

.PHONY: all check clean test
