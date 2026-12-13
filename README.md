# twalk-cpp

[![CI](https://github.com/rodrigosqrt3/twalk-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/rodrigosqrt3/twalk-cpp/actions/workflows/ci.yml)

A header-only C++ implementation of the t-walk (Christen & Fox, 2010), with
no dependency on R. The objective function is written in C++ and the program
is compiled directly with g++.

This is the same kernel as the R package
[Rtwalk](https://cran.r-project.org/package=Rtwalk) (version 2.3.0; source on
[GitHub](https://github.com/rodrigosqrt3/Rtwalk)). When it
is driven by R's random number generator, it produces exactly the same chains
as Rtwalk, draw by draw (see [Validation](#validation)). For standalone use it
draws random numbers from the GNU Scientific Library (GSL).

## Files

| File | Contents |
|---|---|
| `include/twalk/twalk.hpp` | the t-walk; no dependencies beyond the C++ standard library |
| `include/twalk/gsl_rng.hpp` | a random number generator based on GSL |
| `include/twalk/penalty.hpp` | optional add-on: the penalised move |
| `examples/normal.cpp` | a complete example |
| `examples/mixture.cpp` | the penalised move on a bimodal target |
| `tests/` | comparison with Rtwalk |

## Quick start

```cpp
#include <twalk/gsl_rng.hpp>
#include <twalk/twalk.hpp>
#include <fstream>

int main() {
  // log of the objective, up to a constant; -infinity outside the support
  auto log_post = [](const std::vector<double>& x) {
    double ss = 0.0;
    for (double xi : x) ss += xi * xi;
    return -0.5 * ss;
  };

  twalk::GslRng rng(2026);                      // seed
  std::vector<double> x0(5, -1.0), xp0(5, 1.0);  // two starting points
  twalk::State s = twalk::initial_state(log_post, x0, xp0);
  twalk::Output out = twalk::run(s, log_post, rng, 100000);

  std::ofstream f("chain.csv");
  twalk::write_csv(f, out);                     // columns x1..xn, log_post
}
```

Compile with

```sh
g++ -O2 -std=c++17 -Iinclude my_model.cpp -o my_model -lgsl -lgslcblas
```

or run `make` to build `examples/normal.cpp`.

## Interface

- `twalk::initial_state(log_post, x0, xp0)` evaluates the objective at the
  two starting points. They must be in the support and must differ in every
  coordinate.
- `twalk::run(state, log_post, rng, n_iter, settings, thin, store_companion)`
  runs `n_iter` iterations and stores every `thin`-th state. `state` is
  updated in place, so a second call continues the chain.
- `twalk::step(state, log_post, rng, settings)` performs a single transition
  and reports the kernel used and whether it was accepted. It can be combined
  with other updates, for example Gibbs steps, as in Section 5 of the paper.
- `twalk::Settings` holds the constants of the algorithm (`n1`, `aw`, `at`
  and the probabilities of the four moves). The defaults are those of the
  paper (Section 2.5).
- `Output` holds the primary trajectory `samples` (stored by rows), the
  companion trajectory, both log objectives, and the number of proposals,
  acceptances and moves for each kernel.

The random number generator is a template parameter: any type with
`double unif()` (uniform on (0, 1)) and `double norm()` (standard normal)
works. `twalk::GslRng` uses the Mersenne Twister by default. Any other GSL
generator can be passed to its constructor, for example
`twalk::GslRng rng(1, gsl_rng_ranlxd2)`.

## The same objective in Rtwalk

The objective can be written either as `double f(const std::vector<double>&)`
or as `double f(const double* x, int n)`. The second form is the one of
`twalk_native()` in Rtwalk (version 2.4.0 and later, header `Rtwalk.h`), so
one function can be compiled both here, for a standalone program, and into R,
where the sampler then calls it without going through the interpreter:

```cpp
double log_normal(const double* x, int n) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  return -0.5 * ss;
}
// here:     twalk::initial_state(log_normal, x0, xp0), twalk::run(...)
// in Rtwalk: twalk(twalk_native(<pointer to log_normal>), ...)
```

`tests/pointer_target.cpp` checks that both forms give the same chain
(`make test`).

## Penalised move (optional add-on)

`include/twalk/penalty.hpp` adds the gradient-free penalised move of
Medina-Aguayo and Christen (2022), which helps the chain jump between
well-separated modes. It is a separate header: `twalk.hpp` alone is the
original t-walk and is not changed by it. The move shifts both points by the
same vector, drawn from a Cauchy proposal penalised near their midpoint, and is
accepted with probability min(1, π(u)π(v) / (π(x)π(x'))). It costs two
evaluations of the objective.

```cpp
#include <twalk/penalty.hpp>

twalk::PenaltySettings pen;
pen.prob = 0.1;    // probability of the penalised move (default 0: off)
pen.kappa = 3.0;   // scale of the proposal, as in the paper
twalk::PenalisedOutput out =
  twalk::run_penalised(s, log_post, rng, 100000, twalk::Settings(), pen);
// out.penalty_proposed, out.penalty_accepted, out.penalty_moved
```

`twalk::step_penalised()` performs a single transition. With `pen.prob = 0`
the chain is exactly that of `twalk::run()`. This is the same move as
`twalk_control(penalty_prob, penalty_kappa)` in Rtwalk 2.3.0; the
`penalised_twalk` vignette of Rtwalk reproduces the examples of the paper.

## Validation

`tests/compare_with_rtwalk.R` compiles `twalk.hpp` with an adapter to R's
generator and compares it with Rtwalk on five targets: normal in 1 and 10
dimensions, Rosenbrock, a target with a restricted support, and a Student t
in 50 dimensions. The samples, the companion samples and both log objectives
are identical to those of Rtwalk's C++ and R engines.

With Rtwalk 2.3.0 or later, the script also compares `penalty.hpp` with
`twalk_control(penalty_prob)` on four targets, including a bimodal mixture.
The chains are identical to those of Rtwalk's C++ engine. Against the pure-R
engine they are identical or, on platforms where the compiler fuses
multiply-adds, equal up to rounding, with the same accept and reject
decisions.

```sh
make check   # or: Rscript tests/compare_with_rtwalk.R
```

## Requirements

A C++17 compiler and GSL (`libgsl-dev` on Debian/Ubuntu, `gsl` on Homebrew;
on Windows, Rtools 4.3 includes it). On macOS, point the compiler to
Homebrew with `make CPPFLAGS=-I$(brew --prefix)/include
LDFLAGS=-L$(brew --prefix)/lib`. The validation also requires R with the
packages Rtwalk and Rcpp.

## Reference

Christen, J. A. and Fox, C. (2010). A general purpose sampling algorithm for
continuous distributions (the t-walk). *Bayesian Analysis*, 5(2), 263–282.

Medina-Aguayo, F. J. and Christen, J. A. (2022). Penalised t-walk MCMC.
*Journal of Statistical Planning and Inference*, 221, 230–247.
doi:10.1016/j.jspi.2022.04.008
