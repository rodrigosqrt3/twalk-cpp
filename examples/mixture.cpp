// Example: a bimodal target, sampled with the original t-walk and with the
// penalised move of penalty.hpp (Medina-Aguayo & Christen, 2022).
//
//   g++ -O2 -std=c++17 -Iinclude examples/mixture.cpp -o mixture -lgsl -lgslcblas
//   ./mixture 200000
//
// The target is the mixture of Example 1 of the paper,
// 0.5 N((0, 0), S1) + 0.5 N((20, -20), S2), with S1 = [1 0.1; 0.1 1] and
// S2 = [16 16; 16 25]. Both chains start in the first mode. The original
// t-walk stays there; the penalised one jumps between the modes. Mode
// switches are still rare events, so the time in each mode varies a lot
// between single chains; estimate the weights from many chains (see the
// penalised_twalk vignette of the R package Rtwalk).

#include <twalk/gsl_rng.hpp>
#include <twalk/penalty.hpp>
#include <twalk/twalk.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

double log_post(const std::vector<double>& x) {
  // Quadratic forms with the inverse covariances:
  // inv(S1) = [1 -0.1; -0.1 1] / 0.99 and inv(S2) = [25 -16; -16 16] / 144.
  const double a = x[0], b = x[1];
  const double q1 = (a * a - 0.2 * a * b + b * b) / 0.99;
  const double c = x[0] - 20, e = x[1] + 20;
  const double q2 = (25 * c * c - 32 * c * e + 16 * e * e) / 144;
  // log(0.5 N1 + 0.5 N2) up to a constant; det(S1) = 0.99, det(S2) = 144.
  const double l1 = -0.5 * std::log(0.99) - 0.5 * q1;
  const double l2 = -0.5 * std::log(144.0) - 0.5 * q2;
  const double m = l1 > l2 ? l1 : l2;
  return m + std::log(std::exp(l1 - m) + std::exp(l2 - m));
}

// Number of switches between the modes and fraction of time in the second.
void report(const char* name, const twalk::Output& out, double acceptance) {
  const std::size_t m = out.n_stored();
  long switches = 0;
  double in_second = 0.0;
  bool prev = out.samples[0] > 10;
  for (std::size_t i = 0; i < m; ++i) {
    bool second = out.samples[i * out.n] > 10;
    switches += (second != prev);
    in_second += second;
    prev = second;
  }
  std::cout << name << ": acceptance " << acceptance << ", mode switches "
            << switches << ", time in the second mode " << in_second / m
            << " (target 0.5)\n";
}

}  // namespace

int main(int argc, char** argv) {
  const long n_iter = argc > 1 ? std::atol(argv[1]) : 200000;
  const std::vector<double> x0 = {0.0, 0.0}, xp0 = {0.5, 0.5};

  twalk::GslRng rng1(2026);
  twalk::State s1 = twalk::initial_state(log_post, x0, xp0);
  twalk::Output standard = twalk::run(s1, log_post, rng1, n_iter);
  report("t-walk          ", standard, standard.acceptance_rate());

  twalk::GslRng rng2(2026);
  twalk::State s2 = twalk::initial_state(log_post, x0, xp0);
  twalk::PenaltySettings pen;
  pen.prob = 0.1;  // the value used in the paper's examples
  twalk::PenalisedOutput penalised =
    twalk::run_penalised(s2, log_post, rng2, n_iter, twalk::Settings(), pen);
  report("penalised t-walk", penalised, penalised.acceptance_rate());
  std::cout << "penalised move: proposed " << penalised.penalty_proposed
            << ", accepted " << penalised.penalty_accepted << '\n';
  return 0;
}
