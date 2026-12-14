// The objective can be written as f(const std::vector<double>&) or as
// f(const double*, int), the form used by twalk_native() in Rtwalk. Both must
// give exactly the same chain.
#include <twalk/gsl_rng.hpp>
#include <twalk/twalk.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Same signature as an Rtwalk native target.
static double log_normal_ptr(const double* x, int n) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  return -0.5 * ss;
}

static double log_normal_vec(const std::vector<double>& x) {
  return log_normal_ptr(x.data(), static_cast<int>(x.size()));
}

template <class F>
twalk::Output chain(F& f) {
  twalk::GslRng rng(7);
  std::vector<double> x0(4, -1.0), xp0(4, 1.0);
  twalk::State s = twalk::initial_state(f, x0, xp0);
  return twalk::run(s, f, rng, 5000);
}

// Largest absolute difference between two vectors of the same length
// (infinity if the lengths differ).
static double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return INFINITY;
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

int main() {
  auto lambda_ptr = [](const double* x, int n) { return log_normal_ptr(x, n); };
  auto lambda_vec = [](const std::vector<double>& x) { return log_normal_vec(x); };

  twalk::Output a = chain(log_normal_ptr);
  twalk::Output b = chain(log_normal_vec);
  twalk::Output c = chain(lambda_ptr);
  twalk::Output d = chain(lambda_vec);

  // The four forms run the same arithmetic. On platforms where the compiler
  // fuses multiply-adds (Apple Silicon) the last bit can depend on how a
  // function was inlined, so identical chains are not guaranteed there:
  // accept differences of rounding size, and the same number of acceptances.
  double worst = 0.0;
  bool same_decisions = true;
  for (const twalk::Output* o : {&b, &c, &d}) {
    worst = std::max(worst, max_diff(a.samples, o->samples));
    worst = std::max(worst, max_diff(a.log_post, o->log_post));
    for (int k = 0; k < 4; ++k) {
      if (a.accepted[k] != o->accepted[k]) same_decisions = false;
    }
  }

  const bool ok = same_decisions && worst <= 1e-9;
  if (ok && worst == 0.0) {
    std::printf("OK: pointer and vector objectives give the same chain\n");
  } else if (ok) {
    std::printf("OK: the chains agree up to rounding (max difference %.3g)\n", worst);
  } else {
    std::printf("FAIL: chains differ (max difference %.3g, same decisions: %s)\n",
                worst, same_decisions ? "yes" : "no");
  }
  return ok ? 0 : 1;
}