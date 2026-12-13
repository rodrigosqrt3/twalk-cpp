// The objective can be written as f(const std::vector<double>&) or as
// f(const double*, int), the form used by twalk_native() in Rtwalk. Both must
// give exactly the same chain.
#include <twalk/gsl_rng.hpp>
#include <twalk/twalk.hpp>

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

int main() {
  auto lambda_ptr = [](const double* x, int n) { return log_normal_ptr(x, n); };
  auto lambda_vec = [](const std::vector<double>& x) { return log_normal_vec(x); };

  twalk::Output a = chain(log_normal_ptr);
  twalk::Output b = chain(log_normal_vec);
  twalk::Output c = chain(lambda_ptr);
  twalk::Output d = chain(lambda_vec);

  const bool same = a.samples == b.samples && a.samples == c.samples &&
                    a.samples == d.samples && a.log_post == b.log_post &&
                    a.log_post == c.log_post && a.log_post == d.log_post;
  std::printf("%s\n", same ? "OK: pointer and vector objectives give the same chain"
                           : "FAIL: chains differ");
  return same ? 0 : 1;
}
