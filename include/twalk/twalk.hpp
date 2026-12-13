// twalk.hpp -- header-only C++ implementation of the t-walk
// (Christen & Fox, 2010, "A general purpose sampling algorithm for
// continuous distributions (the t-walk)", Bayesian Analysis 5(2), 263-282).
//
// This is the kernel of the R package Rtwalk (src/twalk_engine.cpp) without
// any dependency on R. The random number generator is a template parameter:
// any type with member functions
//
//     double unif();   // uniform on (0, 1)
//     double norm();   // standard normal
//
// can be used. twalk/gsl_rng.hpp provides one based on the GNU Scientific
// Library. With an adapter to R's generator, the chains are identical, draw by
// draw, to those of Rtwalk (see tests/).
//
// The log posterior is any callable `double f(const std::vector<double>&)`.
// It returns -infinity outside the support; NaN or +infinity are errors.

#ifndef TWALK_TWALK_HPP
#define TWALK_TWALK_HPP

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace twalk {

enum Kernel { TRAVERSE = 0, WALK = 1, BLOW = 2, HOP = 3 };

// Constants of the algorithm, with the defaults of Christen & Fox (2010,
// Section 2.5).
struct Settings {
  double n1 = 4.0;   // expected number of coordinates moved per iteration
  double aw = 1.5;   // walk move parameter
  double at = 6.0;   // traverse move parameter
  double kernel_probs[4] = {0.4918, 0.4918, 0.0082, 0.0082};
};

// Current state of the chain: the two points and their log posteriors.
struct State {
  std::vector<double> x, xp;
  double lp_x, lp_xp;
};

// What happened in one transition.
struct StepInfo {
  Kernel kernel;
  bool moved_xp;   // whether xp (rather than x) was the point proposed
  bool accepted;
  bool changed;    // accepted and the point actually moved
  bool evaluated;  // whether the log posterior was evaluated
};

// Output of run(). Matrices are stored by rows (iteration-major).
struct Output {
  std::size_t n = 0;
  std::vector<double> samples, companion;
  std::vector<double> log_post, companion_log_post;
  long proposed[4] = {0, 0, 0, 0};
  long accepted[4] = {0, 0, 0, 0};
  long moved[4] = {0, 0, 0, 0};
  long n_evals = 0;

  std::size_t n_stored() const { return n == 0 ? 0 : samples.size() / n; }
  double acceptance_rate() const {
    long p = 0, a = 0;
    for (int k = 0; k < 4; ++k) { p += proposed[k]; a += accepted[k]; }
    return p == 0 ? 0.0 : static_cast<double>(a) / p;
  }
};

namespace detail {

template <class Rng>
double simulate_beta(Rng& rng, double at) {
  if (rng.unif() < (at - 1.0) / (2.0 * at)) {
    return std::exp(1.0 / (at + 1.0) * std::log(rng.unif()));
  }
  return std::exp(1.0 / (1.0 - at) * std::log(rng.unif()));
}

// -log g(h | a, b) for the Blow (centre b) and Hop (centre a) proposals.
// Only called with n_phi > 0.
inline double neg_log_density(const std::vector<double>& h,
                              const std::vector<double>& a,
                              const std::vector<double>& b,
                              const std::vector<double>& phi,
                              int n_phi, bool hop) {
  double sigma = 0.0;
  for (std::size_t j = 0; j < h.size(); ++j) {
    double s = phi[j] * std::fabs(b[j] - a[j]);
    if (s > sigma) sigma = s;
  }
  if (hop) sigma = sigma / 3.0;
  if (sigma < DBL_EPSILON) sigma = DBL_EPSILON;

  const std::vector<double>& centre = hop ? a : b;
  long double ss = 0.0;
  for (std::size_t j = 0; j < h.size(); ++j) {
    if (phi[j] != 0.0) {
      double d = h[j] - centre[j];
      ss += d * d;
    }
  }

  const double log_2pi = 1.8378770664093454836;
  return (n_phi / 2.0) * log_2pi + n_phi * std::log(sigma) +
    0.5 * static_cast<double>(ss) / (sigma * sigma);
}

// The objective can take the point as a std::vector<double>, or as a pointer
// and a length, double f(const double* x, int n). The second form is the one
// of the R package Rtwalk (see Rtwalk.h), so the same function can be used
// here and in twalk_native().
template <class F>
auto call_log_post(F& f, const std::vector<double>& h, int)
    -> decltype(static_cast<double>(f(h))) {
  return f(h);
}

template <class F>
auto call_log_post(F& f, const std::vector<double>& h, long)
    -> decltype(static_cast<double>(f(h.data(), static_cast<int>(h.size())))) {
  return f(h.data(), static_cast<int>(h.size()));
}

template <class LogPost>
double checked_log_post(LogPost& log_post, const std::vector<double>& h) {
  double lp = call_log_post(log_post, h, 0);
  if (std::isnan(lp) || lp == std::numeric_limits<double>::infinity()) {
    throw std::domain_error(
      "log posterior must return a finite value or -inf outside the support");
  }
  return lp;
}

inline void check_state(const State& s) {
  if (s.x.empty() || s.xp.size() != s.x.size()) {
    throw std::invalid_argument("x and xp must have the same, positive, length");
  }
}

// Cumulative kernel probabilities, accumulated as R's cumsum() does and
// multiplied by `scale` (1 unless an add-on move takes part of the mass).
inline void cumulative_probs(const Settings& set, double scale, double cum[3]) {
  long double acc = 0.0;
  for (int k = 0; k < 3; ++k) {
    acc += set.kernel_probs[k];
    cum[k] = static_cast<double>(acc) * scale;
  }
}

inline Kernel select_kernel(double u_kernel, const double cum[3]) {
  for (int k = 0; k < 3; ++k) {
    if (u_kernel < cum[k]) return static_cast<Kernel>(k);
  }
  return HOP;
}

// The transition once the kernel and the point to move have been drawn.
template <class Rng, class LogPost>
StepInfo move(State& s, LogPost& log_post, Rng& rng, const Settings& set,
              Kernel kernel, bool moved_xp);

}  // namespace detail

// One t-walk transition. Random numbers are drawn in the same order as in
// Rtwalk, so the same generator gives the same chain.
template <class Rng, class LogPost>
StepInfo step(State& s, LogPost& log_post, Rng& rng,
              const Settings& set = Settings()) {
  detail::check_state(s);
  double cum[3];
  detail::cumulative_probs(set, 1.0, cum);
  Kernel kernel = detail::select_kernel(rng.unif(), cum);
  bool moved_xp = rng.unif() < 0.5;
  return detail::move(s, log_post, rng, set, kernel, moved_xp);
}

namespace detail {

template <class Rng, class LogPost>
StepInfo move(State& s, LogPost& log_post, Rng& rng, const Settings& set,
              Kernel kernel, bool moved_xp) {
  const int n = static_cast<int>(s.x.size());
  const double p_phi = std::min(static_cast<double>(n), set.n1) / n;

  StepInfo info;
  info.kernel = kernel;
  info.moved_xp = moved_xp;

  // `a` is the point being moved and `b` the other point.
  std::vector<double>& a = info.moved_xp ? s.xp : s.x;
  const std::vector<double>& b = info.moved_xp ? s.x : s.xp;
  double& lp_a = info.moved_xp ? s.lp_xp : s.lp_x;

  std::vector<double> h(n), phi(n);
  int n_phi = 0;
  double beta = 0.0;

  if (kernel == TRAVERSE) {
    beta = detail::simulate_beta(rng, set.at);
    for (int j = 0; j < n; ++j) {
      phi[j] = (rng.unif() < p_phi) ? 1.0 : 0.0;
      n_phi += (phi[j] != 0.0);
      h[j] = (phi[j] != 0.0) ? b[j] + beta * (b[j] - a[j]) : a[j];
    }
  } else if (kernel == WALK) {
    std::vector<double> u(n);
    for (int j = 0; j < n; ++j) u[j] = rng.unif();
    for (int j = 0; j < n; ++j) {
      phi[j] = (rng.unif() < p_phi) ? 1.0 : 0.0;
      n_phi += (phi[j] != 0.0);
    }
    const double aw = set.aw;
    for (int j = 0; j < n; ++j) {
      double z = (aw / (1.0 + aw)) * (aw * (u[j] * u[j]) + 2.0 * u[j] - 1.0);
      z = z * phi[j];
      h[j] = a[j] + (a[j] - b[j]) * z;
    }
  } else {
    for (int j = 0; j < n; ++j) {
      phi[j] = (rng.unif() < p_phi) ? 1.0 : 0.0;
      n_phi += (phi[j] != 0.0);
    }
    double sigma = 0.0;
    for (int j = 0; j < n; ++j) {
      double sj = phi[j] * std::fabs(b[j] - a[j]);
      if (sj > sigma) sigma = sj;
    }
    if (kernel == HOP) sigma = sigma / 3.0;
    if (sigma < DBL_EPSILON) sigma = DBL_EPSILON;

    std::vector<double> noise(n);
    for (int j = 0; j < n; ++j) noise[j] = rng.norm() * phi[j];

    for (int j = 0; j < n; ++j) {
      if (kernel == BLOW) {
        h[j] = b[j] * phi[j] + sigma * noise[j] + a[j] * (1.0 - phi[j]);
      } else {
        h[j] = (phi[j] != 0.0) ? a[j] + sigma * noise[j] : a[j];
      }
    }
  }

  double alpha = 0.0;
  double lp_h = lp_a;
  info.evaluated = false;

  if (n_phi == 0) {
    // Identity proposal: accepted with probability one, no evaluation needed.
    alpha = 1.0;
  } else {
    bool degenerate = false;
    if (kernel != TRAVERSE) {
      degenerate = std::equal(h.begin(), h.end(), b.begin());
    }

    if (!degenerate) {
      lp_h = detail::checked_log_post(log_post, h);
      info.evaluated = true;

      if (std::isfinite(lp_h)) {
        double log_alpha = lp_h - lp_a;
        if (kernel == TRAVERSE) {
          log_alpha = log_alpha + (n_phi - 2) * std::log(beta);
        } else if (kernel == BLOW || kernel == HOP) {
          bool hop = (kernel == HOP);
          double w1 = detail::neg_log_density(h, a, b, phi, n_phi, hop);
          double w2 = detail::neg_log_density(a, h, b, phi, n_phi, hop);
          log_alpha = log_alpha + (w1 - w2);
        }
        alpha = (log_alpha >= 0.0) ? 1.0 : std::exp(log_alpha);
      }
    }
  }

  info.accepted = rng.unif() < alpha;
  info.changed = false;
  if (info.accepted) {
    info.changed = !std::equal(h.begin(), h.end(), a.begin());
    a = h;
    lp_a = lp_h;
  }
  return info;
}

}  // namespace detail

// Starting state, evaluating the log posterior at both points. Both must be
// in the support and must differ in every coordinate.
template <class LogPost>
State initial_state(LogPost& log_post, const std::vector<double>& x0,
                    const std::vector<double>& xp0) {
  if (x0.empty() || x0.size() != xp0.size()) {
    throw std::invalid_argument("x0 and xp0 must have the same, positive, length");
  }
  for (std::size_t j = 0; j < x0.size(); ++j) {
    if (x0[j] == xp0[j]) {
      throw std::invalid_argument("x0 and xp0 must differ in every coordinate");
    }
  }
  State s{x0, xp0, detail::checked_log_post(log_post, x0),
          detail::checked_log_post(log_post, xp0)};
  if (!std::isfinite(s.lp_x) || !std::isfinite(s.lp_xp)) {
    throw std::invalid_argument("x0 and xp0 must be in the support");
  }
  return s;
}

namespace detail {

inline void prepare_output(Output& out, const State& s, long n_iter, long thin,
                           bool store_companion) {
  if (n_iter < 0 || thin < 1) {
    throw std::invalid_argument("n_iter must be >= 0 and thin >= 1");
  }
  out.n = s.x.size();
  const std::size_t n_store = static_cast<std::size_t>(n_iter / thin);
  out.samples.reserve(n_store * out.n);
  out.log_post.reserve(n_store);
  if (store_companion) {
    out.companion.reserve(n_store * out.n);
    out.companion_log_post.reserve(n_store);
  }
}

inline void store_state(Output& out, const State& s, bool store_companion) {
  out.samples.insert(out.samples.end(), s.x.begin(), s.x.end());
  out.log_post.push_back(s.lp_x);
  if (store_companion) {
    out.companion.insert(out.companion.end(), s.xp.begin(), s.xp.end());
    out.companion_log_post.push_back(s.lp_xp);
  }
}

}  // namespace detail

// Run n_iter transitions from `s` (which is updated, so a later call
// continues the chain), storing every `thin`-th state.
template <class Rng, class LogPost>
Output run(State& s, LogPost& log_post, Rng& rng, long n_iter,
           const Settings& set = Settings(), long thin = 1,
           bool store_companion = true) {
  Output out;
  detail::prepare_output(out, s, n_iter, thin, store_companion);

  for (long i = 1; i <= n_iter; ++i) {
    StepInfo info = step(s, log_post, rng, set);
    out.proposed[info.kernel] += 1;
    if (info.accepted) out.accepted[info.kernel] += 1;
    if (info.changed) out.moved[info.kernel] += 1;
    if (info.evaluated) out.n_evals += 1;
    if (i % thin == 0) detail::store_state(out, s, store_companion);
  }
  return out;
}

// Write the primary trajectory as CSV: columns x1..xn and log_post.
inline void write_csv(std::ostream& os, const Output& out) {
  os.precision(17);
  for (std::size_t j = 0; j < out.n; ++j) os << 'x' << (j + 1) << ',';
  os << "log_post\n";
  for (std::size_t i = 0; i < out.n_stored(); ++i) {
    for (std::size_t j = 0; j < out.n; ++j) os << out.samples[i * out.n + j] << ',';
    os << out.log_post[i] << '\n';
  }
}

}  // namespace twalk

#endif  // TWALK_TWALK_HPP
