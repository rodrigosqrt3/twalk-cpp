// penalty.hpp -- optional add-on to twalk.hpp: the gradient-free penalised
// move of Medina-Aguayo, F. J. and Christen, J. A. (2022), "Penalised t-walk
// MCMC", Journal of Statistical Planning and Inference 221, 230-247,
// doi:10.1016/j.jspi.2022.04.008 (Section 2.3, Algorithms 2 and 3).
//
// The core twalk.hpp is not changed by this header: its step() and run() are
// still the original t-walk. step_penalised() and run_penalised() add a fifth
// move, taken with probability `prob` (the four t-walk moves are rescaled by
// 1 - prob). This is the same move as `twalk_control(penalty_prob, ...)` in
// Rtwalk (>= 2.3.0), and with R's generator the chains are the same.
//
// The move. With centre mu = (x + x')/2 and scales s = |x - x'|, a shift w - mu
// is drawn by rejection from a multivariate Cauchy with scale kappa * s,
// penalised near the centre by phi = 1 - (1 + q/2)^(-(d + 2)/2), where q is
// the squared scaled distance to the centre. Both points are shifted by the
// same vector, and their labels are exchanged with probability 1/2 (equations
// 5 and 6 of the paper). The shift keeps |x - x'|, so the proposal terms
// cancel and the acceptance probability is
//
//     min(1, pi(u) pi(v) / (pi(x) pi(x'))).
//
// Coordinates with x_j = x'_j have zero scale and are not moved; d is the
// number of the others. Each penalised move costs two evaluations.

#ifndef TWALK_PENALTY_HPP
#define TWALK_PENALTY_HPP

#include <twalk/twalk.hpp>

namespace twalk {

struct PenaltySettings {
  double prob = 0.0;   // probability of the penalised move, in [0, 1)
  double kappa = 3.0;  // scale of the Cauchy proposal (paper, Section 3)
};

// What happened in one transition of step_penalised().
struct PenalisedStepInfo {
  bool penalised;    // whether the penalised move was used
  StepInfo info;     // t-walk move (info.kernel is meaningful only if !penalised)
  int n_evals;       // log posterior evaluations in this transition (0 to 2)
};

// Output of run_penalised(): the t-walk counts in the base class and the
// counts of the penalised move here.
struct PenalisedOutput : Output {
  long penalty_proposed = 0, penalty_accepted = 0, penalty_moved = 0;

  double acceptance_rate() const {
    long p = penalty_proposed, a = penalty_accepted;
    for (int k = 0; k < 4; ++k) { p += proposed[k]; a += accepted[k]; }
    return p == 0 ? 0.0 : static_cast<double>(a) / p;
  }
};

// Common shift of the penalised move (Algorithm 2). Returns the number of
// rejection-sampling trials (0 when x = x').
template <class Rng>
long penalty_shift(const std::vector<double>& x, const std::vector<double>& xp,
                   double kappa, Rng& rng, std::vector<double>& delta) {
  const std::size_t n = x.size();
  delta.assign(n, 0.0);
  std::vector<double> scale(n), z(n);
  int n_active = 0;
  for (std::size_t j = 0; j < n; ++j) {
    scale[j] = std::fabs(x[j] - xp[j]);
    if (scale[j] > 0.0) n_active += 1;
  }
  if (n_active == 0) return 0;

  long n_trials = 0;
  double zeta;
  while (true) {
    n_trials += 1;
    zeta = rng.norm();
    for (std::size_t j = 0; j < n; ++j) z[j] = rng.norm();
    double omega = rng.unif();
    if (zeta == 0.0) continue;
    long double ss = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      if (scale[j] > 0.0) ss += z[j] * z[j];
    }
    double q = (kappa * kappa * static_cast<double>(ss)) / (zeta * zeta);
    double phi = 1.0 - std::exp(-(n_active + 2.0) / 2.0 * std::log1p(q / 2.0));
    if (!(phi < omega)) break;
  }

  for (std::size_t j = 0; j < n; ++j) {
    delta[j] = kappa * scale[j] * z[j] / std::fabs(zeta);
  }
  return n_trials;
}

namespace detail {

inline bool all_finite(const std::vector<double>& v) {
  for (double vj : v) {
    if (!std::isfinite(vj)) return false;
  }
  return true;
}

inline void check_penalty(const PenaltySettings& pen) {
  if (!(pen.prob >= 0.0 && pen.prob < 1.0)) {
    throw std::invalid_argument("penalty prob must be in [0, 1)");
  }
  if (!(pen.kappa > 0.0) || !std::isfinite(pen.kappa)) {
    throw std::invalid_argument("penalty kappa must be positive and finite");
  }
}

// The penalised move (Algorithm 3). With `swap`, the labels of the shifted
// points are exchanged (equation 6).
template <class Rng, class LogPost>
PenalisedStepInfo penalty_move(State& s, LogPost& log_post, Rng& rng,
                               double kappa, bool swap) {
  const std::size_t n = s.x.size();
  PenalisedStepInfo out;
  out.penalised = true;
  out.n_evals = 0;
  out.info.kernel = HOP;  // unused
  out.info.moved_xp = swap;

  std::vector<double> delta;
  penalty_shift(s.x, s.xp, kappa, rng, delta);
  const std::vector<double>& first = swap ? s.xp : s.x;
  const std::vector<double>& second = swap ? s.x : s.xp;
  std::vector<double> new_x(n), new_xp(n);
  for (std::size_t j = 0; j < n; ++j) {
    new_x[j] = first[j] + delta[j];
    new_xp[j] = second[j] + delta[j];
  }

  const bool identity = new_x == s.x && new_xp == s.xp;
  double alpha = 0.0;
  double lp_new_x = s.lp_x, lp_new_xp = s.lp_xp;
  if (identity) {
    alpha = 1.0;
  } else if (all_finite(new_x) && all_finite(new_xp)) {
    lp_new_x = checked_log_post(log_post, new_x);
    out.n_evals = 1;
    if (std::isfinite(lp_new_x)) {
      lp_new_xp = checked_log_post(log_post, new_xp);
      out.n_evals = 2;
      if (std::isfinite(lp_new_xp)) {
        double log_alpha = (lp_new_x + lp_new_xp) - (s.lp_x + s.lp_xp);
        alpha = (log_alpha >= 0.0) ? 1.0 : std::exp(log_alpha);
      }
    }
  }
  out.info.evaluated = out.n_evals > 0;

  out.info.accepted = rng.unif() < alpha;
  out.info.changed = out.info.accepted && !identity;
  if (out.info.accepted) {
    s.x = new_x;
    s.xp = new_xp;
    s.lp_x = lp_new_x;
    s.lp_xp = lp_new_xp;
  }
  return out;
}

}  // namespace detail

// One transition: the penalised move with probability pen.prob, otherwise a
// t-walk move. Random numbers are drawn in the same order as in Rtwalk.
// With pen.prob = 0 this is exactly twalk::step().
template <class Rng, class LogPost>
PenalisedStepInfo step_penalised(State& s, LogPost& log_post, Rng& rng,
                                 const Settings& set = Settings(),
                                 const PenaltySettings& pen = PenaltySettings()) {
  detail::check_state(s);
  detail::check_penalty(pen);
  double cum[3];
  detail::cumulative_probs(set, 1.0 - pen.prob, cum);
  double u_kernel = rng.unif();
  Kernel kernel = detail::select_kernel(u_kernel, cum);
  bool penalised = kernel == HOP && pen.prob > 0.0 && u_kernel >= 1.0 - pen.prob;
  bool moved_xp = rng.unif() < 0.5;

  if (penalised) {
    return detail::penalty_move(s, log_post, rng, pen.kappa, moved_xp);
  }
  PenalisedStepInfo out;
  out.penalised = false;
  out.info = detail::move(s, log_post, rng, set, kernel, moved_xp);
  out.n_evals = out.info.evaluated ? 1 : 0;
  return out;
}

// As twalk::run(), with the penalised move.
template <class Rng, class LogPost>
PenalisedOutput run_penalised(State& s, LogPost& log_post, Rng& rng, long n_iter,
                              const Settings& set = Settings(),
                              const PenaltySettings& pen = PenaltySettings(),
                              long thin = 1, bool store_companion = true) {
  detail::check_penalty(pen);
  PenalisedOutput out;
  detail::prepare_output(out, s, n_iter, thin, store_companion);

  for (long i = 1; i <= n_iter; ++i) {
    PenalisedStepInfo r = step_penalised(s, log_post, rng, set, pen);
    if (r.penalised) {
      out.penalty_proposed += 1;
      if (r.info.accepted) out.penalty_accepted += 1;
      if (r.info.changed) out.penalty_moved += 1;
    } else {
      out.proposed[r.info.kernel] += 1;
      if (r.info.accepted) out.accepted[r.info.kernel] += 1;
      if (r.info.changed) out.moved[r.info.kernel] += 1;
    }
    out.n_evals += r.n_evals;
    if (i % thin == 0) detail::store_state(out, s, store_companion);
  }
  return out;
}

}  // namespace twalk

#endif  // TWALK_PENALTY_HPP
