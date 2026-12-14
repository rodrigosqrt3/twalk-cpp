# Checks that twalk.hpp, driven by R's random number generator, produces the
# same chains as the R package Rtwalk (C++ and R engines).
#
# Run from the twalk-cpp folder:  Rscript tests/compare_with_rtwalk.R
#
# The chains must make exactly the same accept/reject decisions, and the
# draws must be bit for bit identical where the platform allows it (x86-64
# Windows). Elsewhere the compiler may fuse multiply-adds, or call a different
# routine, in one build and not in the other, so the last bits of the draws
# can differ and grow slowly over thousands of iterations. Such chains are
# reported as "equal up to rounding" and accepted if every draw and log
# density agrees to a relative 1e-6.

library(Rtwalk)
cat("Rtwalk", as.character(packageVersion("Rtwalk")), "\n\n")
Sys.setenv(PKG_CPPFLAGS = paste0("-I", normalizePath("include", "/")))
Rcpp::sourceCpp("tests/rtwalk_adapter.cpp")

rounding_tolerance <- 1e-6

# "identical", "equal up to rounding" or "DIFFERENT". `penalty` also compares
# the counts of the penalised move.
chain_status <- function(ref, hpp, penalty = FALSE) {
  ks <- ref$kernel_statistics
  counts_ok <- identical(as.integer(ks$proposed[1:4]), hpp$proposed) &&
    identical(as.integer(ks$accepted[1:4]), hpp$accepted)
  if (penalty) {
    counts_ok <- counts_ok &&
      identical(as.integer(unlist(ks[5, c("proposed", "accepted", "moved")])),
                hpp$penalty)
  }
  if (!counts_ok) return("DIFFERENT")

  pairs <- list(
    list(unname(ref$samples), hpp$samples),
    list(unname(ref$companion_samples), hpp$companion_samples),
    list(as.numeric(ref$log_posterior), hpp$log_posterior),
    list(as.numeric(ref$companion_log_posterior), hpp$companion_log_posterior)
  )
  if (all(vapply(pairs, function(p) identical(p[[1]], p[[2]]), logical(1)))) {
    return("identical")
  }
  close <- vapply(pairs, function(p) {
    length(p[[1]]) == length(p[[2]]) &&
      max(abs(p[[1]] - p[[2]])) <= rounding_tolerance * max(1, abs(p[[1]]))
  }, logical(1))
  if (all(close)) "equal up to rounding" else "DIFFERENT"
}

# Largest difference, to show how far apart two chains are.
report_difference <- function(ref, hpp) {
  d <- abs(unname(ref$samples) - hpp$samples)
  cat(sprintf("    samples: max |difference| %.3g; log posterior: %.3g\n",
              max(d),
              max(abs(as.numeric(ref$log_posterior) - hpp$log_posterior))))
}

targets <- list(
  normal_d1 = list(f = function(x) -sum(x^2) / 2, d = 1),
  normal_d10 = list(f = function(x) -sum(x^2) / 2, d = 10),
  rosenbrock_d2 = list(
    f = function(x) -(100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2) / 20, d = 2),
  # support restricted to the positive orthant: tests rejections at -Inf
  gamma_d5 = list(
    f = function(x) if (any(x <= 0)) -Inf else sum(2 * log(x) - x), d = 5),
  t3_d50 = list(f = function(x) -(3 + 50) / 2 * log1p(sum(x^2) / 3), d = 50)
)

n_iter <- 20000
failures <- 0
for (nm in names(targets)) {
  tg <- targets[[nm]]
  set.seed(1)
  x0 <- runif(tg$d, 0.5, 2)
  xp0 <- runif(tg$d, 0.5, 2)

  for (engine in c("cpp", "R")) {
    set.seed(42)
    ref <- twalk(tg$f, n_iter, x0 = x0, xp0 = xp0, show_progress = FALSE,
                 control = twalk_control(engine = engine))
    set.seed(42)
    hpp <- twalk_hpp_run(tg$f, x0, xp0, n_iter)

    status <- chain_status(ref, hpp)
    cat(sprintf("%-14s engine %-3s: %s (acceptance %.3f)\n", nm, engine,
                status, sum(hpp$accepted) / n_iter))
    if (status != "identical") report_difference(ref, hpp)
    if (status == "DIFFERENT") failures <- failures + 1
  }
}

# The penalised move (penalty.hpp) against twalk_control(penalty_prob) of
# Rtwalk >= 2.3.0.
if (packageVersion("Rtwalk") < "2.3.0") {
  cat("\nRtwalk", as.character(packageVersion("Rtwalk")),
      "has no penalised move: penalty.hpp not compared (needs >= 2.3.0).\n")
} else {
  cat("\nPenalised move (penalty.hpp):\n")
  mixture <- function(x) {
    log(0.3 * exp(-0.5 * sum(x^2)) + 0.7 * exp(-0.5 * sum((x - 6)^2)))
  }
  pen_targets <- list(
    normal_d2 = list(f = targets$normal_d10$f, d = 2, prob = 0.3, kappa = 3),
    mixture_d2 = list(f = mixture, d = 2, prob = 0.5, kappa = 2),
    gamma_d5 = c(targets$gamma_d5, prob = 0.5, kappa = 3),
    normal_d15 = list(f = targets$normal_d10$f, d = 15, prob = 0.2, kappa = 3)
  )
  for (nm in names(pen_targets)) {
    tg <- pen_targets[[nm]]
    set.seed(1)
    x0 <- runif(tg$d, 0.5, 2)
    xp0 <- runif(tg$d, 0.5, 2)
    set.seed(42)
    hpp <- twalk_hpp_run_penalised(tg$f, x0, xp0, n_iter, tg$prob, tg$kappa)

    for (engine in c("cpp", "R")) {
      set.seed(42)
      ref <- twalk(tg$f, n_iter, x0 = x0, xp0 = xp0, show_progress = FALSE,
                   control = twalk_control(engine = engine, penalty_prob = tg$prob,
                                           penalty_kappa = tg$kappa))
      status <- chain_status(ref, hpp, penalty = TRUE)
      cat(sprintf("%-14s engine %-3s: %s (penalised moves %d, accepted %d)\n",
                  nm, engine, status, hpp$penalty[1], hpp$penalty[2]))
      if (status != "identical") report_difference(ref, hpp)
      if (status == "DIFFERENT") failures <- failures + 1
    }
  }
}

if (failures > 0) stop(failures, " comparison(s) failed")
cat("\nAll chains agree with Rtwalk.\n")
