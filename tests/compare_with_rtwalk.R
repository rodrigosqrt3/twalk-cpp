# Checks that twalk.hpp, driven by R's random number generator, produces
# exactly the same chains as the R package Rtwalk (C++ and R engines).
#
# Run from the twalk-cpp folder:  Rscript tests/compare_with_rtwalk.R

library(Rtwalk)
Sys.setenv(PKG_CPPFLAGS = paste0("-I", normalizePath("include", "/")))
Rcpp::sourceCpp("tests/rtwalk_adapter.cpp")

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

    same <- identical(unname(ref$samples), hpp$samples) &&
      identical(unname(ref$companion_samples), hpp$companion_samples) &&
      identical(as.numeric(ref$log_posterior), hpp$log_posterior) &&
      identical(as.numeric(ref$companion_log_posterior),
                hpp$companion_log_posterior)
    cat(sprintf("%-14s engine %-3s: %s (acceptance %.3f)\n", nm, engine,
                if (same) "identical" else "DIFFERENT",
                sum(hpp$accepted) / n_iter))
    if (!same) {
      failures <- failures + 1
      d <- abs(unname(ref$samples) - hpp$samples)
      cat(sprintf("    samples: max |difference| %.3g, first row that differs: %s\n",
                  max(d), if (any(d > 0)) which(rowSums(d) > 0)[1] else "none"))
      cat(sprintf("    log posterior: max |difference| %.3g; same dims: %s\n",
                  max(abs(as.numeric(ref$log_posterior) - hpp$log_posterior)),
                  identical(dim(unname(ref$samples)), dim(hpp$samples))))
    }
  }
}

# The penalised move (penalty.hpp) against twalk_control(penalty_prob) of
# Rtwalk >= 2.3.0. The compiled engine must give exactly the same chain. The
# pure-R engine may differ in the last bits on some platforms (the compiler
# can fuse multiply-adds that R rounds separately), so it is compared with a
# tolerance; the accept/reject decisions must still be the same.
same_chain <- function(ref, hpp, tol) {
  pairs <- list(
    list(unname(ref$samples), hpp$samples),
    list(unname(ref$companion_samples), hpp$companion_samples),
    list(as.numeric(ref$log_posterior), hpp$log_posterior),
    list(as.numeric(ref$companion_log_posterior), hpp$companion_log_posterior)
  )
  ks <- ref$kernel_statistics
  counts_ok <- identical(as.integer(ks$proposed[1:4]), hpp$proposed) &&
    identical(as.integer(ks$accepted[1:4]), hpp$accepted) &&
    identical(as.integer(unlist(ks[5, c("proposed", "accepted", "moved")])),
              hpp$penalty)
  values_ok <- all(vapply(pairs, function(p) {
    if (tol == 0) identical(p[[1]], p[[2]]) else isTRUE(all.equal(p[[1]], p[[2]], tolerance = tol))
  }, logical(1)))
  counts_ok && values_ok
}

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
      status <- if (same_chain(ref, hpp, 0)) {
        "identical"
      } else if (engine == "R" && same_chain(ref, hpp, 1e-10)) {
        "equal up to rounding"
      } else {
        failures <- failures + 1
        "DIFFERENT"
      }
      cat(sprintf("%-14s engine %-3s: %s (penalised moves %d, accepted %d)\n",
                  nm, engine, status, hpp$penalty[1], hpp$penalty[2]))
    }
  }
}

if (failures > 0) stop(failures, " comparison(s) failed")
cat("\nAll chains agree with Rtwalk.\n")
