/*
 *                This source code is part of
 *
 *                          HelFEM
 *                             -
 * Finite element methods for electronic structure calculations on small systems
 *
 * Written by Susi Lehtola, 2018-
 * Copyright (c) 2018- Susi Lehtola
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * See the LICENSE file at the root of this source distribution
 * for the full license text.
 */
#include "otr_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifdef HELFEM_HAVE_OPENTRUSTREGION
#include <opentrustregion.h>

extern "C" {
/// The library records the integer width it was compiled with in this
/// global. The C header picks c_int from OTR_ILP64 on OUR side, so a
/// mismatch silently changes the layout of the settings struct; the
/// symbol lets us refuse instead.
extern bool ilp64;
}
#endif

namespace helfem {
  namespace otr {

#ifdef HELFEM_HAVE_OPENTRUSTREGION
    namespace {
      /// Everything a callback needs, handed to the library as its opaque
      /// host context.
      struct Host {
        const Callbacks *cb;
        int nparam;
        double conv_tol;
        /// The library copies its state here before every callback.
        solver_state_type state;
        /// Set when a callback throws or reports failure. The C boundary
        /// is not exception-safe, so the failure is recorded, the library
        /// is told to stop, and the exception is re-raised in solve().
        std::string failure;

        /// Report a callback failure to the library. The error codes < 100
        /// are the range the library reserves for callback errors.
        int fail(const char *what) {
          if (failure.empty())
            failure = what;
          return 1;
        }
      };

      Host &host(void *context) { return *static_cast<Host *>(context); }

      c_int hess_x_bridge(const c_real *x, c_real *hx, void *context) {
        Host &h = host(context);
        try {
          if (!h.cb->hessian_vector(x, hx))
            return h.fail("the Hessian-vector product failed");
        } catch (std::exception &e) {
          return h.fail(e.what());
        }
        return 0;
      }

      c_int update_orbs_bridge(const c_real *kappa, c_real *func, c_real *grad,
                               c_real *h_diag, hess_x_fp *hess_x_ptr,
                               void *context) {
        Host &h = host(context);
        *hess_x_ptr = hess_x_bridge;
        try {
          double f = 0.0;
          if (!h.cb->update(kappa, f, grad, h_diag))
            return h.fail("the orbital update failed");
          *func = f;
        } catch (std::exception &e) {
          return h.fail(e.what());
        }
        return 0;
      }

      c_int obj_func_bridge(const c_real *kappa, c_real *func, void *context) {
        Host &h = host(context);
        // OpenTrustRegion 2 refused such steps itself; 3 leaves it to the
        // host, which rejects them by an infinite objective.
        const double pi4 = std::atan(1.0);
        for (int i = 0; i < h.nparam; i++)
          if (std::abs(kappa[i]) > pi4) {
            *func = std::numeric_limits<double>::infinity();
            return 0;
          }
        try {
          double f = 0.0;
          if (!h.cb->objective(kappa, f))
            return h.fail("the objective function evaluation failed");
          *func = f;
        } catch (std::exception &e) {
          return h.fail(e.what());
        }
        return 0;
      }

      c_int precond_bridge(const c_real *residual, const c_real *mu,
                           c_real *out, void *context) {
        Host &h = host(context);
        try {
          if (!h.cb->precondition(residual, *mu, out))
            return h.fail("the preconditioner failed");
        } catch (std::exception &e) {
          return h.fail(e.what());
        }
        return 0;
      }

      c_int conv_check_bridge(c_bool *converged, void *context) {
        Host &h = host(context);
        // A custom check replaces the library's RMS-gradient criterion
        // rather than adding to it, so the gradient test is restated here.
        try {
          bool stop = false;
          if (!h.cb->converged(stop))
            return h.fail("the convergence check failed");
          *converged = stop || h.state.grad_rms < h.conv_tol;
        } catch (std::exception &e) {
          return h.fail(e.what());
        }
        return 0;
      }

      /// The library's own output would go through the Fortran runtime's
      /// buffer, which interleaves arbitrarily with HelFEM's stdout.
      void logger_bridge(const char *message, void *) {
        printf("%s\n", message);
        fflush(stdout);
      }

      /// Decode the library's OOEE error code: OO names the component that
      /// reported the failure, EE the failure itself.
      std::string describe_error(int error) {
        static const struct {
          int origin;
          const char *name;
        } origins[] = {{1, "solver"},      {2, "stability check"},
                       {11, "obj_func"},   {12, "update_orbs"},
                       {13, "hess_x"},     {14, "precond"},
                       {15, "conv_check"}, {16, "project"}};

        std::ostringstream oss;
        oss << "OpenTrustRegion failed with error code " << error;
        for (const auto &o : origins)
          if (error / 100 == o.origin) {
            oss << " (reported by " << o.name << ")";
            break;
          }
        return oss.str();
      }

      /// The OpenTrustRegion 2 names of the augmented-Hessian solvers.
      std::string solver_name(const std::string &name) {
        if (name == "davidson" || name == "jacobi-davidson")
          return name + "_ah";
        return name;
      }
    } // namespace

    bool available() { return true; }

    Report solve(int n_param, const Callbacks &cb, const Settings &settings) {
      if (ilp64)
        throw std::logic_error(
            "OpenTrustRegion was built with 64-bit integers, but HelFEM "
            "compiles its header in the 32-bit (LP64) layout. Rebuild the "
            "library with -DINTEGER_SIZE=4.\n");
      if (n_param <= 0)
        throw std::logic_error("OpenTrustRegion: no parameters to optimize.\n");
      if (!cb.update || !cb.objective || !cb.hessian_vector)
        throw std::logic_error("OpenTrustRegion: incomplete callback set.\n");
      const std::string subsystem = solver_name(settings.subsystem_solver);
      if (subsystem.size() > OTR_KW_LEN)
        throw std::logic_error("OpenTrustRegion: subsystem solver name too "
                               "long.\n");

      Host h;
      h.cb = &cb;
      h.nparam = n_param;
      h.conv_tol = settings.conv_tol;

      solver_settings_type s = solver_settings_init();
      s.conv_tol = settings.conv_tol;
      s.start_trust_radius = settings.start_trust_radius;
      s.n_macro = settings.n_macro;
      s.n_micro = settings.n_micro;
      s.n_random_trial_vectors = settings.n_random_trial_vectors;
      s.global_red_factor = settings.global_red_factor;
      s.local_red_factor = settings.local_red_factor;
      s.grad_noise = settings.grad_noise;
      s.line_search = settings.line_search;
      s.stability = settings.stability;
      s.verbose = std::max(0, std::min(settings.verbose, 4));
      s.seed = settings.seed;
      s.logger = logger_bridge;
      if (cb.precondition)
        s.precond = precond_bridge;
      if (cb.converged)
        s.conv_check = conv_check_bridge;
      std::memset(s.subsystem_solver, 0, sizeof(s.subsystem_solver));
      std::strncpy(s.subsystem_solver, subsystem.c_str(), OTR_KW_LEN);
      s.context = &h;

      const c_int error = ::solver(update_orbs_bridge, obj_func_bridge,
                                   (c_int)n_param, &s, &h.state);

      // A callback failure is reported through the library, which unwinds
      // and returns an error code; the real message is the one we recorded.
      if (!h.failure.empty())
        throw std::runtime_error("OpenTrustRegion aborted: " + h.failure + "\n");
      if (error != 0)
        throw std::runtime_error(describe_error((int)error) + "\n");

      Report r;
      r.macro_iterations = (int)h.state.macro_iteration;
      r.n_update = (int)h.state.n_update_orbs;
      r.n_objective = (int)h.state.n_obj_func;
      r.n_hessian = (int)h.state.n_hess_x;
      r.max_precision_reached = h.state.max_precision_reached;
      r.stability_checked = h.state.stability_state.n_hess_x > 0;
      r.min_eigval = h.state.stability_state.min_eigval;
      return r;
    }

#else

    bool available() { return false; }

    Report solve(int, const Callbacks &, const Settings &) {
      throw std::logic_error(
          "This HelFEM was built without OpenTrustRegion, so the "
          "second-order optimizer is unavailable. Configure with "
          "-DHELFEM_OPENTRUSTREGION=ON (needs a Fortran compiler and an "
          "LP64 BLAS/LAPACK).\n");
    }

#endif

  } // namespace otr
} // namespace helfem
