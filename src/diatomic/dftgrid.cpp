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

#include <atomic>
#include <cfloat>
#include <helfem/helfem.h>
#include <cmath>
#include <cstdio>
#include <exception>
// LibXC
#include <xc.h>

#include "dftgrid.h"
#include "../general/dftfuncs.h"
// Angular quadrature
#include "../general/angular.h"

// OpenMP parallellization for XC calculations
#ifdef _OPENMP
#include <omp.h>
#endif

namespace helfem {
  namespace diatomic {
    namespace dftgrid {
      DFTGrid::DFTGrid() {
      }

      DFTGrid::DFTGrid(const helfem::diatomic::basis::TwoDBasis * basp_, int lang_, int mang_) : basp(basp_), lang(lang_), mang(mang_) {
        helfem::Vector cth, phi, wang;
        helfem::angular::angular_chebyshev(lang,mang,cth,phi,wang);
        if(helfem::verbose)
          printf("DFT angular grid of order l=%i m=%i has %i points\n",lang,mang,(int) wang.size());
      }

      DFTGrid::~DFTGrid() {
      }

      static inline int helfem_omp_max_threads() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
      }
      static inline int helfem_omp_thread_num() {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
      }
      static inline bool helfem_omp_in_parallel() {
#ifdef _OPENMP
        return omp_in_parallel() != 0;
#else
        return false;
#endif
      }

      void DFTGrid::ensure_workers(int nthread) {
        if ((int) workers_.size() < nthread) {
          workers_.reserve((size_t) nthread);
          while ((int) workers_.size() < nthread)
            workers_.emplace_back(basp, lang, mang);
        }
      }

      /// The (element, radial point) pairs the grid loops over, flattened.
      /// A molecule has only a handful of radial elements, so parallelising
      /// the element loop alone would leave most of a machine idle; one task
      /// per radial point is dozens.
      static std::vector<std::pair<size_t, size_t>>
      grid_tasks(const helfem::diatomic::basis::TwoDBasis *basp) {
        std::vector<std::pair<size_t, size_t>> tasks;
        for (size_t iel = 0; iel < basp->rad_Nel(); iel++)
          for (size_t irad = 0; irad < (size_t) basp->r(iel).size(); irad++)
            tasks.push_back({iel, irad});
        return tasks;
      }

      void DFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & P_e, helfem::Matrix & H_e, double & Exc, double & Nel, double & Ekin, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/false, /*allow_laplacian=*/false);
        // Eigen flows straight through the worker and remove_boundaries.
        helfem::Matrix H = helfem::Matrix::Zero(basp->Ndummy(),basp->Ndummy());

        double exc=0.0;
        double ekin=0.0;
        double nel=0.0;
        {
          // Loop-invariant: expand once, not once per grid point.
          const helfem::Matrix P_exp(basp->expand_boundaries(P_e));
          const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
          std::vector<helfem::Matrix> Hpart(nthread);
          std::vector<double> excp(nthread, 0.0), ekinp(nthread, 0.0), nelp(nthread, 0.0);
          std::exception_ptr eptr = nullptr;
          std::atomic<bool> failed(false);
#ifdef _OPENMP
#pragma omp parallel if(!nested)
#endif
          {
            DFTGridWorker local_fallback;
            DFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = DFTGridWorker(basp, lang, mang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func,c_func);
              gridp->set_current(current);
              Hpart[tid] = helfem::Matrix::Zero(basp->Ndummy(), basp->Ndummy());
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
              {
                if (!eptr) eptr = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long it = 0; it < (long) tasks.size(); it++) {
              if (failed.load(std::memory_order_relaxed))
                continue;
              try {
                DFTGridWorker & grid = *gridp;
                helfem::Matrix & Hloc = Hpart[tid];
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel,irad);
                grid.update_density(P_exp);
                nelp[tid]+=grid.compute_Nel();
                ekinp[tid]+=grid.compute_Ekin();

                grid.init_xc();
                if(x_func>0)
                  grid.compute_xc(x_func, x_pars, thr);
                if(c_func>0)
                  grid.compute_xc(c_func, c_pars, thr);

                // the assembly contracts a general vector field; build it once
                grid.build_vgrad();
                grid.build_vcurrent();

                excp[tid]+=grid.eval_Exc();
                grid.eval_Fxc(Hloc);
              } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
                {
                  if (!eptr) eptr = std::current_exception();
                  failed.store(true, std::memory_order_relaxed);
                }
              }
            }
          }
          if (eptr) std::rethrow_exception(eptr);
          for (int t = 0; t < nthread; t++) {
            exc += excp[t]; ekin += ekinp[t]; nel += nelp[t];
          }
          for (int t = 0; t < nthread; t++)
            if (Hpart[t].size()) {
              H += Hpart[t];
            }
        }

        // Save outputs
        Exc=exc;
        Ekin=ekin;
        Nel=nel;

        H_e=basp->remove_boundaries(H);
      }

      void DFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & Pa_e, const helfem::Matrix & Pb_e, helfem::Matrix & Ha_e, helfem::Matrix & Hb_e, double & Exc, double & Nel, double & Ekin, bool beta, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/false, /*allow_laplacian=*/false);
        // Eigen flows straight through the worker and remove_boundaries.
        helfem::Matrix Ha = helfem::Matrix::Zero(basp->Ndummy(),basp->Ndummy());
        helfem::Matrix Hb = helfem::Matrix::Zero(basp->Ndummy(),basp->Ndummy());

        double exc=0.0;
        double nel=0.0;
        double ekin=0.0;
        {
          // Loop-invariant: expand once, not once per grid point.
          const helfem::Matrix Pa_exp(basp->expand_boundaries(Pa_e));
          const helfem::Matrix Pb_exp(basp->expand_boundaries(Pb_e));

          const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
          std::vector<helfem::Matrix> Hapart(nthread), Hbpart(nthread);
          std::vector<double> excp(nthread, 0.0), ekinp(nthread, 0.0), nelp(nthread, 0.0);
          std::exception_ptr eptr = nullptr;
          std::atomic<bool> failed(false);
#ifdef _OPENMP
#pragma omp parallel if(!nested)
#endif
          {
            DFTGridWorker local_fallback;
            DFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = DFTGridWorker(basp, lang, mang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func,c_func);
              gridp->set_current(current);
              Hapart[tid] = helfem::Matrix::Zero(basp->Ndummy(),basp->Ndummy());
              Hbpart[tid] = helfem::Matrix::Zero(basp->Ndummy(),basp->Ndummy());
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
              {
                if (!eptr) eptr = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long it = 0; it < (long) tasks.size(); it++) {
              if (failed.load(std::memory_order_relaxed))
                continue;
              try {
                DFTGridWorker & grid = *gridp;
                helfem::Matrix & Haloc = Hapart[tid];
                helfem::Matrix & Hbloc = Hbpart[tid];
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel,irad);
                grid.update_density(Pa_exp,Pb_exp);
                nelp[tid]+=grid.compute_Nel();
                ekinp[tid]+=grid.compute_Ekin();

                grid.init_xc();
                if(x_func>0)
                  grid.compute_xc(x_func, x_pars, thr);
                if(c_func>0)
                  grid.compute_xc(c_func, c_pars, thr);

                // the assembly contracts a general vector field; build it once
                grid.build_vgrad();
                grid.build_vcurrent();

                excp[tid]+=grid.eval_Exc();
                grid.eval_Fxc(Haloc,Hbloc,beta);
              } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
                {
                  if (!eptr) eptr = std::current_exception();
                  failed.store(true, std::memory_order_relaxed);
                }
              }
            }
          }
          if (eptr) std::rethrow_exception(eptr);
          for (int t = 0; t < nthread; t++) {
            exc += excp[t]; ekin += ekinp[t]; nel += nelp[t];
          }
          for (int t = 0; t < nthread; t++)
            if (Hapart[t].size()) { Ha += Hapart[t]; Hb += Hbpart[t]; }
        }

        // Save outputs
        Exc=exc;
        Ekin=ekin;
        Nel=nel;

        // Clean up matrices
        Ha_e=basp->remove_boundaries(Ha);
        Hb_e=basp->remove_boundaries(Hb);
      }

      void DFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & P_e, const std::vector<helfem::Matrix> & dP_e, std::vector<helfem::Matrix> & dH_e, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/true, /*allow_laplacian=*/false);
        dH_e.assign(dP_e.size(), helfem::Matrix());
        if(dP_e.empty())
          return;

        const size_t nt = dP_e.size();
        const Eigen::Index ndum = (Eigen::Index) basp->Ndummy();
        std::vector<helfem::Matrix> dH(nt, helfem::Matrix::Zero(ndum, ndum));
        {
          // Loop-invariant: expand once, not once per grid point.
          const helfem::Matrix P_exp(basp->expand_boundaries(P_e));
          std::vector<helfem::Matrix> dP_exp(nt);
          for(size_t ip=0;ip<nt;ip++)
            dP_exp[ip]=basp->expand_boundaries(dP_e[ip]);

          const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
          const bool check_dfields = (getenv("HELFEM_CHECK_DFIELDS") != nullptr);
          const int nthread = nested ? 1 : helfem_omp_max_threads();
          if (!nested) ensure_workers(nthread);
          std::vector<std::vector<helfem::Matrix>> dHpart(nthread);
          std::exception_ptr eptr = nullptr;
          std::atomic<bool> failed(false);

#ifdef _OPENMP
#pragma omp parallel if(!nested)
#endif
          {
            DFTGridWorker local_fallback;
            DFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = DFTGridWorker(basp, lang, mang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func,c_func);
              gridp->set_current(current);
              dHpart[tid].assign(nt, helfem::Matrix::Zero(ndum, ndum));
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
              {
                if (!eptr) eptr = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long it = 0; it < (long) tasks.size(); it++) {
              if (failed.load(std::memory_order_relaxed))
                continue;
              try {
                DFTGridWorker & grid = *gridp;
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel,irad);
                grid.update_density(P_exp);
                // init_xc allocates the potential buffers the response is
                // written into, and resets the do_gga / do_mgga flags the
                // assembly reads; compute_vxc_fxc evaluates both first and
                // second derivatives in one libxc call.
                grid.init_xc();
                grid.init_fxc();
                if(x_func>0)
                  grid.compute_vxc_fxc(x_func, x_pars, thr);
                if(c_func>0)
                  grid.compute_vxc_fxc(c_func, c_pars, thr);
                for(size_t ip=0;ip<nt;ip++) {
                  helfem::Matrix drho, dgrho, dtau, djp;
                  grid.eval_response_fields(dP_exp[ip], drho, dgrho, dtau, djp);
                  if(check_dfields) {
                    std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_diat)
#endif
                    {
                      try {
                        grid.check_response_fields(P_exp, dP_exp[ip], drho, dgrho, dtau, djp);
                      } catch (...) {
                        crit_eptr = std::current_exception();
                      }
                    }
                    if (crit_eptr) std::rethrow_exception(crit_eptr);
                    grid.update_density(P_exp);
                  }
                  grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau, djp);
                  grid.eval_Fxc(dHpart[tid][ip]);
                }
              } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
                {
                  if (!eptr) eptr = std::current_exception();
                  failed.store(true, std::memory_order_relaxed);
                }
              }
            }
          }
          if (eptr) std::rethrow_exception(eptr);
          for (int t = 0; t < nthread; t++)
            if (!dHpart[t].empty())
              for (size_t ip = 0; ip < nt; ip++)
                dH[ip] += dHpart[t][ip];
        }
        for(size_t ip=0;ip<dH.size();ip++)
          dH_e[ip]=basp->remove_boundaries(dH[ip]);
        if(getenv("HELFEM_CHECK_DFOCK")) {
          // The response Fock matrix must equal a central difference of
          // the ground-state one: dF = [F(P + h dP) - F(P - h dP)]/2h.
          // This tests the whole response path -- kernel, channels and
          // assembly -- against machinery already known to be correct,
          // which the field check alone cannot do.
          double worst = 0.0, scale = 0.0;
          for(size_t ip=0;ip<dP_e.size();ip++) {
            // Scale the step to the perturbation; see the atomic grid for
            // why a fixed one measures its own truncation instead.
            const double h = 1e-5/std::max(1.0, dP_e[ip].cwiseAbs().maxCoeff());
            helfem::Matrix Hp, Hm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P_e + h*dP_e[ip]), Hp, e, n, k, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P_e - h*dP_e[ip]), Hm, e, n, k, thr);
            const helfem::Matrix fd = (Hp-Hm)/(2*h);
            worst = std::max(worst, (dH_e[ip]-fd).cwiseAbs().maxCoeff());
            scale = std::max(scale, fd.cwiseAbs().maxCoeff());
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst/std::max(1e-30, scale));
        }
      }

      void DFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & Pa_e, const helfem::Matrix & Pb_e, const std::vector<helfem::Matrix> & dPa_e, const std::vector<helfem::Matrix> & dPb_e, std::vector<helfem::Matrix> & dHa_e, std::vector<helfem::Matrix> & dHb_e, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/true, /*allow_laplacian=*/false);
        dHa_e.assign(dPa_e.size(), helfem::Matrix());
        dHb_e.assign(dPa_e.size(), helfem::Matrix());
        if(dPa_e.empty())
          return;
        if(dPb_e.size()!=dPa_e.size())
          throw std::logic_error("Got a different number of alpha and beta perturbations.\n");

        const size_t nt = dPa_e.size();
        const Eigen::Index ndum = (Eigen::Index) basp->Ndummy();
        std::vector<helfem::Matrix> dHa(nt, helfem::Matrix::Zero(ndum, ndum));
        std::vector<helfem::Matrix> dHb(nt, helfem::Matrix::Zero(ndum, ndum));
        {
          const helfem::Matrix Pa_exp(basp->expand_boundaries(Pa_e));
          const helfem::Matrix Pb_exp(basp->expand_boundaries(Pb_e));
          std::vector<helfem::Matrix> dPa_exp(nt), dPb_exp(nt);
          for(size_t ip=0;ip<nt;ip++) {
            dPa_exp[ip]=basp->expand_boundaries(dPa_e[ip]);
            dPb_exp[ip]=basp->expand_boundaries(dPb_e[ip]);
          }

          const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
          const bool check_dfields = (getenv("HELFEM_CHECK_DFIELDS") != nullptr);
          const int nthread = nested ? 1 : helfem_omp_max_threads();
          if (!nested) ensure_workers(nthread);
          std::vector<std::vector<helfem::Matrix>> dHapart(nthread), dHbpart(nthread);
          std::exception_ptr eptr = nullptr;
          std::atomic<bool> failed(false);

#ifdef _OPENMP
#pragma omp parallel if(!nested)
#endif
          {
            DFTGridWorker local_fallback;
            DFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = DFTGridWorker(basp, lang, mang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func,c_func);
              gridp->set_current(current);
              dHapart[tid].assign(nt, helfem::Matrix::Zero(ndum, ndum));
              dHbpart[tid].assign(nt, helfem::Matrix::Zero(ndum, ndum));
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
              {
                if (!eptr) eptr = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (long it = 0; it < (long) tasks.size(); it++) {
              if (failed.load(std::memory_order_relaxed))
                continue;
              try {
                DFTGridWorker & grid = *gridp;
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel,irad);
                grid.update_density(Pa_exp,Pb_exp);
                grid.init_xc();
                grid.init_fxc();
                if(x_func>0)
                  grid.compute_vxc_fxc(x_func, x_pars, thr);
                if(c_func>0)
                  grid.compute_vxc_fxc(c_func, c_pars, thr);
                for(size_t ip=0;ip<nt;ip++) {
                  helfem::Matrix drho, dgrho, dtau, djp;
                  grid.eval_response_fields(dPa_exp[ip], dPb_exp[ip], drho, dgrho, dtau, djp);
                  if(check_dfields) {
                    std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_diat)
#endif
                    {
                      try {
                        grid.check_response_fields(Pa_exp, Pb_exp, dPa_exp[ip], dPb_exp[ip],
                                                    drho, dgrho, dtau, djp);
                      } catch (...) {
                        crit_eptr = std::current_exception();
                      }
                    }
                    if (crit_eptr) std::rethrow_exception(crit_eptr);
                    grid.update_density(Pa_exp,Pb_exp);
                  }
                  grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau, djp);
                  grid.eval_Fxc(dHapart[tid][ip],dHbpart[tid][ip],true);
                }
              } catch (...) {
#ifdef _OPENMP
#pragma omp critical(helfem_xc_exception)
#endif
                {
                  if (!eptr) eptr = std::current_exception();
                  failed.store(true, std::memory_order_relaxed);
                }
              }
            }
          }
          if (eptr) std::rethrow_exception(eptr);
          for (int t = 0; t < nthread; t++)
            if (!dHapart[t].empty())
              for (size_t ip = 0; ip < nt; ip++) {
                dHa[ip] += dHapart[t][ip];
                dHb[ip] += dHbpart[t][ip];
              }
        }
        for(size_t ip=0;ip<dHa.size();ip++) {
          dHa_e[ip]=basp->remove_boundaries(dHa[ip]);
          dHb_e[ip]=basp->remove_boundaries(dHb[ip]);
        }
        if(getenv("HELFEM_CHECK_DFOCK")) {
          double worst = 0.0, scale = 0.0;
          for(size_t ip=0;ip<dPa_e.size();ip++) {
            const double h = 1e-5/std::max({1.0, dPa_e[ip].cwiseAbs().maxCoeff(),
                                             dPb_e[ip].cwiseAbs().maxCoeff()});
            helfem::Matrix Hap, Ham, Hbp, Hbm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars,
                     helfem::Matrix(Pa_e + h*dPa_e[ip]), helfem::Matrix(Pb_e + h*dPb_e[ip]),
                     Hap, Hbp, e, n, k, true, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars,
                     helfem::Matrix(Pa_e - h*dPa_e[ip]), helfem::Matrix(Pb_e - h*dPb_e[ip]),
                     Ham, Hbm, e, n, k, true, thr);
            const helfem::Matrix fda = (Hap-Ham)/(2*h), fdb = (Hbp-Hbm)/(2*h);
            worst = std::max(worst, (dHa_e[ip]-fda).cwiseAbs().maxCoeff());
            worst = std::max(worst, (dHb_e[ip]-fdb).cwiseAbs().maxCoeff());
            scale = std::max(scale, fda.cwiseAbs().maxCoeff());
            scale = std::max(scale, fdb.cwiseAbs().maxCoeff());
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst/std::max(1e-30, scale));
        }
      }

    }
  }
}
