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

#include <cfloat>
#include <cmath>
#include <cstdio>
// LibXC
#include <xc.h>

#include "dftgrid.h"
#include "../general/dftfuncs.h"

// OpenMP parallellization for XC calculations
#ifdef _OPENMP
#include <omp.h>
#endif

namespace helfem {
  namespace sadatom {
    namespace dftgrid {
      DFTGridWorker::DFTGridWorker() {
      }

      DFTGridWorker::DFTGridWorker(const helfem::sadatom::basis::TwoDBasis * basp_) : basp(basp_) {
        do_grad=false;
        do_tau=false;
        do_lapl=false;
      }

      DFTGridWorker::~DFTGridWorker() {
      }

      //! Radius below which the centrifugal l(l+1)/r^2 term of the
      //! kinetic energy density is faded out.  The term is bounded as
      //! r->0 (the wave function goes as r^l), but it is EVALUATED as a
      //! quotient of two quantities that both vanish there, so below a
      //! fraction of a milli-bohr it is roundoff amplified by 1/r^2 --
      //! HelFEM used to hide that behind max(term2, 0).  That clamp is a
      //! kink, and a kink has no derivative: it is precisely why the
      //! analytic response could not be made to agree with finite
      //! differences for an occupied l>0 shell.  A smooth damping that
      //! depends only on r, never on the density matrix, is both bounded
      //! and exactly differentiable, so the response below is the true
      //! derivative of the energy the code actually evaluates.
      static double centrifugal_damping(double r, int Z) {
        // A C^infinity transition that is IDENTICALLY one outside the
        // pathological shell and identically zero inside it, so the
        // energy is untouched wherever the centrifugal term carries any
        // density.  Both endpoints are fixed radii: the switch never
        // depends on the density matrix, so d(tau)/dP carries it as a
        // constant factor and the analytic response remains the exact
        // derivative of the energy the code evaluates.  The window
        // scales as 1/Z because that is how the region where
        // |psi_l(r)|^2/r^2 is dominated by cancellation scales.
        const double scale = 1.0/std::max(1, Z);
        // c1 is CALIBRATED, not guessed: the full three-dimensional
        // atomic worker computes tau from genuine theta/phi derivatives
        // and so needs no reduction at all, which makes its energy an
        // independent reference for this one.  Against it, Ne/TPSS
        // gives 1e-10 Ha at c1 = 0.003 but fails the finite-difference
        // derivative test; c1 = 0.02 is the narrowest window that
        // passes, and costs 3.4e-8 Ha (N: 9.3e-9).  Widening to 0.03
        // triples that for no gain.  Override with HELFEM_TAU_CENT_R1
        // to trade smoothness against that residual.
        static const double c1 = []() {
          const char * e = getenv("HELFEM_TAU_CENT_R1");
          return e ? atof(e) : 0.02;
        }();
        const double r1 = c1*scale, r0 = 0.01*r1;
        if(r <= r0) return 0.0;
        if(r >= r1) return 1.0;
        const double t = (r - r0)/(r1 - r0);
        const double a = std::exp(-1.0/t), b = std::exp(-1.0/(1.0 - t));
        return a/(a + b);
      }

      static helfem::Matrix gather_submatrix(const helfem::Matrix & M,
                                             const std::vector<Eigen::Index> & bf_ind) {
        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();
        if (nbf == 0)
          return helfem::Matrix(0, 0);
        if (M.size() == 0)
          return helfem::Matrix::Zero(nbf, nbf);
        if (bf_ind.back() - bf_ind.front() + 1 == nbf)
          return M.block(bf_ind.front(), bf_ind.front(), nbf, nbf);
        helfem::Matrix out(nbf, nbf);
        for (Eigen::Index i = 0; i < nbf; i++)
          for (Eigen::Index j = 0; j < nbf; j++)
            out(i, j) = M(bf_ind[(size_t)i], bf_ind[(size_t)j]);
        return out;
      }

      static void scatter_submatrix_add(helfem::Matrix & dest,
                                        const helfem::Matrix & src,
                                        const std::vector<Eigen::Index> & bf_ind) {
        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();
        if (nbf == 0)
          return;
        if (bf_ind.back() - bf_ind.front() + 1 == nbf) {
          dest.block(bf_ind.front(), bf_ind.front(), nbf, nbf) += src;
          return;
        }
        for (Eigen::Index i = 0; i < nbf; i++)
          for (Eigen::Index j = 0; j < nbf; j++)
            dest(bf_ind[(size_t)i], bf_ind[(size_t)j]) += src(i, j);
      }

      void DFTGridWorker::update_density_rad(const helfem::Matrix & Prad,
                                             const helfem::Matrix * Pl0) {
        const helfem::Matrix P = gather_submatrix(Prad, bf_ind);
        helfem::Matrix Pl;
        if (do_tau) {
          if (Pl0)
            Pl = gather_submatrix(*Pl0, bf_ind);
          else
            Pl = helfem::Matrix::Zero(P.rows(), P.cols());
        }

        // Non-polarized calculation.
        polarized=false;

        // Update density vector (bf is real, so conj(bf)==bf)
        Pv=P*bf;

        // Calculate density
        rho = helfem::Matrix::Zero(1, wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          rho(0,ip)=(Pv.col(ip).array()*bf.col(ip).array()).sum();

        // Calculate gradient
        if(do_grad) {
          grho = helfem::Matrix::Zero(1, wtot.size());
          sigma = helfem::Matrix::Zero(1, wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            // Calculate values
            double g_rad=grho(0,ip)=2.0*(Pv.col(ip).array()*bf_rho.col(ip).array()).sum();
            // Compute sigma as well
            sigma(0,ip)=g_rad*g_rad;
          }
        }

        // Calculate kinetic energy density
        if(do_tau || do_lapl) {
          helfem::Matrix Pvp = P*bf_rho;

          if(do_tau) {
            helfem::Matrix Plv = Pl*bf;
            tau = helfem::Matrix::Zero(1, wtot.size());
            tau_centrifugal = helfem::Matrix::Zero(1, wtot.size());
            for(Eigen::Index ip=0;ip<wtot.size();ip++) {
              // First term: P(u,v) * \chi_u' \chi_v'
              double term1 = (Pvp.col(ip).array()*bf_rho.col(ip).array()).sum();
              // Second term: l(l+1) Pl(u,v) \chi_u \chi_v / r^2
              double term2 = (Plv.col(ip).array()*bf.col(ip).array()).sum()/(r(ip)*r(ip));
              // The second term is ill-behaved near the nucleus; fade
              // it out smoothly (see centrifugal_damping).
              tau_centrifugal(0,ip) = centrifugal_damping(r(ip), basp->Z());
              tau(0,ip) = 0.5*(term1 + tau_centrifugal(0,ip)*term2);
            }
          }

          if(do_lapl) {
            lapl = helfem::Matrix::Zero(1, wtot.size());
            for(Eigen::Index ip=0;ip<wtot.size();ip++) {
              // First term: P(u,v) * \chi_u' \chi_v'
              double term1 = 2.0*(Pvp.col(ip).array()*bf_rho.col(ip).array()).sum();
              // Second term: P(u,v) \chi_u \chi_v''
              double term2 = 2.0*(Pv.col(ip).array()*bf_rho2.col(ip).array()).sum();
              // Third term: P(u,v) * \chi_u \chi_v' / r
              double term3 = 4.0*(Pv.col(ip).array()*bf_rho.col(ip).array()).sum()/r(ip);

              // Store values
              lapl(0,ip)=term1+term2+term3;
            }
          }
        }
      }

      void DFTGridWorker::update_density(const std::vector<helfem::Matrix> & Pc0) {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        helfem::Matrix Prad = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pl;
        if (do_tau) Pl = helfem::Matrix::Zero(Nrad, Nrad);
        for(size_t islice=0; islice<Pc0.size(); islice++) {
          if(Pc0[islice].size() == 0) continue;
          Prad += Pc0[islice];
          if(do_tau && islice > 0)
            Pl += ((double)(islice*(islice+1))) * Pc0[islice];
        }
        update_density_rad(Prad, do_tau ? &Pl : nullptr);
      }

      void DFTGridWorker::update_density_rad(const helfem::Matrix & Pa0,
                                             const helfem::Matrix & Pb0,
                                             const helfem::Matrix * Pal0,
                                             const helfem::Matrix * Pbl0) {
        const helfem::Matrix Pa = gather_submatrix(Pa0, bf_ind);
        const helfem::Matrix Pb = gather_submatrix(Pb0, bf_ind);
        helfem::Matrix Pal, Pbl;
        if (do_tau) {
          Pal = Pal0 ? gather_submatrix(*Pal0, bf_ind) : helfem::Matrix::Zero(Pa.rows(), Pa.cols());
          Pbl = Pbl0 ? gather_submatrix(*Pbl0, bf_ind) : helfem::Matrix::Zero(Pb.rows(), Pb.cols());
        }

        // Polarized calculation.
        polarized=true;

        // Update density vector (bf is real, so conj(bf)==bf)
        Pav=Pa*bf;
        Pbv=Pb*bf;

        // Calculate density
        rho = helfem::Matrix::Zero(2, wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++) {
          rho(0,ip)=(Pav.col(ip).array()*bf.col(ip).array()).sum();
          rho(1,ip)=(Pbv.col(ip).array()*bf.col(ip).array()).sum();
        }

        // Calculate gradient
        if(do_grad) {
          grho = helfem::Matrix::Zero(2, wtot.size());
          sigma = helfem::Matrix::Zero(3, wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            double ga_rad=grho(0,ip)=2.0*(Pav.col(ip).array()*bf_rho.col(ip).array()).sum();
            double gb_rad=grho(1,ip)=2.0*(Pbv.col(ip).array()*bf_rho.col(ip).array()).sum();

            // Compute sigma as well
            sigma(0,ip)=ga_rad*ga_rad;
            sigma(1,ip)=ga_rad*gb_rad;
            sigma(2,ip)=gb_rad*gb_rad;
          }
        }

        // Calculate kinetic energy density
        if(do_tau || do_lapl) {
          helfem::Matrix Pavp = Pa*bf_rho;
          helfem::Matrix Pbvp = Pb*bf_rho;

          if(do_tau) {
            helfem::Matrix Palv = Pal*bf;
            helfem::Matrix Pblv = Pbl*bf;
            tau = helfem::Matrix::Zero(2, wtot.size());
            tau_centrifugal = helfem::Matrix::Zero(2, wtot.size());
            for(Eigen::Index ip=0;ip<wtot.size();ip++) {
              // First term: P(u,v) * \chi_u' \chi_v'
              double term1a = (Pavp.col(ip).array()*bf_rho.col(ip).array()).sum();
              double term1b = (Pbvp.col(ip).array()*bf_rho.col(ip).array()).sum();
              // Second term: l(l+1) Pl(u,v) \chi_u \chi_v / r^2
              double term2a = (Palv.col(ip).array()*bf.col(ip).array()).sum()/(r(ip)*r(ip));
              double term2b = (Pblv.col(ip).array()*bf.col(ip).array()).sum()/(r(ip)*r(ip));
              // The second term is ill-behaved near the nucleus; fade
              // it out smoothly (see centrifugal_damping).
              tau_centrifugal(0,ip) = tau_centrifugal(1,ip) =
                centrifugal_damping(r(ip), basp->Z());
              tau(0,ip) = 0.5*(term1a + tau_centrifugal(0,ip)*term2a);
              tau(1,ip) = 0.5*(term1b + tau_centrifugal(1,ip)*term2b);
            }
          }

          if(do_lapl) {
            lapl = helfem::Matrix::Zero(2, wtot.size());
            for(Eigen::Index ip=0;ip<wtot.size();ip++) {
              // First term: P(u,v) * \chi_u' \chi_v'
              double term1a = 2.0*(Pavp.col(ip).array()*bf_rho.col(ip).array()).sum();
              double term1b = 2.0*(Pbvp.col(ip).array()*bf_rho.col(ip).array()).sum();
              // Second term: P(u,v) \chi_u \chi_v''
              double term2a = 2.0*(Pav.col(ip).array()*bf_rho2.col(ip).array()).sum();
              double term2b = 2.0*(Pbv.col(ip).array()*bf_rho2.col(ip).array()).sum();
              // Third term: P(u,v) * \chi_u \chi_v' / r
              double term3a = 4.0*(Pav.col(ip).array()*bf_rho.col(ip).array()).sum()/r(ip);
              double term3b = 4.0*(Pbv.col(ip).array()*bf_rho.col(ip).array()).sum()/r(ip);

              // Store values
              lapl(0,ip)=term1a+term2a+term3a;
              lapl(1,ip)=term1b+term2b+term3b;
            }
          }
        }
      }

      void DFTGridWorker::update_density(const std::vector<helfem::Matrix> & Pac0, const std::vector<helfem::Matrix> & Pbc0) {
        if(Pac0.empty() || Pbc0.empty()) {
          throw std::runtime_error("Error - density matrix is empty!\n");
        }
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        helfem::Matrix Pa = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pb = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pal, Pbl;
        if (do_tau) {
          Pal = helfem::Matrix::Zero(Nrad, Nrad);
          Pbl = helfem::Matrix::Zero(Nrad, Nrad);
        }
        for(size_t islice=0; islice<Pac0.size(); islice++) {
          if(Pac0[islice].size() == 0) continue;
          Pa += Pac0[islice];
          if(do_tau && islice > 0)
            Pal += ((double)(islice*(islice+1))) * Pac0[islice];
        }
        for(size_t islice=0; islice<Pbc0.size(); islice++) {
          if(Pbc0[islice].size() == 0) continue;
          Pb += Pbc0[islice];
          if(do_tau && islice > 0)
            Pbl += ((double)(islice*(islice+1))) * Pbc0[islice];
        }
        update_density_rad(Pa, Pb, do_tau ? &Pal : nullptr, do_tau ? &Pbl : nullptr);
      }



      // init_xc, zero_Exc: inherited from
      // helfem::dftgrid_common::DFTGridWorkerBase.

      // The compute_xc implementation is inherited; the NaN-guard
      // diagnostic that lived here is now in the base and runs for
      // atomic and diatomic too.


      // eval_Exc: inherited from DFTGridWorkerBase.

      helfem::Matrix DFTGridWorker::eval_density(const std::vector<helfem::Matrix> & Pc0) const {
        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();

        // Sum the l-slices first: only the total density enters an LDA
        // kernel, and the gather is the expensive part.
        helfem::Matrix P = helfem::Matrix::Zero(nbf, nbf);
        for(size_t islice=0; islice<Pc0.size(); islice++) {
          if(Pc0[islice].size() == 0) continue;
          for(size_t i=0;i<bf_ind.size();i++)
            for(size_t j=0;j<bf_ind.size();j++)
              P(i,j) += Pc0[islice](bf_ind[i], bf_ind[j]);
        }

        helfem::Matrix Pvloc = P*bf;
        helfem::Matrix drho = helfem::Matrix::Zero(1, wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          drho(0,ip) = (Pvloc.col(ip).array()*bf.col(ip).array()).sum();
        return drho;
      }

      void DFTGridWorker::check_response_fields_rad(const helfem::Matrix & Prad,
                                                    const helfem::Matrix * Pl,
                                                    const helfem::Matrix & dPrad,
                                                    const helfem::Matrix * dPl,
                                                    const helfem::Matrix & drho,
                                                    const helfem::Matrix & dgrho,
                                                    const helfem::Matrix & dtau) {
        const double h = 1e-5;
        const Eigen::Index Nrad = Prad.rows();
        const helfem::Matrix Pp = Prad + h*dPrad;
        const helfem::Matrix Pm = Prad - h*dPrad;
        helfem::Matrix Plp, Plm;
        if(do_tau) {
          const helfem::Matrix Pl0 = Pl ? *Pl : helfem::Matrix::Zero(Nrad, Nrad);
          const helfem::Matrix dPl0 = dPl ? *dPl : helfem::Matrix::Zero(Nrad, Nrad);
          Plp = Pl0 + h*dPl0;
          Plm = Pl0 - h*dPl0;
        }
        update_density_rad(Pp, do_tau ? &Plp : nullptr);
        const helfem::Matrix rp(rho), gp(grho), tp(tau);
        update_density_rad(Pm, do_tau ? &Plm : nullptr);
        const helfem::Matrix rm(rho), gm(grho), tm(tau);
        double er = 0.0, eg = 0.0, et = 0.0;
        auto rel = [](double a, double b) {
          return std::abs(a-b)/std::max(1e-10, std::abs(b));
        };
        for(Eigen::Index i=0;i<drho.cols();i++)
          for(Eigen::Index sp=0;sp<drho.rows();sp++) {
            er = std::max(er, rel(drho(sp,i), (rp(sp,i)-rm(sp,i))/(2*h)));
            if(do_grad)
              eg = std::max(eg, rel(dgrho(sp,i), (gp(sp,i)-gm(sp,i))/(2*h)));
            if(do_tau)
              et = std::max(et, rel(dtau(sp,i), (tp(sp,i)-tm(sp,i))/(2*h)));
          }
#ifdef _OPENMP
#pragma omp critical(helfem_check_dfields)
#endif
        {
          static double wr=0, wg=0, wt=0;
          wr=std::max(wr,er); wg=std::max(wg,eg); wt=std::max(wt,et);
          fprintf(stderr, "DFIELDS worst rel dev: drho %.3e  dgrho %.3e  "
                  "dtau %.3e\n", wr, wg, wt);
        }
      }

      void DFTGridWorker::check_response_fields(const helfem::Cube & P,
                                                const helfem::Cube & dP,
                                                const helfem::Matrix & drho,
                                                const helfem::Matrix & dgrho,
                                                const helfem::Matrix & dtau) {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        helfem::Matrix Prad = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix dPrad = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pl, dPl;
        if(do_tau) {
          Pl = helfem::Matrix::Zero(Nrad, Nrad);
          dPl = helfem::Matrix::Zero(Nrad, Nrad);
        }
        for(size_t l=0;l<P.size();l++) {
          if(P[l].size() > 0) {
            Prad += P[l];
            if(do_tau && l > 0) Pl += ((double)(l*(l+1))) * P[l];
          }
          if(l < dP.size() && dP[l].size() > 0) {
            dPrad += dP[l];
            if(do_tau && l > 0) dPl += ((double)(l*(l+1))) * dP[l];
          }
        }
        check_response_fields_rad(Prad, do_tau ? &Pl : nullptr,
                                  dPrad, do_tau ? &dPl : nullptr,
                                  drho, dgrho, dtau);
      }

      void DFTGridWorker::eval_response_fields_rad(const helfem::Matrix & dPrad,
                                                   const helfem::Matrix * dPl0,
                                                   helfem::Matrix & drho,
                                                   helfem::Matrix & dgrho,
                                                   helfem::Matrix & dtau) const {
        const helfem::Matrix P = gather_submatrix(dPrad, bf_ind);
        const helfem::Matrix Pv = P*bf;

        drho = helfem::Matrix::Zero(1, wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          drho(0,ip) = (Pv.col(ip).array()*bf.col(ip).array()).sum();

        if(do_grad) {
          dgrho = helfem::Matrix::Zero(1, wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++)
            dgrho(0,ip) = 2.0*(Pv.col(ip).array()*bf_rho.col(ip).array()).sum();
        } else {
          dgrho = helfem::Matrix();
        }

        if(do_tau) {
          const helfem::Matrix Pl = dPl0 ? gather_submatrix(*dPl0, bf_ind)
                                         : helfem::Matrix::Zero(P.rows(), P.cols());
          const helfem::Matrix Pvp = P*bf_rho;
          const helfem::Matrix Plv = Pl*bf;
          dtau = helfem::Matrix::Zero(1, wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            const double term1 = (Pvp.col(ip).array()*bf_rho.col(ip).array()).sum();
            const double term2 = (Plv.col(ip).array()*bf.col(ip).array()).sum()/(r(ip)*r(ip));
            dtau(0,ip) = 0.5*(term1 + tau_centrifugal(0,ip)*term2);
          }
        } else {
          dtau = helfem::Matrix();
        }
      }

      void DFTGridWorker::eval_response_fields(const std::vector<helfem::Matrix> & Pc0,
                                               helfem::Matrix & drho,
                                               helfem::Matrix & dgrho,
                                               helfem::Matrix & dtau) const {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        helfem::Matrix Prad = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pl;
        if (do_tau) Pl = helfem::Matrix::Zero(Nrad, Nrad);
        for(size_t islice=0; islice<Pc0.size(); islice++) {
          if(Pc0[islice].size() == 0) continue;
          Prad += Pc0[islice];
          if(do_tau && islice > 0)
            Pl += ((double)(islice*(islice+1))) * Pc0[islice];
        }
        eval_response_fields_rad(Prad, do_tau ? &Pl : nullptr, drho, dgrho, dtau);
      }

      void DFTGridWorker::check_response_fields_spin_rad(const helfem::Matrix & Pa,
                                                         const helfem::Matrix & Pb,
                                                         const helfem::Matrix * Pal,
                                                         const helfem::Matrix * Pbl,
                                                         const helfem::Matrix & dPa,
                                                         const helfem::Matrix & dPb,
                                                         const helfem::Matrix * dPal,
                                                         const helfem::Matrix * dPbl,
                                                         const helfem::Matrix & drho,
                                                         const helfem::Matrix & dgrho,
                                                         const helfem::Matrix & dtau) {
        // Spin-resolved counterpart of check_response_fields_rad.
        const double h = 1e-5;
        const Eigen::Index Nrad = Pa.rows();
        const helfem::Matrix Pap = Pa + h*dPa, Pam = Pa - h*dPa;
        const helfem::Matrix Pbp = Pb + h*dPb, Pbm = Pb - h*dPb;
        helfem::Matrix Palp, Palm, Pblp, Pblm;
        if(do_tau) {
          const helfem::Matrix Pal0 = Pal ? *Pal : helfem::Matrix::Zero(Nrad, Nrad);
          const helfem::Matrix Pbl0 = Pbl ? *Pbl : helfem::Matrix::Zero(Nrad, Nrad);
          const helfem::Matrix dPal0 = dPal ? *dPal : helfem::Matrix::Zero(Nrad, Nrad);
          const helfem::Matrix dPbl0 = dPbl ? *dPbl : helfem::Matrix::Zero(Nrad, Nrad);
          Palp = Pal0 + h*dPal0; Palm = Pal0 - h*dPal0;
          Pblp = Pbl0 + h*dPbl0; Pblm = Pbl0 - h*dPbl0;
        }
        update_density_rad(Pap, Pbp, do_tau ? &Palp : nullptr, do_tau ? &Pblp : nullptr);
        const helfem::Matrix rp(rho), gp(grho), tp(tau);
        update_density_rad(Pam, Pbm, do_tau ? &Palm : nullptr, do_tau ? &Pblm : nullptr);
        const helfem::Matrix rm(rho), gm(grho), tm(tau);
        auto rel = [](double a, double b) {
          return std::abs(a-b)/std::max(1e-10, std::abs(b));
        };
        double er=0, eg=0, et=0;
        for(Eigen::Index i=0;i<drho.cols();i++)
          for(Eigen::Index sp=0;sp<2;sp++) {
            er = std::max(er, rel(drho(sp,i), (rp(sp,i)-rm(sp,i))/(2*h)));
            if(do_grad)
              eg = std::max(eg, rel(dgrho(sp,i), (gp(sp,i)-gm(sp,i))/(2*h)));
            if(do_tau)
              et = std::max(et, rel(dtau(sp,i), (tp(sp,i)-tm(sp,i))/(2*h)));
          }
#ifdef _OPENMP
#pragma omp critical(helfem_check_dfields_spin)
#endif
        {
          static double wr=0, wg=0, wt=0;
          wr=std::max(wr,er); wg=std::max(wg,eg); wt=std::max(wt,et);
          fprintf(stderr, "DFIELDS-SPIN worst rel dev: drho %.3e  dgrho %.3e  "
                  "dtau %.3e\n", wr, wg, wt);
        }
      }

      void DFTGridWorker::check_response_fields_spin(const helfem::Cube & Pa,
                                                     const helfem::Cube & Pb,
                                                     const helfem::Cube & dPa,
                                                     const helfem::Cube & dPb,
                                                     const helfem::Matrix & drho,
                                                     const helfem::Matrix & dgrho,
                                                     const helfem::Matrix & dtau) {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        helfem::Matrix Parad = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pbrad = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix dPar = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix dPbr = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pal, Pbl, dPal, dPbl;
        if(do_tau) {
          Pal = helfem::Matrix::Zero(Nrad, Nrad);
          Pbl = helfem::Matrix::Zero(Nrad, Nrad);
          dPal = helfem::Matrix::Zero(Nrad, Nrad);
          dPbl = helfem::Matrix::Zero(Nrad, Nrad);
        }
        for(size_t l=0;l<Pa.size();l++) {
          if(Pa[l].size() > 0) {
            Parad += Pa[l];
            if(do_tau && l > 0) Pal += ((double)(l*(l+1))) * Pa[l];
          }
          if(l < dPa.size() && dPa[l].size() > 0) {
            dPar += dPa[l];
            if(do_tau && l > 0) dPal += ((double)(l*(l+1))) * dPa[l];
          }
        }
        for(size_t l=0;l<Pb.size();l++) {
          if(Pb[l].size() > 0) {
            Pbrad += Pb[l];
            if(do_tau && l > 0) Pbl += ((double)(l*(l+1))) * Pb[l];
          }
          if(l < dPb.size() && dPb[l].size() > 0) {
            dPbr += dPb[l];
            if(do_tau && l > 0) dPbl += ((double)(l*(l+1))) * dPb[l];
          }
        }
        check_response_fields_spin_rad(Parad, Pbrad,
                                       do_tau ? &Pal : nullptr,
                                       do_tau ? &Pbl : nullptr,
                                       dPar, dPbr,
                                       do_tau ? &dPal : nullptr,
                                       do_tau ? &dPbl : nullptr,
                                       drho, dgrho, dtau);
      }

      void DFTGridWorker::eval_response_fields_rad(const helfem::Matrix & dPa0,
                                                   const helfem::Matrix & dPb0,
                                                   const helfem::Matrix * dPal0,
                                                   const helfem::Matrix * dPbl0,
                                                   helfem::Matrix & drho,
                                                   helfem::Matrix & dgrho,
                                                   helfem::Matrix & dtau) const {
        const Eigen::Index N = wtot.size();
        const helfem::Matrix * src[2] = {&dPa0, &dPb0};
        const helfem::Matrix * srcl[2] = {dPal0, dPbl0};

        drho = helfem::Matrix::Zero(2, N);
        dgrho = do_grad ? helfem::Matrix::Zero(2, N) : helfem::Matrix();
        dtau  = do_tau  ? helfem::Matrix::Zero(2, N) : helfem::Matrix();

        for(int sp=0; sp<2; sp++) {
          const helfem::Matrix P = gather_submatrix(*src[sp], bf_ind);
          const helfem::Matrix Pv = P*bf;
          for(Eigen::Index ip=0;ip<N;ip++)
            drho(sp,ip) = (Pv.col(ip).array()*bf.col(ip).array()).sum();
          if(do_grad)
            for(Eigen::Index ip=0;ip<N;ip++)
              dgrho(sp,ip) = 2.0*(Pv.col(ip).array()*bf_rho.col(ip).array()).sum();
          if(do_tau) {
            const helfem::Matrix Pl = srcl[sp] ? gather_submatrix(*srcl[sp], bf_ind)
                                               : helfem::Matrix::Zero(P.rows(), P.cols());
            const helfem::Matrix Pvp = P*bf_rho;
            const helfem::Matrix Plv = Pl*bf;
            for(Eigen::Index ip=0;ip<N;ip++) {
              const double term1 = (Pvp.col(ip).array()*bf_rho.col(ip).array()).sum();
              const double term2 = (Plv.col(ip).array()*bf.col(ip).array()).sum()/(r(ip)*r(ip));
              dtau(sp,ip) = 0.5*(term1 + tau_centrifugal(sp,ip)*term2);
            }
          }
        }
      }

      void DFTGridWorker::eval_response_fields(const std::vector<helfem::Matrix> & Pac0,
                                               const std::vector<helfem::Matrix> & Pbc0,
                                               helfem::Matrix & drho,
                                               helfem::Matrix & dgrho,
                                               helfem::Matrix & dtau) const {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        helfem::Matrix Pa = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pb = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Pal, Pbl;
        if (do_tau) {
          Pal = helfem::Matrix::Zero(Nrad, Nrad);
          Pbl = helfem::Matrix::Zero(Nrad, Nrad);
        }
        for(size_t islice=0; islice<Pac0.size(); islice++) {
          if(Pac0[islice].size() == 0) continue;
          Pa += Pac0[islice];
          if(do_tau && islice > 0)
            Pal += ((double)(islice*(islice+1))) * Pac0[islice];
        }
        for(size_t islice=0; islice<Pbc0.size(); islice++) {
          if(Pbc0[islice].size() == 0) continue;
          Pb += Pbc0[islice];
          if(do_tau && islice > 0)
            Pbl += ((double)(islice*(islice+1))) * Pbc0[islice];
        }
        eval_response_fields_rad(Pa, Pb, do_tau ? &Pal : nullptr, do_tau ? &Pbl : nullptr, drho, dgrho, dtau);
      }

      helfem::Matrix DFTGridWorker::eval_density(const std::vector<helfem::Matrix> & Pac0, const std::vector<helfem::Matrix> & Pbc0) const {
        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();

        helfem::Matrix Pa = helfem::Matrix::Zero(nbf, nbf);
        for(size_t islice=0; islice<Pac0.size(); islice++) {
          if(Pac0[islice].size() == 0) continue;
          for(size_t i=0;i<bf_ind.size();i++)
            for(size_t j=0;j<bf_ind.size();j++)
              Pa(i,j) += Pac0[islice](bf_ind[i], bf_ind[j]);
        }
        helfem::Matrix Pb = helfem::Matrix::Zero(nbf, nbf);
        for(size_t islice=0; islice<Pbc0.size(); islice++) {
          if(Pbc0[islice].size() == 0) continue;
          for(size_t i=0;i<bf_ind.size();i++)
            for(size_t j=0;j<bf_ind.size();j++)
              Pb(i,j) += Pbc0[islice](bf_ind[i], bf_ind[j]);
        }

        helfem::Matrix Pavloc = Pa*bf;
        helfem::Matrix Pbvloc = Pb*bf;
        helfem::Matrix drho = helfem::Matrix::Zero(2, wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++) {
          drho(0,ip) = (Pavloc.col(ip).array()*bf.col(ip).array()).sum();
          drho(1,ip) = (Pbvloc.col(ip).array()*bf.col(ip).array()).sum();
        }
        return drho;
      }

      void DFTGridWorker::eval_Fxc_rad(helfem::Matrix & H0, helfem::Matrix * Hl0) const {
        if(polarized) {
          throw std::runtime_error("Refusing to compute restricted Fock matrix with unrestricted density.\n");
        }

        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();

        // Work matrix
        helfem::Matrix H = helfem::Matrix::Zero(nbf,nbf);

        // l-dependent term (only nonzero for tau-mGGA)
        helfem::Matrix Hl;
        if(do_mgga_t && Hl0)
          Hl = helfem::Matrix::Zero(nbf,nbf);

        {
          // LDA potential
          helfem::Vector vrho = vxc.row(0).transpose();
          // Multiply weights into potential
          vrho = vrho.array() * wtot.array();
          // Increment matrix
          increment_lda<double>(H,vrho,bf);
        }
        if(!H.allFinite())
          fprintf(stderr,"NaN in Hamiltonian after LDA!\n");

        if(do_gga) {
          // vgrad is the vector coefficient of the basis-function
          // gradient pair, built from vsigma (ground state) or from the
          // kernel chain rule (response).
          helfem::Matrix gr = vgrad.row(0).transpose();
          gr.col(0).array() *= wtot.array();
          // If we also have laplacian dependence, we get an extra term
          if(do_mgga_l) {
            gr.col(0).array() += 2.0*vlapl.row(0).transpose().array()*r.array()*(wrad.array()*4.0*M_PI);
          }
          // Increment matrix
          helfem::dftgrid_common::increment_gga_split(H,gr,bf,helfem::Matrix(),{&bf_rho},{});
          if(!H.allFinite())
            fprintf(stderr,"NaN in Hamiltonian after GGA!\n");
        }

        if(do_mgga_t || do_mgga_l) {
          helfem::Vector vtl = helfem::Vector::Zero(wtot.size());
          if(do_mgga_t)
            vtl += 0.5*vtau.row(0).transpose();
          if(do_mgga_l)
            vtl += 2.0*vlapl.row(0).transpose();
          vtl = vtl.array() * wtot.array();
          // Base term
          increment_lda<double>(H,vtl,bf_rho);

          if(do_mgga_t && Hl0) {
            // l(l+1) term: r^-2 cancels out the factor in the total weight
            vtl = vtau.row(0).transpose().array() * (0.5*wrad.array()*4.0*M_PI)
              * tau_centrifugal.row(0).transpose().array();
            increment_lda<double>(Hl,vtl,bf);
          }
          if(do_mgga_l) {
            // Laplacian term
            vtl = vlapl.row(0).transpose().array() * wtot.array();
            increment_mgga_lapl<double>(H,vtl,bf,bf_rho2);
          }
          if(!H.allFinite())
            fprintf(stderr,"NaN in Hamiltonian after mGGA!\n");
        }

        scatter_submatrix_add(H0, H, bf_ind);
        if(do_mgga_t && Hl0)
          scatter_submatrix_add(*Hl0, Hl, bf_ind);
      }

      void DFTGridWorker::eval_Fxc(std::vector<helfem::Matrix> & Ho) const {
        if(Ho.empty()) return;
        const Eigen::Index Nrad = Ho[0].rows();
        helfem::Matrix H0 = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Hl;
        if(do_mgga_t) Hl = helfem::Matrix::Zero(Nrad, Nrad);
        eval_Fxc_rad(H0, do_mgga_t ? &Hl : nullptr);
        for(size_t islice=0; islice<Ho.size(); islice++) {
          Ho[islice] += H0;
          if(do_mgga_t && islice > 0)
            Ho[islice] += ((double)(islice*(islice+1))) * Hl;
        }
      }

      void DFTGridWorker::eval_Fxc_rad(helfem::Matrix & Ha0, helfem::Matrix & Hb0,
                                       helfem::Matrix * Hal0, helfem::Matrix * Hbl0,
                                       bool beta) const {
        if(!polarized) {
          throw std::runtime_error("Refusing to compute unrestricted Fock matrix with restricted density.\n");
        }

        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();

        helfem::Matrix Ha = helfem::Matrix::Zero(nbf,nbf);
        helfem::Matrix Hb;
        if(beta)
          Hb = helfem::Matrix::Zero(nbf,nbf);

        helfem::Matrix Hal, Hbl;
        if(do_mgga_t && Hal0)
          Hal = helfem::Matrix::Zero(nbf,nbf);
        if(beta && do_mgga_t && Hbl0)
          Hbl = helfem::Matrix::Zero(nbf,nbf);

        {
          // LDA potential
          helfem::Vector vrhoa = vxc.row(0).transpose();
          // Multiply weights into potential
          vrhoa = vrhoa.array() * wtot.array();
          // Increment matrix
          increment_lda<double>(Ha,vrhoa,bf);

          if(beta) {
            helfem::Vector vrhob = vxc.row(1).transpose();
            vrhob = vrhob.array() * wtot.array();
            increment_lda<double>(Hb,vrhob,bf);
          }
        }
        if(!Ha.allFinite() || (beta && !Hb.allFinite()))
          fprintf(stderr,"NaN in Hamiltonian after LDA!\n");

        if(do_gga) {
          helfem::Matrix gr_a(wtot.size(),1);
          gr_a.col(0) = (wtot.array()*vgrad.row(0).transpose().array()).matrix();
          // If we also have laplacian dependence, we get an extra term
          if(do_mgga_l) {
            gr_a.col(0).array() += 2.0*vlapl.row(0).transpose().array()*r.array()*(wrad.array()*4.0*M_PI);
          }
          // Increment matrix
          helfem::dftgrid_common::increment_gga_split(Ha,gr_a,bf,helfem::Matrix(),{&bf_rho},{});

          if(beta) {
            helfem::Matrix gr_b(wtot.size(),1);
            gr_b.col(0) = (wtot.array()*vgrad.row(1).transpose().array()).matrix();
            if(do_mgga_l) {
              gr_b.col(0).array() += 2.0*vlapl.row(1).transpose().array()*r.array()*(wrad.array()*4.0*M_PI);
            }
            helfem::dftgrid_common::increment_gga_split(Hb,gr_b,bf,helfem::Matrix(),{&bf_rho},{});
          }
          if(!Ha.allFinite() || (beta && !Hb.allFinite()))
            fprintf(stderr,"NaN in Hamiltonian after GGA!\n");
        }

        if(do_mgga_t || do_mgga_l) {
          helfem::Vector vtl_a = helfem::Vector::Zero(wtot.size());
          if(do_mgga_t)
            vtl_a += 0.5*vtau.row(0).transpose();
          if(do_mgga_l)
            vtl_a += 2.0*vlapl.row(0).transpose();
          vtl_a = vtl_a.array() * wtot.array();

          // Base term
          increment_lda<double>(Ha,vtl_a,bf_rho);

          if(do_mgga_t && Hal0) {
            // l(l+1) term: r^-2 cancels out the factor in the total weight
            vtl_a = vtau.row(0).transpose().array() * (0.5*wrad.array()*4.0*M_PI)
              * tau_centrifugal.row(0).transpose().array();
            increment_lda<double>(Hal,vtl_a,bf);
          }
          if(do_mgga_l) {
            vtl_a = vlapl.row(0).transpose().array() * wtot.array();
            increment_mgga_lapl<double>(Ha,vtl_a,bf,bf_rho2);
          }
          if(beta) {
            helfem::Vector vtl_b = helfem::Vector::Zero(wtot.size());
            if(do_mgga_t)
              vtl_b += 0.5*vtau.row(1).transpose();
            if(do_mgga_l)
              vtl_b += 2.0*vlapl.row(1).transpose();
            vtl_b = vtl_b.array() * wtot.array();

            // Base term
            increment_lda<double>(Hb,vtl_b,bf_rho);

            if(do_mgga_t && Hbl0) {
              // l(l+1) term: r^-2 cancels out the factor in the total weight
              vtl_b = vtau.row(1).transpose().array() * (0.5*wrad.array()*4.0*M_PI)
              * tau_centrifugal.row(1).transpose().array();
              increment_lda<double>(Hbl,vtl_b,bf);
            }
            if(do_mgga_l) {
              vtl_b = vlapl.row(1).transpose().array() * wtot.array();
              increment_mgga_lapl<double>(Hb,vtl_b,bf,bf_rho2);
            }
          }
          if(!Ha.allFinite() || (beta && !Hb.allFinite()))
            fprintf(stderr,"NaN in Hamiltonian after mGGA!\n");
        }

        scatter_submatrix_add(Ha0, Ha, bf_ind);
        if(do_mgga_t && Hal0)
          scatter_submatrix_add(*Hal0, Hal, bf_ind);
        if(beta) {
          scatter_submatrix_add(Hb0, Hb, bf_ind);
          if(do_mgga_t && Hbl0)
            scatter_submatrix_add(*Hbl0, Hbl, bf_ind);
        }
      }

      void DFTGridWorker::eval_Fxc(std::vector<helfem::Matrix> & Hao, std::vector<helfem::Matrix> & Hbo, bool beta) const {
        if(Hao.empty()) return;
        const Eigen::Index Nrad = Hao[0].rows();
        helfem::Matrix Ha0 = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Hb0;
        if(beta) Hb0 = helfem::Matrix::Zero(Nrad, Nrad);
        helfem::Matrix Hal, Hbl;
        if(do_mgga_t) {
          Hal = helfem::Matrix::Zero(Nrad, Nrad);
          if(beta) Hbl = helfem::Matrix::Zero(Nrad, Nrad);
        }
        eval_Fxc_rad(Ha0, Hb0, do_mgga_t ? &Hal : nullptr, (beta && do_mgga_t) ? &Hbl : nullptr, beta);
        for(size_t islice=0; islice<Hao.size(); islice++) {
          Hao[islice] += Ha0;
          if(do_mgga_t && islice > 0)
            Hao[islice] += ((double)(islice*(islice+1))) * Hal;
        }
        if(beta) {
          for(size_t islice=0; islice<Hbo.size(); islice++) {
            Hbo[islice] += Hb0;
            if(do_mgga_t && islice > 0)
              Hbo[islice] += ((double)(islice*(islice+1))) * Hbl;
          }
        }
      }

      // check_grad_tau_lapl, grad_tau_lapl, set_grad_tau_lapl:
      // inherited from DFTGridWorkerBase.

      void DFTGridWorker::compute_bf(size_t iel) {
        // Update function list (basis returns vector<Eigen::Index>)
        bf_ind = basp->bf_list(iel);

        // Get radii
        r = basp->r(iel);
        // Get radial weights
        wrad = basp->wrad(iel);

        // Update total weights
        wtot = 4.0*M_PI * wrad.array() * r.array().square();

        // Compute basis function values (transpose to Nbf x Npts)
        bf = basp->eval_bf(iel).transpose();

        if(do_grad) {
          bf_rho = basp->eval_df(iel).transpose();
        }

        if(do_lapl) {
          bf_rho2 = basp->eval_lf(iel).transpose();
        }
      }

      DFTGrid::DFTGrid() : basp(nullptr) {
      }

      DFTGrid::DFTGrid(const helfem::sadatom::basis::TwoDBasis * basp_) : basp(basp_) {
        ensure_workers();
      }

      DFTGrid::~DFTGrid() {
      }

      void DFTGrid::ensure_workers() const {
        if(!basp) return;
#ifdef _OPENMP
        if(omp_in_parallel()) return;
        const size_t nthr = (size_t) std::max(1, omp_get_max_threads());
#else
        const size_t nthr = 1;
#endif
        if(workers_.size() < nthr) {
          workers_.clear();
          workers_.reserve(nthr);
          for(size_t t=0; t<nthr; t++)
            workers_.emplace_back(basp);
        }
      }

      void DFTGrid::prime_quadrature_cache(int x_func, int c_func) const {
        ensure_workers();
        // A throwaway worker is the cheapest way to ask the functionals
        // which orders they need; it allocates nothing beyond the flags.
        DFTGridWorker probe(basp);
        probe.check_grad_tau_lapl(x_func, c_func);
        basp->fill_quadrature_cache(probe.needs_grad(), probe.needs_lapl());
      }

      static void sum_cube_radial(const helfem::Cube & P, Eigen::Index Nrad,
                                  bool need_l,
                                  helfem::Matrix & Prad, helfem::Matrix & Pl) {
        Prad = helfem::Matrix::Zero(Nrad, Nrad);
        if(need_l) Pl = helfem::Matrix::Zero(Nrad, Nrad);
        for(size_t is=0; is<P.size(); is++) {
          if(P[is].size() == 0) continue;
          Prad += P[is];
          if(need_l && is > 0)
            Pl += ((double)(is*(is+1))) * P[is];
        }
      }

      void DFTGrid::eval_Fxc_rad(int x_func, const helfem::Vector & x_pars,
                                 int c_func, const helfem::Vector & c_pars,
                                 const helfem::Matrix & Prad,
                                 const helfem::Matrix * Pl,
                                 helfem::Matrix & H0, helfem::Matrix * Hl,
                                 double & Exc, double & Nel, double thr) {
        const Eigen::Index Nrad = Prad.rows();
        H0 = helfem::Matrix::Zero(Nrad, Nrad);
        if(Hl) *Hl = helfem::Matrix::Zero(Nrad, Nrad);

        double exc=0.0;
        double nel=0.0;

        const size_t Nel_rad = basp->rad_Nel();
#ifdef _OPENMP
        const bool nested = omp_in_parallel();
#else
        const bool nested = false;
#endif
        if(nested) {
          // Called from an outer OpenMP parallel region (e.g., batched Fock
          // build): use a thread-local worker instead of shared workers_ to
          // avoid aliasing workers_[0] across outer threads.
          DFTGridWorker grid(basp);
          grid.check_grad_tau_lapl(x_func, c_func);
          for(size_t iel=0; iel<Nel_rad; iel++) {
            grid.compute_bf(iel);
            grid.update_density_rad(Prad, Pl);
            nel += grid.compute_Nel();

            grid.init_xc();
            if(x_func>0)
              grid.compute_xc(x_func,x_pars,thr);
            if(c_func>0)
              grid.compute_xc(c_func,c_pars,thr);

            grid.build_vgrad();
            exc += grid.eval_Exc();
            grid.eval_Fxc_rad(H0, Hl);
          }
          Exc = exc;
          Nel = nel;
          return;
        }

        prime_quadrature_cache(x_func,c_func);
#ifdef _OPENMP
        const size_t nthr = (size_t) std::max(1, omp_get_max_threads());
#else
        const size_t nthr = 1;
#endif
        std::vector<double> exc_part(nthr, 0.0), nel_part(nthr, 0.0);
        std::vector<helfem::Matrix> H_part(nthr, helfem::Matrix::Zero(Nrad, Nrad));
        std::vector<helfem::Matrix> Hl_part;
        if(Hl) Hl_part.assign(nthr, helfem::Matrix::Zero(Nrad, Nrad));

#ifdef _OPENMP
#pragma omp parallel num_threads((int)nthr)
#endif
        {
#ifdef _OPENMP
          const size_t tid = (size_t) omp_get_thread_num();
#else
          const size_t tid = 0;
#endif
          DFTGridWorker & grid = workers_[tid];
          grid.check_grad_tau_lapl(x_func,c_func);

          double exc_loc = 0.0;
          double nel_loc = 0.0;
          helfem::Matrix & H_loc = H_part[tid];
          helfem::Matrix * Hl_loc = Hl ? &Hl_part[tid] : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
          for(size_t iel=0; iel<Nel_rad; iel++) {
            grid.compute_bf(iel);
            grid.update_density_rad(Prad, Pl);
            nel_loc += grid.compute_Nel();

            grid.init_xc();
            if(x_func>0)
              grid.compute_xc(x_func,x_pars,thr);
            if(c_func>0)
              grid.compute_xc(c_func,c_pars,thr);

            grid.build_vgrad();
            exc_loc += grid.eval_Exc();
            grid.eval_Fxc_rad(H_loc, Hl_loc);
          }

          exc_part[tid] = exc_loc;
          nel_part[tid] = nel_loc;
        }

        // Deterministic thread-id-ordered reduction for bit reproducibility.
        for(size_t t=0; t<nthr; t++) {
          exc += exc_part[t];
          nel += nel_part[t];
          H0 += H_part[t];
          if(Hl) *Hl += Hl_part[t];
        }

        Exc=exc;
        Nel=nel;
      }

      void DFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Cube & P, helfem::Cube & H, double & Exc, double & Nel, double thr) {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        const bool need_tau = (x_func > 0 && tau_needed(x_func)) || (c_func > 0 && tau_needed(c_func));
        helfem::Matrix Prad, Pl;
        sum_cube_radial(P, Nrad, need_tau, Prad, Pl);

        helfem::Matrix H0, Hl;
        eval_Fxc_rad(x_func, x_pars, c_func, c_pars, Prad, need_tau ? &Pl : nullptr,
                     H0, need_tau ? &Hl : nullptr, Exc, Nel, thr);

        H.resize(P.size());
        for(size_t is=0; is<P.size(); is++) {
          H[is] = H0;
          if(need_tau && is > 0)
            H[is] += ((double)(is*(is+1))) * Hl;
        }
      }

      void DFTGrid::eval_Fxc_rad(int x_func, const helfem::Vector & x_pars,
                                 int c_func, const helfem::Vector & c_pars,
                                 const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                                 const helfem::Matrix * Pal, const helfem::Matrix * Pbl,
                                 helfem::Matrix & Ha0, helfem::Matrix & Hb0,
                                 helfem::Matrix * Hal, helfem::Matrix * Hbl,
                                 double & Exc, double & Nel, bool beta, double thr) {
        const Eigen::Index Nrad_a = Pa.rows();
        const Eigen::Index Nrad_b = Pb.rows();
        Ha0 = helfem::Matrix::Zero(Nrad_a, Nrad_a);
        Hb0 = helfem::Matrix::Zero(Nrad_b, Nrad_b);
        if(Hal) *Hal = helfem::Matrix::Zero(Nrad_a, Nrad_a);
        if(Hbl) *Hbl = helfem::Matrix::Zero(Nrad_b, Nrad_b);

        double exc=0.0;
        double nel=0.0;

        const size_t Nel_rad = basp->rad_Nel();
#ifdef _OPENMP
        const bool nested = omp_in_parallel();
#else
        const bool nested = false;
#endif
        if(nested) {
          DFTGridWorker grid(basp);
          grid.check_grad_tau_lapl(x_func, c_func);
          for(size_t iel=0; iel<Nel_rad; iel++) {
            grid.compute_bf(iel);
            grid.update_density_rad(Pa, Pb, Pal, Pbl);
            nel += grid.compute_Nel();

            grid.init_xc();
            if(x_func>0)
              grid.compute_xc(x_func,x_pars,thr);
            if(c_func>0)
              grid.compute_xc(c_func,c_pars,thr);

            grid.build_vgrad();
            exc += grid.eval_Exc();
            grid.eval_Fxc_rad(Ha0, Hb0, Hal, (beta && Hbl) ? Hbl : nullptr, beta);
          }
          Exc = exc;
          Nel = nel;
          return;
        }

        prime_quadrature_cache(x_func,c_func);
#ifdef _OPENMP
        const size_t nthr = (size_t) std::max(1, omp_get_max_threads());
#else
        const size_t nthr = 1;
#endif
        std::vector<double> exc_part(nthr, 0.0), nel_part(nthr, 0.0);
        std::vector<helfem::Matrix> Ha_part(nthr, helfem::Matrix::Zero(Nrad_a, Nrad_a));
        std::vector<helfem::Matrix> Hb_part;
        if(beta) Hb_part.assign(nthr, helfem::Matrix::Zero(Nrad_b, Nrad_b));
        std::vector<helfem::Matrix> Hal_part, Hbl_part;
        if(Hal) Hal_part.assign(nthr, helfem::Matrix::Zero(Nrad_a, Nrad_a));
        if(beta && Hbl) Hbl_part.assign(nthr, helfem::Matrix::Zero(Nrad_b, Nrad_b));

#ifdef _OPENMP
#pragma omp parallel num_threads((int)nthr)
#endif
        {
#ifdef _OPENMP
          const size_t tid = (size_t) omp_get_thread_num();
#else
          const size_t tid = 0;
#endif
          DFTGridWorker & grid = workers_[tid];
          grid.check_grad_tau_lapl(x_func,c_func);

          double exc_loc = 0.0;
          double nel_loc = 0.0;
          helfem::Matrix & Ha_loc = Ha_part[tid];
          helfem::Matrix Hb_dummy;
          helfem::Matrix & Hb_loc = beta ? Hb_part[tid] : Hb_dummy;
          helfem::Matrix * Hal_loc = Hal ? &Hal_part[tid] : nullptr;
          helfem::Matrix * Hbl_loc = (beta && Hbl) ? &Hbl_part[tid] : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
          for(size_t iel=0; iel<Nel_rad; iel++) {
            grid.compute_bf(iel);
            grid.update_density_rad(Pa, Pb, Pal, Pbl);
            nel_loc += grid.compute_Nel();

            grid.init_xc();
            if(x_func>0)
              grid.compute_xc(x_func,x_pars,thr);
            if(c_func>0)
              grid.compute_xc(c_func,c_pars,thr);

            grid.build_vgrad();
            exc_loc += grid.eval_Exc();
            grid.eval_Fxc_rad(Ha_loc, Hb_loc, Hal_loc, Hbl_loc, beta);
          }

          exc_part[tid] = exc_loc;
          nel_part[tid] = nel_loc;
        }

        for(size_t t=0; t<nthr; t++) {
          exc += exc_part[t];
          nel += nel_part[t];
          Ha0 += Ha_part[t];
          if(Hal) *Hal += Hal_part[t];
          if(beta) {
            Hb0 += Hb_part[t];
            if(Hbl) *Hbl += Hbl_part[t];
          }
        }

        Exc=exc;
        Nel=nel;
      }

      void DFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Cube & Pa, const helfem::Cube & Pb, helfem::Cube & Ha, helfem::Cube & Hb, double & Exc, double & Nel, bool beta, double thr) {
        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        const bool need_tau = (x_func > 0 && tau_needed(x_func)) || (c_func > 0 && tau_needed(c_func));
        helfem::Matrix Parad, Pbrad, Pal, Pbl;
        sum_cube_radial(Pa, Nrad, need_tau, Parad, Pal);
        sum_cube_radial(Pb, Nrad, need_tau, Pbrad, Pbl);

        helfem::Matrix Ha0, Hb0, Hal, Hbl;
        eval_Fxc_rad(x_func, x_pars, c_func, c_pars, Parad, Pbrad,
                     need_tau ? &Pal : nullptr, need_tau ? &Pbl : nullptr,
                     Ha0, Hb0, need_tau ? &Hal : nullptr,
                     (beta && need_tau) ? &Hbl : nullptr, Exc, Nel, beta, thr);

        Ha.resize(Pa.size());
        for(size_t is=0; is<Pa.size(); is++) {
          Ha[is] = Ha0;
          if(need_tau && is > 0)
            Ha[is] += ((double)(is*(is+1))) * Hal;
        }
        if(beta) {
          Hb.resize(Pb.size());
          for(size_t is=0; is<Pb.size(); is++) {
            Hb[is] = Hb0;
            if(need_tau && is > 0)
              Hb[is] += ((double)(is*(is+1))) * Hbl;
          }
        } else {
          Hb.assign(Pb.size(), helfem::Matrix::Zero(Nrad, Nrad));
        }
      }

      void DFTGrid::eval_Fxc_response_rad(int x_func, const helfem::Vector & x_pars,
                                          int c_func, const helfem::Vector & c_pars,
                                          const helfem::Matrix & Prad,
                                          const helfem::Matrix * Pl,
                                          const std::vector<helfem::Matrix> & dPrad,
                                          const std::vector<helfem::Matrix> * dPl,
                                          std::vector<helfem::Matrix> & dH0,
                                          std::vector<helfem::Matrix> * dHl,
                                          double thr) {
        const Eigen::Index Nrad = Prad.rows();
        const size_t nt = dPrad.size();
        dH0.assign(nt, helfem::Matrix::Zero(Nrad, Nrad));
        if(dHl) dHl->assign(nt, helfem::Matrix::Zero(Nrad, Nrad));
        if(nt == 0) return;

        const bool check_dfields = (getenv("HELFEM_CHECK_DFIELDS") != nullptr);
        const size_t Nel_rad = basp->rad_Nel();
#ifdef _OPENMP
        const bool nested = omp_in_parallel();
#else
        const bool nested = false;
#endif
        if(nested) {
          DFTGridWorker grid(basp);
          grid.check_grad_tau_lapl(x_func, c_func);
          for(size_t iel=0; iel<Nel_rad; iel++) {
            grid.compute_bf(iel);
            grid.update_density_rad(Prad, Pl);
            grid.init_xc();
            if(x_func>0) grid.compute_xc(x_func, x_pars, thr);
            if(c_func>0) grid.compute_xc(c_func, c_pars, thr);
            grid.init_fxc();
            if(x_func>0) grid.compute_fxc(x_func, x_pars, thr);
            if(c_func>0) grid.compute_fxc(c_func, c_pars, thr);

            for(size_t ip=0; ip<nt; ip++) {
              helfem::Matrix drho, dgrho, dtau;
              grid.eval_response_fields_rad(dPrad[ip], dPl ? &(*dPl)[ip] : nullptr,
                                            drho, dgrho, dtau);
              if(check_dfields) {
                grid.check_response_fields_rad(Prad, Pl, dPrad[ip],
                                               dPl ? &(*dPl)[ip] : nullptr,
                                               drho, dgrho, dtau);
                grid.update_density_rad(Prad, Pl);
              }
              grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau);
              grid.eval_Fxc_rad(dH0[ip], dHl ? &(*dHl)[ip] : nullptr);
            }
          }
        } else {
          prime_quadrature_cache(x_func, c_func);
#ifdef _OPENMP
          const size_t nthr = (size_t) std::max(1, omp_get_max_threads());
#else
          const size_t nthr = 1;
#endif

          if(nt == 1) {
            std::vector<helfem::Matrix> H_part(nthr, helfem::Matrix::Zero(Nrad, Nrad));
            std::vector<helfem::Matrix> Hl_part;
            if(dHl) Hl_part.assign(nthr, helfem::Matrix::Zero(Nrad, Nrad));

#ifdef _OPENMP
#pragma omp parallel num_threads((int)nthr)
#endif
            {
#ifdef _OPENMP
              const size_t tid = (size_t) omp_get_thread_num();
#else
              const size_t tid = 0;
#endif
              DFTGridWorker & grid = workers_[tid];
              grid.check_grad_tau_lapl(x_func, c_func);

              helfem::Matrix & H_loc = H_part[tid];
              helfem::Matrix * Hl_loc = dHl ? &Hl_part[tid] : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
              for(size_t iel=0; iel<Nel_rad; iel++) {
                grid.compute_bf(iel);
                grid.update_density_rad(Prad, Pl);
                grid.init_xc();
                if(x_func>0) grid.compute_xc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_xc(c_func, c_pars, thr);
                grid.init_fxc();
                if(x_func>0) grid.compute_fxc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_fxc(c_func, c_pars, thr);

                helfem::Matrix drho, dgrho, dtau;
                grid.eval_response_fields_rad(dPrad[0], dPl ? &(*dPl)[0] : nullptr,
                                              drho, dgrho, dtau);
                if(check_dfields) {
                  grid.check_response_fields_rad(Prad, Pl, dPrad[0],
                                                 dPl ? &(*dPl)[0] : nullptr,
                                                 drho, dgrho, dtau);
                  grid.update_density_rad(Prad, Pl);
                }
                grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau);
                grid.eval_Fxc_rad(H_loc, Hl_loc);
              }
            }
            for(size_t t=0; t<nthr; t++) {
              dH0[0] += H_part[t];
              if(dHl) (*dHl)[0] += Hl_part[t];
            }
          } else {
            // Batched nt > 1: Stage 1 precomputes the reference density, vxc and
            // fxc kernel once per element in parallel; Stage 2 parallelizes
            // lock-free over the nt independent perturbations (each summing
            // elements in deterministic ascending order).
            std::vector<DFTGridWorker> el_state(Nel_rad);
#ifdef _OPENMP
#pragma omp parallel num_threads((int)nthr)
#endif
            {
#ifdef _OPENMP
              const size_t tid = (size_t) omp_get_thread_num();
#else
              const size_t tid = 0;
#endif
              DFTGridWorker & grid = workers_[tid];
              grid.check_grad_tau_lapl(x_func, c_func);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
              for(size_t iel=0; iel<Nel_rad; iel++) {
                grid.compute_bf(iel);
                grid.update_density_rad(Prad, Pl);
                grid.init_xc();
                if(x_func>0) grid.compute_xc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_xc(c_func, c_pars, thr);
                grid.init_fxc();
                if(x_func>0) grid.compute_fxc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_fxc(c_func, c_pars, thr);
                el_state[iel] = grid;
                el_state[iel].clear_functional_cache();
              }
            }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(size_t ip=0; ip<nt; ip++) {
              for(size_t iel=0; iel<Nel_rad; iel++) {
                DFTGridWorker w = el_state[iel];
                helfem::Matrix drho, dgrho, dtau;
                w.eval_response_fields_rad(dPrad[ip], dPl ? &(*dPl)[ip] : nullptr,
                                           drho, dgrho, dtau);
                if(check_dfields) {
                  w.check_response_fields_rad(Prad, Pl, dPrad[ip],
                                              dPl ? &(*dPl)[ip] : nullptr,
                                              drho, dgrho, dtau);
                  w.update_density_rad(Prad, Pl);
                }
                w.set_response_potential(drho, w.get_grho(), dgrho, dtau);
                w.eval_Fxc_rad(dH0[ip], dHl ? &(*dHl)[ip] : nullptr);
              }
            }
          }
        }

        if(getenv("HELFEM_CHECK_DFOCK")) {
          const double h = 1e-5;
          double worst = 0.0, scale = 0.0;
          const bool need_l = (dHl != nullptr);
          const helfem::Matrix Pl_zero = need_l ? helfem::Matrix::Zero(Nrad, Nrad) : helfem::Matrix();
          for(size_t ip=0; ip<nt; ip++) {
            const helfem::Matrix Pp = Prad + h*dPrad[ip];
            const helfem::Matrix Pm = Prad - h*dPrad[ip];
            helfem::Matrix Plp, Plm;
            if(need_l) {
              const helfem::Matrix & Pl0 = Pl ? *Pl : Pl_zero;
              const helfem::Matrix & dPl0 = dPl ? (*dPl)[ip] : Pl_zero;
              Plp = Pl0 + h*dPl0;
              Plm = Pl0 - h*dPl0;
            }
            helfem::Matrix Hp0, Hm0, Hpl, Hml;
            double e = 0.0, n = 0.0;
            eval_Fxc_rad(x_func, x_pars, c_func, c_pars, Pp,
                         need_l ? &Plp : nullptr, Hp0,
                         need_l ? &Hpl : nullptr, e, n, thr);
            eval_Fxc_rad(x_func, x_pars, c_func, c_pars, Pm,
                         need_l ? &Plm : nullptr, Hm0,
                         need_l ? &Hml : nullptr, e, n, thr);
            const helfem::Matrix fd0 = (Hp0 - Hm0)/(2*h);
            worst = std::max(worst, (dH0[ip] - fd0).cwiseAbs().maxCoeff());
            scale = std::max(scale, fd0.cwiseAbs().maxCoeff());
            if(need_l) {
              const helfem::Matrix fdl = (Hpl - Hml)/(2*h);
              worst = std::max(worst, ((*dHl)[ip] - fdl).cwiseAbs().maxCoeff());
              scale = std::max(scale, fdl.cwiseAbs().maxCoeff());
            }
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst/std::max(1e-30, scale));
        }
      }

      void DFTGrid::eval_Fxc_response_rad(int x_func, const helfem::Vector & x_pars,
                                          int c_func, const helfem::Vector & c_pars,
                                          const helfem::Matrix & Pa,
                                          const helfem::Matrix & Pb,
                                          const helfem::Matrix * Pal,
                                          const helfem::Matrix * Pbl,
                                          const std::vector<helfem::Matrix> & dPa,
                                          const std::vector<helfem::Matrix> & dPb,
                                          const std::vector<helfem::Matrix> * dPal,
                                          const std::vector<helfem::Matrix> * dPbl,
                                          std::vector<helfem::Matrix> & dHa0,
                                          std::vector<helfem::Matrix> & dHb0,
                                          std::vector<helfem::Matrix> * dHal,
                                          std::vector<helfem::Matrix> * dHbl,
                                          double thr) {
        if(dPa.size() != dPb.size())
          throw std::logic_error("Different numbers of alpha and beta perturbations.\n");
        const Eigen::Index Nrad = Pa.rows();
        const size_t nt = dPa.size();
        dHa0.assign(nt, helfem::Matrix::Zero(Nrad, Nrad));
        dHb0.assign(nt, helfem::Matrix::Zero(Nrad, Nrad));
        if(dHal) dHal->assign(nt, helfem::Matrix::Zero(Nrad, Nrad));
        if(dHbl) dHbl->assign(nt, helfem::Matrix::Zero(Nrad, Nrad));
        if(nt == 0) return;

        const bool check_dfields = (getenv("HELFEM_CHECK_DFIELDS") != nullptr);
        const size_t Nel_rad = basp->rad_Nel();
#ifdef _OPENMP
        const bool nested = omp_in_parallel();
#else
        const bool nested = false;
#endif
        if(nested) {
          DFTGridWorker grid(basp);
          grid.check_grad_tau_lapl(x_func, c_func);
          for(size_t iel=0; iel<Nel_rad; iel++) {
            grid.compute_bf(iel);
            grid.update_density_rad(Pa, Pb, Pal, Pbl);
            grid.init_xc();
            if(x_func>0) grid.compute_xc(x_func, x_pars, thr);
            if(c_func>0) grid.compute_xc(c_func, c_pars, thr);
            grid.init_fxc();
            if(x_func>0) grid.compute_fxc(x_func, x_pars, thr);
            if(c_func>0) grid.compute_fxc(c_func, c_pars, thr);

            for(size_t ip=0; ip<nt; ip++) {
              helfem::Matrix drho, dgrho, dtau;
              grid.eval_response_fields_rad(dPa[ip], dPb[ip],
                                            dPal ? &(*dPal)[ip] : nullptr,
                                            dPbl ? &(*dPbl)[ip] : nullptr,
                                            drho, dgrho, dtau);
              if(check_dfields) {
                grid.check_response_fields_spin_rad(Pa, Pb, Pal, Pbl,
                                                    dPa[ip], dPb[ip],
                                                    dPal ? &(*dPal)[ip] : nullptr,
                                                    dPbl ? &(*dPbl)[ip] : nullptr,
                                                    drho, dgrho, dtau);
                grid.update_density_rad(Pa, Pb, Pal, Pbl);
              }
              grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau);
              grid.eval_Fxc_rad(dHa0[ip], dHb0[ip],
                                dHal ? &(*dHal)[ip] : nullptr,
                                dHbl ? &(*dHbl)[ip] : nullptr, true);
            }
          }
        } else {
          prime_quadrature_cache(x_func, c_func);
#ifdef _OPENMP
          const size_t nthr = (size_t) std::max(1, omp_get_max_threads());
#else
          const size_t nthr = 1;
#endif

          if(nt == 1) {
            std::vector<helfem::Matrix> Ha_part(nthr, helfem::Matrix::Zero(Nrad, Nrad));
            std::vector<helfem::Matrix> Hb_part(nthr, helfem::Matrix::Zero(Nrad, Nrad));
            std::vector<helfem::Matrix> Hal_part, Hbl_part;
            if(dHal) Hal_part.assign(nthr, helfem::Matrix::Zero(Nrad, Nrad));
            if(dHbl) Hbl_part.assign(nthr, helfem::Matrix::Zero(Nrad, Nrad));

#ifdef _OPENMP
#pragma omp parallel num_threads((int)nthr)
#endif
            {
#ifdef _OPENMP
              const size_t tid = (size_t) omp_get_thread_num();
#else
              const size_t tid = 0;
#endif
              DFTGridWorker & grid = workers_[tid];
              grid.check_grad_tau_lapl(x_func, c_func);

              helfem::Matrix & Ha_loc = Ha_part[tid];
              helfem::Matrix & Hb_loc = Hb_part[tid];
              helfem::Matrix * Hal_loc = dHal ? &Hal_part[tid] : nullptr;
              helfem::Matrix * Hbl_loc = dHbl ? &Hbl_part[tid] : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
              for(size_t iel=0; iel<Nel_rad; iel++) {
                grid.compute_bf(iel);
                grid.update_density_rad(Pa, Pb, Pal, Pbl);
                grid.init_xc();
                if(x_func>0) grid.compute_xc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_xc(c_func, c_pars, thr);
                grid.init_fxc();
                if(x_func>0) grid.compute_fxc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_fxc(c_func, c_pars, thr);

                helfem::Matrix drho, dgrho, dtau;
                grid.eval_response_fields_rad(dPa[0], dPb[0],
                                              dPal ? &(*dPal)[0] : nullptr,
                                              dPbl ? &(*dPbl)[0] : nullptr,
                                              drho, dgrho, dtau);
                if(check_dfields) {
                  grid.check_response_fields_spin_rad(Pa, Pb, Pal, Pbl,
                                                      dPa[0], dPb[0],
                                                      dPal ? &(*dPal)[0] : nullptr,
                                                      dPbl ? &(*dPbl)[0] : nullptr,
                                                      drho, dgrho, dtau);
                  grid.update_density_rad(Pa, Pb, Pal, Pbl);
                }
                grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau);
                grid.eval_Fxc_rad(Ha_loc, Hb_loc, Hal_loc, Hbl_loc, true);
              }
            }
            for(size_t t=0; t<nthr; t++) {
              dHa0[0] += Ha_part[t];
              dHb0[0] += Hb_part[t];
              if(dHal) (*dHal)[0] += Hal_part[t];
              if(dHbl) (*dHbl)[0] += Hbl_part[t];
            }
          } else {
            std::vector<DFTGridWorker> el_state(Nel_rad);
#ifdef _OPENMP
#pragma omp parallel num_threads((int)nthr)
#endif
            {
#ifdef _OPENMP
              const size_t tid = (size_t) omp_get_thread_num();
#else
              const size_t tid = 0;
#endif
              DFTGridWorker & grid = workers_[tid];
              grid.check_grad_tau_lapl(x_func, c_func);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
              for(size_t iel=0; iel<Nel_rad; iel++) {
                grid.compute_bf(iel);
                grid.update_density_rad(Pa, Pb, Pal, Pbl);
                grid.init_xc();
                if(x_func>0) grid.compute_xc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_xc(c_func, c_pars, thr);
                grid.init_fxc();
                if(x_func>0) grid.compute_fxc(x_func, x_pars, thr);
                if(c_func>0) grid.compute_fxc(c_func, c_pars, thr);
                el_state[iel] = grid;
                el_state[iel].clear_functional_cache();
              }
            }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(size_t ip=0; ip<nt; ip++) {
              for(size_t iel=0; iel<Nel_rad; iel++) {
                DFTGridWorker w = el_state[iel];
                helfem::Matrix drho, dgrho, dtau;
                w.eval_response_fields_rad(dPa[ip], dPb[ip],
                                           dPal ? &(*dPal)[ip] : nullptr,
                                           dPbl ? &(*dPbl)[ip] : nullptr,
                                           drho, dgrho, dtau);
                if(check_dfields) {
                  w.check_response_fields_spin_rad(Pa, Pb, Pal, Pbl,
                                                   dPa[ip], dPb[ip],
                                                   dPal ? &(*dPal)[ip] : nullptr,
                                                   dPbl ? &(*dPbl)[ip] : nullptr,
                                                   drho, dgrho, dtau);
                  w.update_density_rad(Pa, Pb, Pal, Pbl);
                }
                w.set_response_potential(drho, w.get_grho(), dgrho, dtau);
                w.eval_Fxc_rad(dHa0[ip], dHb0[ip], dHal ? &(*dHal)[ip] : nullptr,
                               dHbl ? &(*dHbl)[ip] : nullptr, true);
              }
            }
          }
        }

        if(getenv("HELFEM_CHECK_DFOCK")) {
          const double h = 1e-5;
          double worst = 0.0, scale = 0.0;
          const bool need_al = (dHal != nullptr);
          const bool need_bl = (dHbl != nullptr);
          const bool need_l = need_al || need_bl;
          const helfem::Matrix Pl_zero = need_l ? helfem::Matrix::Zero(Nrad, Nrad) : helfem::Matrix();
          for(size_t ip=0; ip<nt; ip++) {
            const helfem::Matrix Pap = Pa + h*dPa[ip], Pam = Pa - h*dPa[ip];
            const helfem::Matrix Pbp = Pb + h*dPb[ip], Pbm = Pb - h*dPb[ip];
            helfem::Matrix Palp, Palm, Pblp, Pblm;
            if(need_l) {
              const helfem::Matrix & Pal0 = Pal ? *Pal : Pl_zero;
              const helfem::Matrix & Pbl0 = Pbl ? *Pbl : Pl_zero;
              const helfem::Matrix & dPal0 = dPal ? (*dPal)[ip] : Pl_zero;
              const helfem::Matrix & dPbl0 = dPbl ? (*dPbl)[ip] : Pl_zero;
              Palp = Pal0 + h*dPal0; Palm = Pal0 - h*dPal0;
              Pblp = Pbl0 + h*dPbl0; Pblm = Pbl0 - h*dPbl0;
            }
            helfem::Matrix Hap0, Ham0, Hbp0, Hbm0, Hapl, Haml, Hbpl, Hbml;
            double e = 0.0, n = 0.0;
            eval_Fxc_rad(x_func, x_pars, c_func, c_pars, Pap, Pbp,
                         need_l ? &Palp : nullptr, need_l ? &Pblp : nullptr,
                         Hap0, Hbp0, need_al ? &Hapl : nullptr,
                         need_bl ? &Hbpl : nullptr, e, n, true, thr);
            eval_Fxc_rad(x_func, x_pars, c_func, c_pars, Pam, Pbm,
                         need_l ? &Palm : nullptr, need_l ? &Pblm : nullptr,
                         Ham0, Hbm0, need_al ? &Haml : nullptr,
                         need_bl ? &Hbml : nullptr, e, n, true, thr);
            const helfem::Matrix fa0 = (Hap0 - Ham0)/(2*h);
            const helfem::Matrix fb0 = (Hbp0 - Hbm0)/(2*h);
            worst = std::max(worst,
                std::max((dHa0[ip] - fa0).cwiseAbs().maxCoeff(),
                         (dHb0[ip] - fb0).cwiseAbs().maxCoeff()));
            scale = std::max(scale,
                std::max(fa0.cwiseAbs().maxCoeff(),
                         fb0.cwiseAbs().maxCoeff()));
            if(need_al) {
              const helfem::Matrix fal = (Hapl - Haml)/(2*h);
              worst = std::max(worst, ((*dHal)[ip] - fal).cwiseAbs().maxCoeff());
              scale = std::max(scale, fal.cwiseAbs().maxCoeff());
            }
            if(need_bl) {
              const helfem::Matrix fbl = (Hbpl - Hbml)/(2*h);
              worst = std::max(worst, ((*dHbl)[ip] - fbl).cwiseAbs().maxCoeff());
              scale = std::max(scale, fbl.cwiseAbs().maxCoeff());
            }
          }
          fprintf(stderr, "DFOCK-SPIN worst |analytic-FD| = %.3e  (scale "
                  "%.3e, rel %.3e)\n", worst, scale,
                  worst/std::max(1e-30, scale));
        }
      }

      void DFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Cube & P, const std::vector<helfem::Cube> & dP, std::vector<helfem::Cube> & dH, double thr) {
        const size_t nt = dP.size();
        dH.resize(nt);
        for(size_t ip=0; ip<nt; ip++) {
          if(dP[ip].size() != P.size())
            throw std::logic_error("Perturbation has a different number of l-slices than the reference density.\n");
        }
        if(nt == 0)
          return;

        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        const bool need_tau = (x_func > 0 && tau_needed(x_func)) || (c_func > 0 && tau_needed(c_func));
        helfem::Matrix Prad, Pl;
        sum_cube_radial(P, Nrad, need_tau, Prad, Pl);

        std::vector<helfem::Matrix> dPrad(nt), dPl;
        if(need_tau) dPl.resize(nt);
        for(size_t ip=0; ip<nt; ip++) {
          helfem::Matrix dpl_tmp;
          sum_cube_radial(dP[ip], Nrad, need_tau, dPrad[ip], dpl_tmp);
          if(need_tau) dPl[ip] = std::move(dpl_tmp);
        }

        std::vector<helfem::Matrix> dH0, dHl;
        eval_Fxc_response_rad(x_func, x_pars, c_func, c_pars, Prad,
                              need_tau ? &Pl : nullptr, dPrad,
                              need_tau ? &dPl : nullptr, dH0,
                              need_tau ? &dHl : nullptr, thr);

        for(size_t ip=0; ip<nt; ip++) {
          dH[ip].resize(P.size());
          for(size_t is=0; is<P.size(); is++) {
            dH[ip][is] = dH0[ip];
            if(need_tau && is > 0)
              dH[ip][is] += ((double)(is*(is+1))) * dHl[ip];
          }
        }
      }

      void DFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Cube & Pa, const helfem::Cube & Pb, const std::vector<helfem::Cube> & dPa, const std::vector<helfem::Cube> & dPb, std::vector<helfem::Cube> & dHa, std::vector<helfem::Cube> & dHb, double thr) {
        if(dPa.size() != dPb.size())
          throw std::logic_error("Different numbers of alpha and beta perturbations.\n");
        const size_t nt = dPa.size();
        dHa.resize(nt);
        dHb.resize(nt);
        if(nt == 0)
          return;

        const Eigen::Index Nrad = (Eigen::Index) basp->Nbf();
        const bool need_tau = (x_func > 0 && tau_needed(x_func)) || (c_func > 0 && tau_needed(c_func));
        helfem::Matrix Parad, Pbrad, Pal, Pbl;
        sum_cube_radial(Pa, Nrad, need_tau, Parad, Pal);
        sum_cube_radial(Pb, Nrad, need_tau, Pbrad, Pbl);

        std::vector<helfem::Matrix> dPar(nt), dPbr(nt), dPal, dPbl;
        if(need_tau) { dPal.resize(nt); dPbl.resize(nt); }
        for(size_t ip=0; ip<nt; ip++) {
          helfem::Matrix al_tmp, bl_tmp;
          sum_cube_radial(dPa[ip], Nrad, need_tau, dPar[ip], al_tmp);
          sum_cube_radial(dPb[ip], Nrad, need_tau, dPbr[ip], bl_tmp);
          if(need_tau) { dPal[ip] = std::move(al_tmp); dPbl[ip] = std::move(bl_tmp); }
        }

        std::vector<helfem::Matrix> dHa0, dHb0, dHal, dHbl;
        eval_Fxc_response_rad(x_func, x_pars, c_func, c_pars, Parad, Pbrad,
                              need_tau ? &Pal : nullptr, need_tau ? &Pbl : nullptr,
                              dPar, dPbr, need_tau ? &dPal : nullptr,
                              need_tau ? &dPbl : nullptr, dHa0, dHb0,
                              need_tau ? &dHal : nullptr,
                              need_tau ? &dHbl : nullptr, thr);

        for(size_t ip=0; ip<nt; ip++) {
          dHa[ip].resize(Pa.size());
          dHb[ip].resize(Pb.size());
          for(size_t is=0; is<Pa.size(); is++) {
            dHa[ip][is] = dHa0[ip];
            if(need_tau && is > 0)
              dHa[ip][is] += ((double)(is*(is+1))) * dHal[ip];
          }
          for(size_t is=0; is<Pb.size(); is++) {
            dHb[ip][is] = dHb0[ip];
            if(need_tau && is > 0)
              dHb[ip][is] += ((double)(is*(is+1))) * dHbl[ip];
          }
        }
      }

    } // namespace dftgrid
  } // namespace sadatom
} // namespace helfem