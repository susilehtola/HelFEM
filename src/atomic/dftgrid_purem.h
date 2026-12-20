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

#ifndef ATOMIC_DFTGRID_PUREM_H
#define ATOMIC_DFTGRID_PUREM_H

// Pure-m DFT quadrature for atomic calculations: the azimuthal (phi)
// integration is performed ANALYTICALLY rather than numerically.
//
// For pure-m orbitals psi = R(r) Y_l^m(theta, 0) e^{i m phi} the density is
// phi-independent because |e^{i m phi}| = 1. Consequently:
//   * rho, sigma, tau, lapl and j_phi depend only on (r, theta);
//   * the phi integral contributes 2 pi delta(m_i, m_j), so V_xc is block
//     diagonal in m and every matrix element carries a factor 2 pi;
//   * d rho / d phi == 0 identically, so grho has only (r, theta) components;
//   * the azimuthal kinetic term is analytic: m^2 rho_m / (r sin theta)^2;
//   * all basis and density contractions are REAL and per-m block-diagonal.
//
// Valid whenever m is a good quantum number (--symmetry >= 1). The general
// m-mixing case (--symmetry=0) uses the 3D complex grid in atomic/dftgrid.{h,cpp}.

#include "basis.h"
#include "../general/dftgrid_common.h"
#include <vector>

namespace helfem {
  namespace atomic {
    namespace dftgrid_purem {

      /// Worker for atomic pure-m (analytic-phi) DFT quadrature.
      class PureMDFTGridWorker : public helfem::dftgrid_common::DFTGridWorkerBase {
      protected:
        const helfem::atomic::basis::TwoDBasis * basp;

        /// Angular (theta) grid -- NO phi
        helfem::Vector cth, wang, sth;

        /// Spherical-coordinate metric factors at the current radial point r0:
        /// h_r = 1, h_theta = r0, h_phi = r0 * sin(theta).
        double r0_cur = 1.0;
        double inv_r0 = 1.0;
        double inv_r02 = 1.0;
        helfem::Vector inv_scale_phi;
        helfem::Vector inv_scale_phi2;

        /// Distinct m values present in the basis
        std::vector<int> mlist;
        /// l values and global angular shell indices for each m block
        std::vector<std::vector<int>> lval_m;
        std::vector<std::vector<size_t>> shell_idx_m;
        /// Precomputed real angular factors on the theta grid:
        /// sph_m[im][ish](ia) = Re(Y_l^m(theta_ia, 0))
        /// dsph_m[im][ish](ia) = d Re(Y_l^m(theta_ia, 0)) / d theta
        std::vector<std::vector<helfem::Vector>> sph_m, dsph_m;

        /// One-element cache of radial FEM functions and derivatives
        size_t cached_iel = (size_t) -1;
        bool cache_valid = false;
        bool cached_need_df = false;
        bool cached_do_lapl = false;
        helfem::Matrix rad_f, rad_df, rad_lf;

        /// Basis indices in the AO matrix for each m block in the current element
        std::vector<std::vector<Eigen::Index>> bf_ind_m;
        /// Per-m REAL basis values, (r, theta) derivatives, and Laplacian
        std::vector<helfem::Matrix> bf_m, dr_m, dth_m, bf_lapl_m;
        /// Per-m density helper matrices
        std::vector<helfem::Matrix> Pv_m, Pv_dr_m, Pv_dth_m;
        std::vector<helfem::Matrix> Pav_m, Pav_dr_m, Pav_dth_m;
        std::vector<helfem::Matrix> Pbv_m, Pbv_dr_m, Pbv_dth_m;
        /// Per-m density contributions rho_m(ia)
        std::vector<helfem::Vector> rho_m, rhoa_m, rhob_m;

        /// Density gradient, (2 or 4) x nang: (d rho/dr, (1/r) d rho/dtheta)
        helfem::Matrix grho;

      public:
        PureMDFTGridWorker();
        PureMDFTGridWorker(const helfem::atomic::basis::TwoDBasis * basp, int lang);
        ~PureMDFTGridWorker();

        /// Build per-m real basis functions at radial point (iel, irad)
        void compute_bf(size_t iel, size_t irad);

        /// Update rho / sigma / tau / lapl / jp, restricted
        void update_density(const helfem::Matrix & P);
        /// Update rho / sigma / tau / lapl / jp, unrestricted
        void update_density(const helfem::Matrix & Pa, const helfem::Matrix & Pb);

        /// Integral over density Laplacian
        double compute_laplsum() const;
        /// Kinetic energy density integral
        double compute_Ekin() const;

        /// Index of the -m mirror block (with identical l structure), or mlist.size()
        size_t mirror_block(size_t im) const;

        /// Reference density gradient (2 or 4 rows x nang)
        const helfem::Matrix & get_grho() const { return grho; }

        /// Perturbed fields for a single perturbation (restricted)
        void eval_response_fields(const helfem::Matrix & dP,
                                  helfem::Matrix & drho,
                                  helfem::Matrix & dgrho,
                                  helfem::Matrix & dtau,
                                  helfem::Matrix & djp) const;
        /// Perturbed fields for a single perturbation (unrestricted)
        void eval_response_fields(const helfem::Matrix & dPa,
                                  const helfem::Matrix & dPb,
                                  helfem::Matrix & drho,
                                  helfem::Matrix & dgrho,
                                  helfem::Matrix & dtau,
                                  helfem::Matrix & djp) const;
        /// Debug: compare perturbed fields against central differences
        void check_response_fields(const helfem::Matrix & P,
                                   const helfem::Matrix & dP,
                                   const helfem::Matrix & drho,
                                   const helfem::Matrix & dgrho,
                                   const helfem::Matrix & dtau,
                                   const helfem::Matrix & djp);
        void check_response_fields(const helfem::Matrix & Pa,
                                   const helfem::Matrix & Pb,
                                   const helfem::Matrix & dPa,
                                   const helfem::Matrix & dPb,
                                   const helfem::Matrix & drho,
                                   const helfem::Matrix & dgrho,
                                   const helfem::Matrix & dtau,
                                   const helfem::Matrix & djp);

        /// Assemble gradient potential coefficient from vsigma and grho
        void build_vgrad() { DFTGridWorkerBase::build_vgrad(grho); }
        /// Azimuthal paramagnetic current j_phi = sum_m m rho_m / h_phi
        helfem::Vector azimuthal_current(const std::vector<helfem::Vector> & rhom) const;
        /// Current matrix contribution for block im and spin channel
        helfem::Matrix current_block(size_t im, Eigen::Index spin) const;

        /// Accumulate XC Fock matrix, restricted
        void eval_Fxc(helfem::Matrix & H) const;
        /// Accumulate XC Fock matrix, unrestricted
        void eval_Fxc(helfem::Matrix & Ha, helfem::Matrix & Hb, bool beta=true) const;
      };

      /// Wrapper matching atomic::dftgrid::DFTGrid's interface for pure-m runs.
      class PureMDFTGrid {
      private:
        const helfem::atomic::basis::TwoDBasis * basp;
        int lang;
        bool current = false;
        std::vector<PureMDFTGridWorker> workers_;
        void ensure_workers(int nthread);

      public:
        PureMDFTGrid();
        PureMDFTGrid(const helfem::atomic::basis::TwoDBasis * basp, int lang);
        ~PureMDFTGrid();

        void set_current(bool c) { current = c; }

        void eval_Fxc(int x_func, const helfem::Vector & x_pars,
                      int c_func, const helfem::Vector & c_pars,
                      const helfem::Matrix & P, helfem::Matrix & H,
                      double & Exc, double & Nel, double & Ekin, double thr);
        void eval_Fxc(int x_func, const helfem::Vector & x_pars,
                      int c_func, const helfem::Vector & c_pars,
                      const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                      helfem::Matrix & Ha, helfem::Matrix & Hb,
                      double & Exc, double & Nel, double & Ekin, bool beta, double thr);

        void eval_Fxc_response(int x_func, const helfem::Vector & x_pars,
                               int c_func, const helfem::Vector & c_pars,
                               const helfem::Matrix & P,
                               const std::vector<helfem::Matrix> & dP,
                               std::vector<helfem::Matrix> & dH, double thr);
        void eval_Fxc_response(int x_func, const helfem::Vector & x_pars,
                               int c_func, const helfem::Vector & c_pars,
                               const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                               const std::vector<helfem::Matrix> & dPa,
                               const std::vector<helfem::Matrix> & dPb,
                               std::vector<helfem::Matrix> & dHa,
                               std::vector<helfem::Matrix> & dHb, double thr);
      };

    }
  }
}

#endif
