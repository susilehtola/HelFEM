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

#ifndef ATOMIC_DFTGRID_H
#define ATOMIC_DFTGRID_H

#include "basis.h"
#include "../general/dftgrid_common.h"

namespace helfem {
  namespace atomic {
    namespace dftgrid {

      /// Worker class. Shares XC plumbing (init_xc, compute_xc,
      /// check_grad_tau_lapl, eval_Exc, zero_Exc, grad/tau/lapl flag
      /// storage, and the LDA/GGA/mGGA buffers rho/exc/vxc/sigma/etc.)
      /// with the sadatom and diatomic variants via
      /// helfem::dftgrid_common::DFTGridWorkerBase.
      class DFTGridWorker : public helfem::dftgrid_common::DFTGridWorkerBase {
      protected:
        /// Basis set
        const helfem::atomic::basis::TwoDBasis *basp;

        /// Angular grid
        helfem::Vector cth, phi, wang, sth;
        /// Precomputed conjugated angular factors on the (cth, phi) grid:
        /// shape (Nang_shells x npts). Built once in the constructor so
        /// compute_bf never recomputes spherical harmonics.
        helfem::Matrix sph_re, sph_im;
        helfem::Matrix dsph_th_re, dsph_th_im;
        helfem::Matrix dsph_phi_re, dsph_phi_im;
        Eigen::VectorXi lval_;
        /// One-element cache of radial FEM functions and derivatives.
        size_t cached_iel = (size_t) -1;
        bool cache_valid = false;
        bool cached_do_grad = false;
        bool cached_do_lapl = false;
        helfem::Matrix rad_f, rad_df, rad_lf;

        /// Scale factors
        helfem::Vector scale_r, scale_theta, scale_phi;
        /// Pre-computed 1 / scale^2 used by the kinetic / mGGA terms.
        /// Filled together with scale_*; cuts the square + division out
        /// of every Fxc evaluation.
        helfem::Vector inv_scale_r2, inv_scale_theta2, inv_scale_phi2;

        /// List of basis functions in element
        std::vector<Eigen::Index> bf_ind;

        /// Real and imaginary parts of the conjugated basis values on the grid,
        /// built directly in compute_bf from precomputed angular factors and
        /// cached radial element polynomials.
        helfem::Matrix bf_re, bf_im;
        helfem::Matrix bf_rho_re, bf_rho_im;
        helfem::Matrix bf_theta_re, bf_theta_im;
        helfem::Matrix bf_phi_re, bf_phi_im;
        helfem::Matrix bf_lapl_re, bf_lapl_im;

        /// P*Re(X) and P*Im(X) for X = bf and its gradients -- the real
        /// stand-ins for the complex Pv/Pv_rho/... helpers.
        helfem::Matrix PvA, PvB, PvA_rho, PvB_rho, PvA_theta, PvB_theta, PvA_phi, PvB_phi;
        /// Same for spin-polarized
        helfem::Matrix PavA, PavB, PavA_rho, PavB_rho, PavA_theta, PavB_theta, PavA_phi, PavB_phi;
        helfem::Matrix PbvA, PbvB, PbvA_rho, PbvB_rho, PbvA_theta, PbvB_theta, PbvA_phi, PbvB_phi;

        /// Gradient of electron density, (3 x Nrho) x Npts (atomic-only:
        /// diatomic keeps its own decomposition; sadatom uses cube layout)
        helfem::Matrix grho;

        // The following members are provided by
        // helfem::dftgrid_common::DFTGridWorkerBase and used by the
        // shared XC plumbing:
        //   wtot, exc, rho, sigma, vxc, vsigma, lapl, tau, vlapl, vtau
        //   polarized, do_grad, do_tau, do_lapl,
        //   do_gga, do_mgga_t, do_mgga_l

      public:
        /// Dummy constructor
        DFTGridWorker();
        /// Constructor
        DFTGridWorker(const helfem::atomic::basis::TwoDBasis * basp, int lang, int mang);
        /// Destructor
        ~DFTGridWorker();

        // check_grad_tau_lapl / grad_tau_lapl / set_grad_tau_lapl
        // are inherited from DFTGridWorkerBase.

        /// Compute basis functions on all radial quadrature points of element iel
        void compute_bf(size_t iel);
        /// Compute basis functions at a single radial quadrature point (iel, irad).
        /// Keeps working buffers O(nbf * nang) in cache and enables fine-grained
        /// OpenMP parallelism over all (iel, irad) pairs.
        void compute_bf(size_t iel, size_t irad);

        /// Update values of density, restricted calculation
        void update_density(const helfem::Matrix & P);
        /// Update values of density, unrestricted calculation
        void update_density(const helfem::Matrix & Pa, const helfem::Matrix & Pb);

        /// Density of a SECOND density matrix on the current element's
        /// grid, without disturbing the reference the worker is holding.
        /// This is the same bilinear form update_density uses, applied to
        /// the perturbation, and it is all an LDA response kernel needs.
        /// 1 x Npts restricted, 2 x Npts polarized.
        helfem::Matrix eval_density(const helfem::Matrix & dP) const;
        /// Same for a spin-polarized perturbation
        helfem::Matrix eval_density(const helfem::Matrix & dPa,
                                     const helfem::Matrix & dPb) const;

        /// The reference density gradient, which the response kernel's
        /// gradient channel needs alongside the perturbed one.
        /// (3 x Nrho) x Npts, the layout update_density fills.
        const helfem::Matrix & get_grho() const { return grho; }

        /// Paramagnetic current density (r, theta, phi) of the density
        /// matrix behind the helpers PvA = P Re(bf), PvB = P Im(bf).
        helfem::Matrix current_density(const helfem::Matrix & PvA, const helfem::Matrix & PvB) const;
        /// Accumulate the current term of the XC matrix for one spin
        /// channel's current coefficient y (3 x Npts).
        void increment_current(helfem::Matrix & H, const helfem::Matrix & y) const;

        /// Perturbed density, density gradient and kinetic energy density
        /// of one perturbation: the SAME bilinear forms in the density
        /// matrix that update_density evaluates for the reference, with
        /// the perturbed matrix substituted. Keeping the two in step is
        /// what makes the response kernel exact, so this mirrors that
        /// code deliberately -- the metric factors in particular.
        /// drho is 1 x Npts, dgrho 3 x Npts, dtau 1 x Npts and the
        /// perturbed current djp 3 x Npts; empty matrices come back for
        /// the channels the functional does not use.
        void eval_response_fields(const helfem::Matrix & dP0,
                                  helfem::Matrix & drho,
                                  helfem::Matrix & dgrho,
                                  helfem::Matrix & dtau,
                                  helfem::Matrix & djp) const;
        /// Spin-resolved perturbed fields: 2, 6, 2 and 6 rows.
        void eval_response_fields(const helfem::Matrix & dPa0,
                                  const helfem::Matrix & dPb0,
                                  helfem::Matrix & drho,
                                  helfem::Matrix & dgrho,
                                  helfem::Matrix & dtau,
                                  helfem::Matrix & djp) const;
        /// Debug: check the perturbed fields against central differences
        /// of the reference fields. Destroys the cached density.
        void check_response_fields(const helfem::Matrix & P,
                                   const helfem::Matrix & dP,
                                   const helfem::Matrix & drho,
                                   const helfem::Matrix & dgrho,
                                   const helfem::Matrix & dtau,
                                   const helfem::Matrix & djp);
        /// Debug: spin-resolved perturbed fields vs central differences.
        void check_response_fields(const helfem::Matrix & Pa,
                                   const helfem::Matrix & Pb,
                                   const helfem::Matrix & dPa,
                                   const helfem::Matrix & dPb,
                                   const helfem::Matrix & drho,
                                   const helfem::Matrix & dgrho,
                                   const helfem::Matrix & dtau,
                                   const helfem::Matrix & djp);

        // compute_Nel() is inherited from DFTGridWorkerBase.
        /// Compute integral over density laplacian
        double compute_laplsum() const;
        /// Compute kinetic energy
        double compute_Ekin() const;

        // init_xc / compute_xc / eval_Exc / zero_Exc are inherited
        // from DFTGridWorkerBase.

        /// Numerical clean up of xc

        /// Assemble the gradient coefficient of the assembly from
        /// vsigma and the stored density gradient. Call after
        /// compute_xc and before eval_Fxc; the response path fills
        /// vgrad itself and must not call this.
        void build_vgrad() { DFTGridWorkerBase::build_vgrad(grho); }

        /// Evaluate Fock matrix, restricted calculation
        void eval_Fxc(helfem::Matrix & H) const;
        /// Evaluate Fock matrix, unrestricted calculation
        void eval_Fxc(helfem::Matrix & Ha, helfem::Matrix & Hb, bool beta=true) const;
      };

      /// Wrapper routine
      class DFTGrid {
      private:
        /// Pointer to basis set
        const helfem::atomic::basis::TwoDBasis * basp;
        /// Angular rule
        int lang, mang;
        /// Current-corrected tau~ for meta-GGAs?
        bool current = false;
        /// Persistent per-thread workers (reuses precomputed angular tables,
        /// radial element cache, scratch buffers and libxc handles across calls).
        std::vector<DFTGridWorker> workers_;
        /// Ensure workers_ has at least nthread initialized workers.
        void ensure_workers(int nthread);

      public:
        /// Dummy constructor
        DFTGrid();
        /// Constructor
        DFTGrid(const helfem::atomic::basis::TwoDBasis * basp, int lang, int mang);
        /// Destructor
        ~DFTGrid();

        /// Evaluate tau-dependent functionals at the current-corrected
        /// tau~ = tau - |j_p|^2 / (2 rho); see DFTGridWorkerBase::do_current.
        void set_current(bool c) { current = c; }

        /// Compute Fock matrix, exchange-correlation energy and integrated
        /// electron density, restricted case. Eigen-typed public boundary
        /// (functional parameters, density, and Fock matrix); the quadrature
        /// interior stays arma-native with a single bridge at entry/exit.
        void eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & P, helfem::Matrix & H, double & Exc, double & Nel, double & Ekin, double thr);
        /// Compute Fock matrix, exchange-correlation energy and integrated
        /// electron density, unrestricted case. Eigen-typed public boundary.
        void eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & Pa, const helfem::Matrix & Pb, helfem::Matrix & Ha, helfem::Matrix & Hb, double & Exc, double & Nel, double & Ekin, bool beta, double thr);

        /// Linear response of the XC matrix to a BATCH of density
        /// perturbations dP, at the reference density P.
        ///
        /// Batched because the expensive parts -- the basis values on the
        /// grid, the reference density and the libxc kernel -- are shared
        /// across the perturbations, so a d-dimensional Hessian subspace
        /// costs far less than d separate response builds.
        ///
        /// The kernel is the functional's own: the density-density block
        /// for every rung, the gradient channel for a GGA and the tau
        /// channel for a tau-meta-GGA, assembled from the perturbed
        /// fields eval_response_fields evaluates. Only the LAPLACIAN
        /// channel is still missing, so a laplacian-dependent
        /// meta-GGA still gets an approximate Hessian -- sound in a
        /// trust-region method, where an approximate model costs
        /// iterations rather than correctness, since every step is
        /// validated against the true energy by the ratio test.
        void eval_Fxc_response(int x_func, const helfem::Vector & x_pars,
                                int c_func, const helfem::Vector & c_pars,
                                const helfem::Matrix & P,
                                const std::vector<helfem::Matrix> & dP,
                                std::vector<helfem::Matrix> & dH, double thr);
        /// Spin-polarized counterpart
        void eval_Fxc_response(int x_func, const helfem::Vector & x_pars,
                                int c_func, const helfem::Vector & c_pars,
                                const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                                const std::vector<helfem::Matrix> & dPa,
                                const std::vector<helfem::Matrix> & dPb,
                                std::vector<helfem::Matrix> & dHa,
                                std::vector<helfem::Matrix> & dHb, double thr);

      };

      /// LDA quadrature accumulation is shared across geometries.
      using helfem::dftgrid_common::increment_lda;
      /// GGA accumulation is shared across geometries too.
      using helfem::dftgrid_common::increment_gga_split;


    }
  }
}

#endif
