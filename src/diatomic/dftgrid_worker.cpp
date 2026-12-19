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
#include <helfem/helfem.h>
#include <cmath>
#include <cstdio>

#include "dftgrid.h"
// Angular quadrature
#include "../general/angular.h"
#include "../general/spherical_harmonics.h"

// OpenMP parallellization for XC calculations
#ifdef _OPENMP
#include <omp.h>
#endif

// The diatomic DFT-grid worker: basis functions on the grid, densities, and
// Fock assembly from potentials already on the grid.  Nothing here calls
// libxc, so it lives in helfem-fem; the DFTGrid driver that asks libxc for the
// potentials stays in dftgrid.cpp in helfem-common.  See
// general/dftgrid_core.cpp for why a split by translation unit is enough.

namespace helfem {
  namespace diatomic {
    namespace dftgrid {
      DFTGridWorker::DFTGridWorker() {
      }

      DFTGridWorker::DFTGridWorker(const helfem::diatomic::basis::TwoDBasis * basp_, int lang, int mang) : basp(basp_) {
        do_grad=false;
        do_tau=false;
        do_lapl=false;

        // Get angular grid (angular_chebyshev is Eigen-typed).
        helfem::angular::angular_chebyshev(lang,mang,cth,phi,wang);

        const Eigen::Index nang = cth.size();
        sth.resize(nang);
        for(Eigen::Index ia=0;ia<nang;ia++)
          sth(ia)=std::sqrt(std::max((1.0 - cth(ia))*(1.0 + cth(ia)), 0.0));

        // Precompute conjugated spherical harmonics and angular derivatives
        // once on the (cth, phi) grid so compute_bf only scales by radial rows.
        const Eigen::VectorXi lv(basp->lval());
        const Eigen::VectorXi mv(basp->mval());
        const Eigen::Index nsh = lv.size();
        sph_re.resize(nsh, nang);
        sph_im.resize(nsh, nang);
        dsph_th_re.resize(nsh, nang);
        dsph_th_im.resize(nsh, nang);
        dsph_phi_re.resize(nsh, nang);
        dsph_phi_im.resize(nsh, nang);

        for(Eigen::Index ia=0;ia<nang;ia++) {
          const double c = cth(ia);
          const double p = phi(ia);
          const double s = sth(ia);
          const double cotth = (s > 0.0) ? c/s : 0.0;
          const std::complex<double> exp_mip = std::exp(std::complex<double>(0.0, -p));
          for(Eigen::Index ish=0;ish<nsh;ish++) {
            const int l = lv(ish);
            const int m = mv(ish);
            const std::complex<double> Y = ::spherical_harmonics(l, m, c, p);
            const std::complex<double> Yc = std::conj(Y);
            sph_re(ish, ia) = Yc.real();
            sph_im(ish, ia) = Yc.imag();

            const std::complex<double> dphi_c = std::conj(std::complex<double>(0.0, m) * Y);
            dsph_phi_re(ish, ia) = dphi_c.real();
            dsph_phi_im(ish, ia) = dphi_c.imag();

            std::complex<double> dth_ang = double(m) * cotth * Y;
            if(m < l)
              dth_ang += std::sqrt(double((l - m)*(l + m + 1))) * exp_mip
                       * ::spherical_harmonics(l, m + 1, c, p);
            const std::complex<double> dth_c = std::conj(dth_ang);
            dsph_th_re(ish, ia) = dth_c.real();
            dsph_th_im(ish, ia) = dth_c.imag();
          }
        }
        cached_iel = (size_t) -1;
        cache_valid = false;
        cached_do_grad = false;
      }

      DFTGridWorker::~DFTGridWorker() {
      }

      void DFTGridWorker::update_density(const helfem::Matrix & Pexp) {
        // Update values of density. Pexp is the density already expanded
        // to the dummy (Ndummy) basis: the expansion is the same at every
        // grid point, so eval_Fxc does it once outside the loop rather
        // than allocating and zeroing an Ndummy x Ndummy matrix here for
        // every (element, radial point) pair.
        if(!Pexp.size()) {
          throw std::runtime_error("Error - density matrix is empty!\n");
        }
        helfem::Matrix P(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            P(i,j)=Pexp(bf_ind[i],bf_ind[j]);

        // Non-polarized calculation.
        polarized=false;

        // Update density vector
        PvA.noalias()=P*bf_re;  PvB.noalias()=P*bf_im;

        // Calculate density
        rho = helfem::Matrix::Zero(1,wtot.size());
        for(size_t ip=0;ip<(size_t) wtot.size();ip++)
          rho(0,ip)=(PvA.col(ip).dot(bf_re.col(ip))+PvB.col(ip).dot(bf_im.col(ip)));

        // Calculate gradient
        if(do_grad) {
          grho = helfem::Matrix::Zero(3,wtot.size());
          sigma = helfem::Matrix::Zero(1,wtot.size());
          for(size_t ip=0;ip<(size_t) wtot.size();ip++) {
            // Calculate values
            double g_rad=grho(0,ip)=2.0*(PvA.col(ip).dot(bf_rho_re.col(ip))+PvB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            double g_th=grho(1,ip)=2.0*(PvA.col(ip).dot(bf_theta_re.col(ip))+PvB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            double g_phi=grho(2,ip)=2.0*(PvA.col(ip).dot(bf_phi_re.col(ip))+PvB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);
            // Compute sigma as well
            sigma(0,ip)=g_rad*g_rad + g_th*g_th + g_phi*g_phi;
          }
        }

        // Calculate laplacian and kinetic energy density
        if(do_tau) {
          // Adjust size of grid
          tau = helfem::Matrix::Zero(1,wtot.size());

          // Update helpers
          PvA_rho.noalias()=P*bf_rho_re;  PvB_rho.noalias()=P*bf_rho_im;
          PvA_theta.noalias()=P*bf_theta_re;  PvB_theta.noalias()=P*bf_theta_im;
          PvA_phi.noalias()=P*bf_phi_re;  PvB_phi.noalias()=P*bf_phi_im;

          // Calculate values
          for(size_t ip=0;ip<(size_t) wtot.size();ip++) {
            // Gradient term
            double kinrho((PvA_rho.col(ip).dot(bf_rho_re.col(ip))+PvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2));
            double kintheta((PvA_theta.col(ip).dot(bf_theta_re.col(ip))+PvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2));
            double kinphi((PvA_phi.col(ip).dot(bf_phi_re.col(ip))+PvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2));
            double kin(kinrho + kintheta + kinphi);

            // Store values
            tau(0,ip)=0.5*kin;
          }
        }

        if(do_lapl)
          throw std::logic_error("Laplacian not implemented!\n");

        if(needs_current())
          set_current_density(current_density(PvA,PvB));
      }

      void DFTGridWorker::update_density(const helfem::Matrix & Paexp, const helfem::Matrix & Pbexp) {
        // Both densities arrive already expanded to the dummy basis; see
        // the restricted overload above for why.
        if(!Paexp.size() || !Pbexp.size()) {
          throw std::runtime_error("Error - density matrix is empty!\n");
        }

        // Polarized calculation.
        polarized=true;

        // Update density vector.
        helfem::Matrix Pa(bf_ind.size(), bf_ind.size());
        helfem::Matrix Pb(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            Pa(i,j)=Paexp(bf_ind[i],bf_ind[j]);
            Pb(i,j)=Pbexp(bf_ind[i],bf_ind[j]);
          }

        PavA.noalias()=Pa*bf_re;  PavB.noalias()=Pa*bf_im;
        PbvA.noalias()=Pb*bf_re;  PbvB.noalias()=Pb*bf_im;

        // Calculate density
        rho = helfem::Matrix::Zero(2,wtot.size());
        for(size_t ip=0;ip<(size_t) wtot.size();ip++) {
          rho(0,ip)=(PavA.col(ip).dot(bf_re.col(ip))+PavB.col(ip).dot(bf_im.col(ip)));
          rho(1,ip)=(PbvA.col(ip).dot(bf_re.col(ip))+PbvB.col(ip).dot(bf_im.col(ip)));
        }

        // Calculate gradient

        if(do_grad) {
          grho = helfem::Matrix::Zero(6,wtot.size());
          sigma = helfem::Matrix::Zero(3,wtot.size());
          for(size_t ip=0;ip<(size_t) wtot.size();ip++) {
            double ga_rad=grho(0,ip)=2.0*(PavA.col(ip).dot(bf_rho_re.col(ip))+PavB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            double ga_th=grho(1,ip)=2.0*(PavA.col(ip).dot(bf_theta_re.col(ip))+PavB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            double ga_phi=grho(2,ip)=2.0*(PavA.col(ip).dot(bf_phi_re.col(ip))+PavB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);

            double gb_rad=grho(3,ip)=2.0*(PbvA.col(ip).dot(bf_rho_re.col(ip))+PbvB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            double gb_th=grho(4,ip)=2.0*(PbvA.col(ip).dot(bf_theta_re.col(ip))+PbvB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            double gb_phi=grho(5,ip)=2.0*(PbvA.col(ip).dot(bf_phi_re.col(ip))+PbvB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);

            // Compute sigma as well
            sigma(0,ip)=ga_rad*ga_rad + ga_th*ga_th + ga_phi*ga_phi;
            sigma(1,ip)=ga_rad*gb_rad + ga_th*gb_th + ga_phi*gb_phi;
            sigma(2,ip)=gb_rad*gb_rad + gb_th*gb_th + gb_phi*gb_phi;
          }
        }

        // Calculate kinetic energy density
        if(do_tau) {
          // Adjust size of grid
          tau.resize(2,wtot.size());

          // Update helpers
          PavA_rho.noalias()=Pa*bf_rho_re;  PavB_rho.noalias()=Pa*bf_rho_im;
          PavA_theta.noalias()=Pa*bf_theta_re;  PavB_theta.noalias()=Pa*bf_theta_im;
          PavA_phi.noalias()=Pa*bf_phi_re;  PavB_phi.noalias()=Pa*bf_phi_im;

          PbvA_rho.noalias()=Pb*bf_rho_re;  PbvB_rho.noalias()=Pb*bf_rho_im;
          PbvA_theta.noalias()=Pb*bf_theta_re;  PbvB_theta.noalias()=Pb*bf_theta_im;
          PbvA_phi.noalias()=Pb*bf_phi_re;  PbvB_phi.noalias()=Pb*bf_phi_im;

          // Calculate values
          for(size_t ip=0;ip<(size_t) wtot.size();ip++) {
            // Gradient term
            double kinar=(PavA_rho.col(ip).dot(bf_rho_re.col(ip))+PavB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2);
            double kinath=(PavA_theta.col(ip).dot(bf_theta_re.col(ip))+PavB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2);
            double kinaphi=(PavA_phi.col(ip).dot(bf_phi_re.col(ip))+PavB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2);
            double kina(kinar + kinath + kinaphi);

            double kinbr=(PbvA_rho.col(ip).dot(bf_rho_re.col(ip))+PbvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2);
            double kinbth=(PbvA_theta.col(ip).dot(bf_theta_re.col(ip))+PbvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2);
            double kinbphi=(PbvA_phi.col(ip).dot(bf_phi_re.col(ip))+PbvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2);
            double kinb(kinbr + kinbth + kinbphi);

            // Store values
            tau(0,ip)=0.5*kina;
            tau(1,ip)=0.5*kinb;
          }
          if(do_lapl)
            throw std::logic_error("Laplacian not implemented!\n");
        }

        if(needs_current()) {
          helfem::Matrix j(6,wtot.size());
          j.topRows(3)=current_density(PavA,PavB);
          j.bottomRows(3)=current_density(PbvA,PbvB);
          set_current_density(j);
        }
      }

      helfem::Matrix DFTGridWorker::current_density(const helfem::Matrix & PvA_, const helfem::Matrix & PvB_) const {
        return helfem::dftgrid_common::current_density_split(PvA_,PvB_,
            {&bf_rho_re,&bf_theta_re,&bf_phi_re},{&bf_rho_im,&bf_theta_im,&bf_phi_im},
            {&scale_r,&scale_theta,&scale_phi});
      }

      void DFTGridWorker::increment_current(helfem::Matrix & H, const helfem::Matrix & y) const {
        // y . j_p with j_p's own metric: the weights carry 1/h_c exactly
        // as the gradient channel's do.
        helfem::Matrix yn=y.transpose();
        for(Eigen::Index i=0;i<yn.rows();i++) {
          yn(i,0)*=wtot(i)/scale_r(i);
          yn(i,1)*=wtot(i)/scale_theta(i);
          yn(i,2)*=wtot(i)/scale_phi(i);
        }
        helfem::dftgrid_common::increment_current_split(H,yn,bf_re,bf_im,
            {&bf_rho_re,&bf_theta_re,&bf_phi_re},{&bf_rho_im,&bf_theta_im,&bf_phi_im});
      }


      double DFTGridWorker::compute_Ekin() const {
        double ekin=0.0;

        if(do_tau) {
          if(!polarized) {
            for(size_t ip=0;ip<(size_t) wtot.size();ip++)
              ekin+=wtot(ip)*tau(0,ip);
          } else {
            for(size_t ip=0;ip<(size_t) wtot.size();ip++)
              ekin+=wtot(ip)*(tau(0,ip)+tau(1,ip));
          }
        }
        return ekin;
      }

      // init_xc, zero_Exc: inherited from
      // helfem::dftgrid_common::DFTGridWorkerBase.

      void check_array(const std::vector<double> & x, size_t n, std::vector<size_t> & idx) {
        if(x.size()%n!=0) {
          std::ostringstream oss;
          oss << "Size of array " << x.size() << " is not divisible by " << n << "!\n";
          throw std::runtime_error(oss.str());
        }

        for(size_t i=0;i<x.size()/n;i++) {
          // Check for failed entry
          bool fail=false;
          for(size_t j=0;j<n;j++)
            if(!std::isfinite(x[i*n+j]))
              fail=true;

          // If failed i is not in the list, add it
          if(fail) {
            if (!std::binary_search (idx.begin(), idx.end(), i)) {
              idx.push_back(i);
              std::sort(idx.begin(),idx.end());
            }
          }
        }
      }

      // compute_xc: inherited from DFTGridWorkerBase.

      // eval_Exc: inherited from DFTGridWorkerBase.

      void DFTGridWorker::eval_Fxc(helfem::Matrix & Ho) const {
        if(polarized) {
          throw std::runtime_error("Refusing to compute restricted Fock matrix with unrestricted density.\n");
        }

        // Work matrix
        helfem::Matrix H = helfem::Matrix::Zero(bf_ind.size(),bf_ind.size());

        {
          // LDA potential
          helfem::Vector vrho = vxc.row(0).transpose();
          // Multiply weights into potential
          vrho = vrho.array() * wtot.array();
          // Increment matrix
          helfem::dftgrid_common::increment_lda_split(H,vrho,bf_re,bf_im);
        }

        if(do_gga) {
          // vgrad is the vector coefficient of the basis-function
          // gradient pair, assembled either from vsigma and the density
          // gradient (build_vgrad, ground state) or from the kernel
          // chain rule (set_response_potential). Reading it here rather
          // than rebuilding 2 vsigma grad(rho) inline is what lets the
          // response reuse this assembly: its coefficient is a general
          // vector field, not a multiple of grad(rho).
          helfem::Matrix gr = vgrad.topRows(3).transpose();
          for(Eigen::Index i=0;i<gr.rows();i++) {
            gr(i,0)*=wtot(i)/scale_r(i);
            gr(i,1)*=wtot(i)/scale_theta(i);
            gr(i,2)*=wtot(i)/scale_phi(i);
          }
          // Increment matrix
          increment_gga_split(H,gr,bf_re,bf_im,{&bf_rho_re,&bf_theta_re,&bf_phi_re},{&bf_rho_im,&bf_theta_im,&bf_phi_im});
        }

        if(do_cur)
          increment_current(H,vcur.topRows(3));

        if(do_mgga_t) {
          helfem::Vector vt = vtau.row(0).transpose();
          vt = vt.array() * wtot.array() * 0.5;

          helfem::dftgrid_common::increment_lda_split(H,helfem::Vector(vt.array()*inv_scale_r2.array()),bf_rho_re,bf_rho_im);
          helfem::dftgrid_common::increment_lda_split(H,helfem::Vector(vt.array()*inv_scale_theta2.array()),bf_theta_re,bf_theta_im);
          helfem::dftgrid_common::increment_lda_split(H,helfem::Vector(vt.array()*inv_scale_phi2.array()),bf_phi_re,bf_phi_im);
        }
        if(do_mgga_l)
          throw std::logic_error("Laplacian not implemented!\n");

        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            Ho(bf_ind[i],bf_ind[j])+=H(i,j);
      }

      void DFTGridWorker::eval_Fxc(helfem::Matrix & Hao, helfem::Matrix & Hbo, bool beta) const {
        if(!polarized) {
          throw std::runtime_error("Refusing to compute unrestricted Fock matrix with restricted density.\n");
        }

        helfem::Matrix Ha = helfem::Matrix::Zero(bf_ind.size(),bf_ind.size());
        helfem::Matrix Hb;
        if(beta)
          Hb = helfem::Matrix::Zero(bf_ind.size(),bf_ind.size());

        {
          // LDA potential
          helfem::Vector vrhoa = vxc.row(0).transpose();
          // Multiply weights into potential
          vrhoa = vrhoa.array() * wtot.array();
          // Increment matrix
          helfem::dftgrid_common::increment_lda_split(Ha,vrhoa,bf_re,bf_im);

          if(beta) {
            helfem::Vector vrhob = vxc.row(1).transpose();
            vrhob = vrhob.array() * wtot.array();
            helfem::dftgrid_common::increment_lda_split(Hb,vrhob,bf_re,bf_im);
          }
        }
        if(!Ha.allFinite() || (beta && !Hb.allFinite()))
          //throw std::logic_error("NaN encountered!\n");
          fprintf(stderr,"NaN in Hamiltonian!\n");

        if(do_gga) {
          // See the restricted overload: vgrad already carries the whole
          // gradient coefficient, spin coupling (the vsigma_ab term)
          // included, whether it came from the ground state or from the
          // response kernel.
          helfem::Matrix gr_a = vgrad.topRows(3).transpose();
          for(Eigen::Index i=0;i<gr_a.rows();i++) {
            gr_a(i,0)*=wtot(i)/scale_r(i);
            gr_a(i,1)*=wtot(i)/scale_theta(i);
            gr_a(i,2)*=wtot(i)/scale_phi(i);
          }
          // Increment matrix
          increment_gga_split(Ha,gr_a,bf_re,bf_im,{&bf_rho_re,&bf_theta_re,&bf_phi_re},{&bf_rho_im,&bf_theta_im,&bf_phi_im});

          if(beta) {
            helfem::Matrix gr_b = vgrad.bottomRows(3).transpose();
            for(Eigen::Index i=0;i<gr_b.rows();i++) {
              gr_b(i,0)*=wtot(i)/scale_r(i);
              gr_b(i,1)*=wtot(i)/scale_theta(i);
              gr_b(i,2)*=wtot(i)/scale_phi(i);
            }
            increment_gga_split(Hb,gr_b,bf_re,bf_im,{&bf_rho_re,&bf_theta_re,&bf_phi_re},{&bf_rho_im,&bf_theta_im,&bf_phi_im});
          }
        }

        if(do_cur) {
          increment_current(Ha,vcur.topRows(3));
          if(beta)
            increment_current(Hb,vcur.bottomRows(3));
        }


        if(do_mgga_t) {
          helfem::Vector vt_a = vtau.row(0).transpose();
          vt_a = vt_a.array() * wtot.array() * 0.5;

          helfem::dftgrid_common::increment_lda_split(Ha,helfem::Vector(vt_a.array()*inv_scale_r2.array()),bf_rho_re,bf_rho_im);
          helfem::dftgrid_common::increment_lda_split(Ha,helfem::Vector(vt_a.array()*inv_scale_theta2.array()),bf_theta_re,bf_theta_im);
          helfem::dftgrid_common::increment_lda_split(Ha,helfem::Vector(vt_a.array()*inv_scale_phi2.array()),bf_phi_re,bf_phi_im);
          if(beta) {
            helfem::Vector vt_b = vtau.row(1).transpose();
            vt_b = vt_b.array() * wtot.array() * 0.5;

            helfem::dftgrid_common::increment_lda_split(Hb,helfem::Vector(vt_b.array()*inv_scale_r2.array()),bf_rho_re,bf_rho_im);
            helfem::dftgrid_common::increment_lda_split(Hb,helfem::Vector(vt_b.array()*inv_scale_theta2.array()),bf_theta_re,bf_theta_im);
            helfem::dftgrid_common::increment_lda_split(Hb,helfem::Vector(vt_b.array()*inv_scale_phi2.array()),bf_phi_re,bf_phi_im);
          }
        }
        if(do_mgga_l) {
          throw std::logic_error("Laplacian not implemented!\n");
        }

        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            Hao(bf_ind[i],bf_ind[j])+=Ha(i,j);
            if(beta)
              Hbo(bf_ind[i],bf_ind[j])+=Hb(i,j);
          }
      }

      // check_grad_tau_lapl, grad_tau_lapl, set_grad_tau_lapl:
      // inherited from DFTGridWorkerBase.

      void DFTGridWorker::compute_bf(size_t iel, size_t irad) {
        // Update function list
        bf_ind=basp->bf_list_dummy(iel);

        const double wrad0 = basp->wrad(iel)(irad);
        const double r0    = basp->r(iel)(irad);
        const double Rhalf = basp->Rhalf();
        const double shmu  = std::sinh(r0);
        const double shmu2 = shmu * shmu;
        const double wr_pref = wrad0 * std::pow(Rhalf, 3) * shmu;
        const Eigen::Index nwang = wang.size();

        // Scale factors and weights
        scale_r.resize(nwang);
        scale_phi.resize(nwang);
        wtot.resize(nwang);
        for(Eigen::Index ia=0;ia<nwang;ia++) {
          const double s2 = sth(ia)*sth(ia);
          // h_mu = h_nu = R_h sqrt(sinh^2 mu + sin^2 nu)
          scale_r(ia)   = Rhalf * std::sqrt(shmu2 + s2);
          scale_phi(ia) = Rhalf * shmu * sth(ia);
          // sin(th) is already contained within wang.
          wtot(ia)      = wang(ia) * wr_pref * (shmu2 + s2);
        }
        scale_theta = scale_r;
        // Pre-compute 1/scale^2 for the kinetic / mGGA terms.
        inv_scale_r2     = scale_r.array().square().inverse();
        inv_scale_theta2 = inv_scale_r2;
        inv_scale_phi2   = scale_phi.array().square().inverse();

        // Cache element-level radial FEM polynomials instead of recomputing
        // them at every angular point.
        if(!cache_valid || iel != cached_iel || (do_grad && !cached_do_grad)) {
          rad_f = basp->rad_bf(iel);
          cached_do_grad = do_grad;
          if(do_grad)
            rad_df = basp->rad_df(iel);
          cached_iel = iel;
          cache_valid = true;
        }

        if(do_lapl)
          throw std::logic_error("Laplacian not implemented.\n");

        const Eigen::Index nsh = sph_re.rows();
        const Eigen::Index Nr  = rad_f.cols();
        const Eigen::Index nbf = (Eigen::Index) bf_ind.size();
        if(nsh * Nr != nbf) {
          std::ostringstream oss;
          oss << "Mismatch! Have " << nbf << " basis function indices but "
              << (nsh * Nr) << " basis functions!\n";
          throw std::logic_error(oss.str());
        }

        bf_re.resize(nbf, nwang);
        bf_im.resize(nbf, nwang);
        if(do_grad) {
          bf_rho_re.resize(nbf, nwang);   bf_rho_im.resize(nbf, nwang);
          bf_theta_re.resize(nbf, nwang); bf_theta_im.resize(nbf, nwang);
          bf_phi_re.resize(nbf, nwang);   bf_phi_im.resize(nbf, nwang);
        }

        for(Eigen::Index ish=0;ish<nsh;ish++) {
          const auto sr  = sph_re.row(ish);
          const auto si  = sph_im.row(ish);
          for(Eigen::Index j=0;j<Nr;j++) {
            const Eigen::Index row = ish * Nr + j;
            const double f = rad_f(irad, j);
            bf_re.row(row) = f * sr;
            bf_im.row(row) = f * si;
          }
        }
        if(do_grad) {
          for(Eigen::Index ish=0;ish<nsh;ish++) {
            const auto sr   = sph_re.row(ish);
            const auto si   = sph_im.row(ish);
            const auto dtr  = dsph_th_re.row(ish);
            const auto dti  = dsph_th_im.row(ish);
            const auto dpr  = dsph_phi_re.row(ish);
            const auto dpi  = dsph_phi_im.row(ish);
            for(Eigen::Index j=0;j<Nr;j++) {
              const Eigen::Index row = ish * Nr + j;
              const double f  = rad_f(irad, j);
              const double df = rad_df(irad, j);
              bf_rho_re.row(row)   = df * sr;
              bf_rho_im.row(row)   = df * si;
              bf_theta_re.row(row) = f  * dtr;
              bf_theta_im.row(row) = f  * dti;
              bf_phi_re.row(row)   = f  * dpr;
              bf_phi_im.row(row)   = f  * dpi;
            }
          }
        }
      }

      helfem::Matrix DFTGridWorker::eval_density(const helfem::Matrix & dPexp) const {
        // The same contraction update_density performs, on a different
        // density matrix and without touching any member state.
        helfem::Matrix dP(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            dP(i,j)=dPexp(bf_ind[i],bf_ind[j]);

        const helfem::Matrix dPvA(dP*bf_re), dPvB(dP*bf_im);
        helfem::Matrix drho=helfem::Matrix::Zero(1,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          drho(0,ip)=dPvA.col(ip).dot(bf_re.col(ip))+dPvB.col(ip).dot(bf_im.col(ip));
        return drho;
      }

      helfem::Matrix DFTGridWorker::eval_density(const helfem::Matrix & dPaexp, const helfem::Matrix & dPbexp) const {
        helfem::Matrix dPa(bf_ind.size(), bf_ind.size()), dPb(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            dPa(i,j)=dPaexp(bf_ind[i],bf_ind[j]);
            dPb(i,j)=dPbexp(bf_ind[i],bf_ind[j]);
          }
        const helfem::Matrix dPavA(dPa*bf_re), dPavB(dPa*bf_im);
        const helfem::Matrix dPbvA(dPb*bf_re), dPbvB(dPb*bf_im);
        helfem::Matrix drho=helfem::Matrix::Zero(2,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++) {
          drho(0,ip)=dPavA.col(ip).dot(bf_re.col(ip))+dPavB.col(ip).dot(bf_im.col(ip));
          drho(1,ip)=dPbvA.col(ip).dot(bf_re.col(ip))+dPbvB.col(ip).dot(bf_im.col(ip));
        }
        return drho;
      }

      void DFTGridWorker::eval_response_fields(const helfem::Matrix & dPexp,
                                               helfem::Matrix & drho,
                                               helfem::Matrix & dgrho,
                                               helfem::Matrix & dtau,
                                               helfem::Matrix & djp) const {
        // The perturbed fields are the SAME bilinear forms in the density
        // matrix as the reference ones in update_density; only the matrix
        // differs. Keeping the two in step is what makes the response
        // kernel exact, so this mirrors that code deliberately -- the
        // 1/scale_* of every gradient component and the 1/scale_*^2 of
        // every kinetic term included. dPexp arrives expanded to the
        // dummy basis, exactly as update_density's reference does.
        helfem::Matrix dP(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            dP(i,j)=dPexp(bf_ind[i],bf_ind[j]);

        const helfem::Matrix dPvA(dP*bf_re), dPvB(dP*bf_im);

        drho=helfem::Matrix::Zero(1,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          drho(0,ip)=dPvA.col(ip).dot(bf_re.col(ip))+dPvB.col(ip).dot(bf_im.col(ip));

        if(do_grad) {
          dgrho=helfem::Matrix::Zero(3,wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            dgrho(0,ip)=2.0*(dPvA.col(ip).dot(bf_rho_re.col(ip))+dPvB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            dgrho(1,ip)=2.0*(dPvA.col(ip).dot(bf_theta_re.col(ip))+dPvB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            dgrho(2,ip)=2.0*(dPvA.col(ip).dot(bf_phi_re.col(ip))+dPvB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);
          }
        } else {
          dgrho=helfem::Matrix();
        }

        if(do_tau) {
          const helfem::Matrix dPvA_rho(dP*bf_rho_re), dPvB_rho(dP*bf_rho_im);
          const helfem::Matrix dPvA_theta(dP*bf_theta_re), dPvB_theta(dP*bf_theta_im);
          const helfem::Matrix dPvA_phi(dP*bf_phi_re), dPvB_phi(dP*bf_phi_im);
          dtau=helfem::Matrix::Zero(1,wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            double kinrho((dPvA_rho.col(ip).dot(bf_rho_re.col(ip))+dPvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2));
            double kintheta((dPvA_theta.col(ip).dot(bf_theta_re.col(ip))+dPvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2));
            double kinphi((dPvA_phi.col(ip).dot(bf_phi_re.col(ip))+dPvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2));
            dtau(0,ip)=0.5*(kinrho + kintheta + kinphi);
          }
        } else {
          dtau=helfem::Matrix();
        }

        djp = needs_current() ? current_density(dPvA,dPvB) : helfem::Matrix();
      }

      void DFTGridWorker::eval_response_fields(const helfem::Matrix & dPaexp,
                                               const helfem::Matrix & dPbexp,
                                               helfem::Matrix & drho,
                                               helfem::Matrix & dgrho,
                                               helfem::Matrix & dtau,
                                               helfem::Matrix & djp) const {
        helfem::Matrix dPa(bf_ind.size(), bf_ind.size()), dPb(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            dPa(i,j)=dPaexp(bf_ind[i],bf_ind[j]);
            dPb(i,j)=dPbexp(bf_ind[i],bf_ind[j]);
          }

        const helfem::Matrix dPavA(dPa*bf_re), dPavB(dPa*bf_im);
        const helfem::Matrix dPbvA(dPb*bf_re), dPbvB(dPb*bf_im);

        drho=helfem::Matrix::Zero(2,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++) {
          drho(0,ip)=dPavA.col(ip).dot(bf_re.col(ip))+dPavB.col(ip).dot(bf_im.col(ip));
          drho(1,ip)=dPbvA.col(ip).dot(bf_re.col(ip))+dPbvB.col(ip).dot(bf_im.col(ip));
        }

        if(do_grad) {
          dgrho=helfem::Matrix::Zero(6,wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            dgrho(0,ip)=2.0*(dPavA.col(ip).dot(bf_rho_re.col(ip))+dPavB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            dgrho(1,ip)=2.0*(dPavA.col(ip).dot(bf_theta_re.col(ip))+dPavB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            dgrho(2,ip)=2.0*(dPavA.col(ip).dot(bf_phi_re.col(ip))+dPavB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);

            dgrho(3,ip)=2.0*(dPbvA.col(ip).dot(bf_rho_re.col(ip))+dPbvB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            dgrho(4,ip)=2.0*(dPbvA.col(ip).dot(bf_theta_re.col(ip))+dPbvB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            dgrho(5,ip)=2.0*(dPbvA.col(ip).dot(bf_phi_re.col(ip))+dPbvB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);
          }
        } else {
          dgrho=helfem::Matrix();
        }

        if(do_tau) {
          const helfem::Matrix dPavA_rho(dPa*bf_rho_re), dPavB_rho(dPa*bf_rho_im);
          const helfem::Matrix dPavA_theta(dPa*bf_theta_re), dPavB_theta(dPa*bf_theta_im);
          const helfem::Matrix dPavA_phi(dPa*bf_phi_re), dPavB_phi(dPa*bf_phi_im);
          const helfem::Matrix dPbvA_rho(dPb*bf_rho_re), dPbvB_rho(dPb*bf_rho_im);
          const helfem::Matrix dPbvA_theta(dPb*bf_theta_re), dPbvB_theta(dPb*bf_theta_im);
          const helfem::Matrix dPbvA_phi(dPb*bf_phi_re), dPbvB_phi(dPb*bf_phi_im);
          dtau=helfem::Matrix::Zero(2,wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            double kinar=(dPavA_rho.col(ip).dot(bf_rho_re.col(ip))+dPavB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2);
            double kinath=(dPavA_theta.col(ip).dot(bf_theta_re.col(ip))+dPavB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2);
            double kinaphi=(dPavA_phi.col(ip).dot(bf_phi_re.col(ip))+dPavB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2);

            double kinbr=(dPbvA_rho.col(ip).dot(bf_rho_re.col(ip))+dPbvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2);
            double kinbth=(dPbvA_theta.col(ip).dot(bf_theta_re.col(ip))+dPbvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2);
            double kinbphi=(dPbvA_phi.col(ip).dot(bf_phi_re.col(ip))+dPbvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2);

            dtau(0,ip)=0.5*(kinar + kinath + kinaphi);
            dtau(1,ip)=0.5*(kinbr + kinbth + kinbphi);
          }
        } else {
          dtau=helfem::Matrix();
        }

        if(needs_current()) {
          djp.resize(6,wtot.size());
          djp.topRows(3)=current_density(dPavA,dPavB);
          djp.bottomRows(3)=current_density(dPbvA,dPbvB);
        } else {
          djp=helfem::Matrix();
        }
      }

      void DFTGridWorker::check_response_fields(const helfem::Matrix & P,
                                                const helfem::Matrix & dP,
                                                const helfem::Matrix & drho,
                                                const helfem::Matrix & dgrho,
                                                const helfem::Matrix & dtau,
                                                const helfem::Matrix & djp) {
        // The perturbed fields are linear in the perturbation, so they
        // must equal a central difference of the reference ones. Going
        // through update_density rather than a second copy of the
        // formulas above is the point: a dropped metric factor made in
        // both places would cancel out of any self-consistent check.
        const double h = 1e-5;
        update_density(helfem::Matrix(P + h*dP));
        const helfem::Matrix rp(rho), gp(grho), tp(tau), jpp(jp);
        update_density(helfem::Matrix(P - h*dP));
        const helfem::Matrix rm(rho), gm(grho), tm(tau), jpm(jp);
        helfem::dftgrid_common::report_dfields("drho", drho, helfem::Matrix((rp-rm)/(2*h)));
        if(do_grad)
          helfem::dftgrid_common::report_dfields("dgrho", dgrho, helfem::Matrix((gp-gm)/(2*h)));
        if(do_tau)
          helfem::dftgrid_common::report_dfields("dtau", dtau, helfem::Matrix((tp-tm)/(2*h)));
        if(needs_current())
          helfem::dftgrid_common::report_dfields("djp", djp, helfem::Matrix((jpp-jpm)/(2*h)));
      }

      void DFTGridWorker::check_response_fields(const helfem::Matrix & Pa,
                                                const helfem::Matrix & Pb,
                                                const helfem::Matrix & dPa,
                                                const helfem::Matrix & dPb,
                                                const helfem::Matrix & drho,
                                                const helfem::Matrix & dgrho,
                                                const helfem::Matrix & dtau,
                                                const helfem::Matrix & djp) {
        const double h = 1e-5;
        update_density(helfem::Matrix(Pa + h*dPa), helfem::Matrix(Pb + h*dPb));
        const helfem::Matrix rp(rho), gp(grho), tp(tau), jpp(jp);
        update_density(helfem::Matrix(Pa - h*dPa), helfem::Matrix(Pb - h*dPb));
        const helfem::Matrix rm(rho), gm(grho), tm(tau), jpm(jp);
        helfem::dftgrid_common::report_dfields("drho", drho, helfem::Matrix((rp-rm)/(2*h)));
        if(do_grad)
          helfem::dftgrid_common::report_dfields("dgrho", dgrho, helfem::Matrix((gp-gm)/(2*h)));
        if(do_tau)
          helfem::dftgrid_common::report_dfields("dtau", dtau, helfem::Matrix((tp-tm)/(2*h)));
        if(needs_current())
          helfem::dftgrid_common::report_dfields("djp", djp, helfem::Matrix((jpp-jpm)/(2*h)));
      }

    }
  }
}
