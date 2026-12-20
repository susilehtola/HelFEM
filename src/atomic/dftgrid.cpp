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
#include "../general/spherical_harmonics.h"

// OpenMP parallellization for XC calculations
#ifdef _OPENMP
#include <omp.h>
#endif

namespace helfem {
  namespace atomic {
    namespace dftgrid {
      DFTGridWorker::DFTGridWorker() {
      }

      DFTGridWorker::DFTGridWorker(const helfem::atomic::basis::TwoDBasis * basp_, int lang, int mang) : basp(basp_) {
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
        // once on the (cth, phi) grid so compute_bf only scales by radial values.
        lval_ = basp->lval();
        const Eigen::VectorXi mv(basp->mval());
        const Eigen::Index nsh = lval_.size();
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
            const int l = lval_(ish);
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
        cached_do_lapl = false;
      }

      DFTGridWorker::~DFTGridWorker() {
      }

      void DFTGridWorker::update_density(const helfem::Matrix & P0) {
        // Update values of density
        if(!P0.size()) {
          throw std::runtime_error("Error - density matrix is empty!\n");
        }
        // The atomic basis has no boundary reduction, so P0 already spans
        // the full (Ndummy) basis; slice out this element's functions.
        helfem::Matrix P(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            P(i,j)=P0(bf_ind[i],bf_ind[j]);

        // Non-polarized calculation.
        polarized=false;

        // Update density vector (real P * complex conj(bf)).
        PvA.noalias()=P*bf_re;  PvB.noalias()=P*bf_im;

        // Calculate density (arma::dot does not conjugate).
        rho=helfem::Matrix::Zero(1,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          rho(0,ip)=PvA.col(ip).dot(bf_re.col(ip))+PvB.col(ip).dot(bf_im.col(ip));

        // Calculate gradient
        if(do_grad) {
          grho=helfem::Matrix::Zero(3,wtot.size());
          sigma=helfem::Matrix::Zero(1,wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            // Calculate values
            double g_rad=grho(0,ip)=2.0*(PvA.col(ip).dot(bf_rho_re.col(ip))+PvB.col(ip).dot(bf_rho_im.col(ip)))/scale_r(ip);
            double g_th=grho(1,ip)=2.0*(PvA.col(ip).dot(bf_theta_re.col(ip))+PvB.col(ip).dot(bf_theta_im.col(ip)))/scale_theta(ip);
            double g_phi=grho(2,ip)=2.0*(PvA.col(ip).dot(bf_phi_re.col(ip))+PvB.col(ip).dot(bf_phi_im.col(ip)))/scale_phi(ip);
            // Compute sigma as well
            sigma(0,ip)=g_rad*g_rad + g_th*g_th + g_phi*g_phi;
          }
        }

        // Calculate laplacian and kinetic energy density
        if(do_tau || do_lapl) {
          // Adjust size of grid
          tau=helfem::Matrix::Zero(1,wtot.size());

          // Update helpers
          PvA_rho.noalias()=P*bf_rho_re;      PvB_rho.noalias()=P*bf_rho_im;
          PvA_theta.noalias()=P*bf_theta_re;  PvB_theta.noalias()=P*bf_theta_im;
          PvA_phi.noalias()=P*bf_phi_re;      PvB_phi.noalias()=P*bf_phi_im;

          // Calculate values
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
            // Gradient term
            double kinrho((PvA_rho.col(ip).dot(bf_rho_re.col(ip))+PvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2));
            double kintheta((PvA_theta.col(ip).dot(bf_theta_re.col(ip))+PvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2));
            double kinphi((PvA_phi.col(ip).dot(bf_phi_re.col(ip))+PvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2));
            double kin(kinrho + kintheta + kinphi);

            // Store values
            tau(0,ip)=0.5*kin;
          }

          if(do_lapl) {
            // Adjust size of grid
            lapl=helfem::Matrix::Zero(1,wtot.size());
            // Calculate values
            for(Eigen::Index ip=0;ip<wtot.size();ip++) {
              // Gradient term
              double kinrho((PvA_rho.col(ip).dot(bf_rho_re.col(ip))+PvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2));
              double kintheta((PvA_theta.col(ip).dot(bf_theta_re.col(ip))+PvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2));
              double kinphi((PvA_phi.col(ip).dot(bf_phi_re.col(ip))+PvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2));
              double kin(kinrho + kintheta + kinphi);
              // Laplacian term
              double lap(PvA.col(ip).dot(bf_lapl_re.col(ip))+PvB.col(ip).dot(bf_lapl_im.col(ip)));

              // Store values
              lapl(0,ip)=2.0*(kin + lap);
            }
          }
        }

        if(needs_current())
          set_current_density(current_density(PvA,PvB));
      }

      void DFTGridWorker::update_density(const helfem::Matrix & Pa0, const helfem::Matrix & Pb0) {
        if(!Pa0.size() || !Pb0.size()) {
          throw std::runtime_error("Error - density matrix is empty!\n");
        }

        // Polarized calculation.
        polarized=true;

        // Update density vector (atomic basis has no boundary reduction).
        helfem::Matrix Pa(bf_ind.size(), bf_ind.size());
        helfem::Matrix Pb(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            Pa(i,j)=Pa0(bf_ind[i],bf_ind[j]);
            Pb(i,j)=Pb0(bf_ind[i],bf_ind[j]);
          }

        PavA.noalias()=Pa*bf_re;  PavB.noalias()=Pa*bf_im;
        PbvA.noalias()=Pb*bf_re;  PbvB.noalias()=Pb*bf_im;

        // Calculate density (arma::dot does not conjugate).
        rho=helfem::Matrix::Zero(2,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++) {
          rho(0,ip)=PavA.col(ip).dot(bf_re.col(ip))+PavB.col(ip).dot(bf_im.col(ip));
          rho(1,ip)=PbvA.col(ip).dot(bf_re.col(ip))+PbvB.col(ip).dot(bf_im.col(ip));

          /*
            double na=compute_density(Pa0,*basp,grid[ip].r);
            double nb=compute_density(Pb0,*basp,grid[ip].r);
            if(fabs(da-na)>1e-6 || fabs(db-nb)>1e-6)
            printf("Density at point % .3f % .3f % .3f: %e vs %e, %e vs %e\n",grid[ip].r.x,grid[ip].r.y,grid[ip].r.z,da,na,db,nb);
          */
        }

        // Calculate gradient

        if(do_grad) {
          grho=helfem::Matrix::Zero(6,wtot.size());
          sigma=helfem::Matrix::Zero(3,wtot.size());
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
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
        if(do_tau || do_lapl) {
          // Adjust size of grid
          tau.resize(2,wtot.size());

          // Update helpers
          PavA_rho.noalias()=Pa*bf_rho_re;      PavB_rho.noalias()=Pa*bf_rho_im;
          PavA_theta.noalias()=Pa*bf_theta_re;  PavB_theta.noalias()=Pa*bf_theta_im;
          PavA_phi.noalias()=Pa*bf_phi_re;      PavB_phi.noalias()=Pa*bf_phi_im;

          PbvA_rho.noalias()=Pb*bf_rho_re;      PbvB_rho.noalias()=Pb*bf_rho_im;
          PbvA_theta.noalias()=Pb*bf_theta_re;  PbvB_theta.noalias()=Pb*bf_theta_im;
          PbvA_phi.noalias()=Pb*bf_phi_re;      PbvB_phi.noalias()=Pb*bf_phi_im;

          // Calculate values
          for(Eigen::Index ip=0;ip<wtot.size();ip++) {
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
          if(do_lapl) {
            // Adjust size of grid
            lapl=helfem::Matrix::Zero(2,wtot.size());
            // Calculate values
            for(Eigen::Index ip=0;ip<wtot.size();ip++) {
              // Gradient term
              double kinar=(PavA_rho.col(ip).dot(bf_rho_re.col(ip))+PavB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2);
              double kinath=(PavA_theta.col(ip).dot(bf_theta_re.col(ip))+PavB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2);
              double kinaphi=(PavA_phi.col(ip).dot(bf_phi_re.col(ip))+PavB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2);
              double kina(kinar + kinath + kinaphi);

              double kinbr=(PbvA_rho.col(ip).dot(bf_rho_re.col(ip))+PbvB_rho.col(ip).dot(bf_rho_im.col(ip)))/std::pow(scale_r(ip),2);
              double kinbth=(PbvA_theta.col(ip).dot(bf_theta_re.col(ip))+PbvB_theta.col(ip).dot(bf_theta_im.col(ip)))/std::pow(scale_theta(ip),2);
              double kinbphi=(PbvA_phi.col(ip).dot(bf_phi_re.col(ip))+PbvB_phi.col(ip).dot(bf_phi_im.col(ip)))/std::pow(scale_phi(ip),2);
              double kinb(kinbr + kinbth + kinbphi);

              // Laplacian term
              double lapa(PavA.col(ip).dot(bf_lapl_re.col(ip))+PavB.col(ip).dot(bf_lapl_im.col(ip)));
              double lapb(PbvA.col(ip).dot(bf_lapl_re.col(ip))+PbvB.col(ip).dot(bf_lapl_im.col(ip)));

              // Store values
              lapl(0,ip)=2.0*(kina + lapa);
              lapl(1,ip)=2.0*(kinb + lapb);
            }
          }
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

      double DFTGridWorker::compute_laplsum() const {
        double sum=0.0;
        if(lapl.cols() == wtot.size()) {
          if(!polarized) {
            for(Eigen::Index ip=0;ip<wtot.size();ip++)
              sum+=wtot(ip)*lapl(0,ip);
          } else {
            for(Eigen::Index ip=0;ip<wtot.size();ip++)
              sum+=wtot(ip)*(lapl(0,ip)+lapl(1,ip));
          }
        }

        return sum;
      }

      double DFTGridWorker::compute_Ekin() const {
        double ekin=0.0;

        if(do_tau) {
          if(!polarized) {
            for(Eigen::Index ip=0;ip<wtot.size();ip++)
              ekin+=wtot(ip)*tau(0,ip);
          } else {
            for(Eigen::Index ip=0;ip<wtot.size();ip++)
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

      // compute_xc, eval_Exc: inherited from
      // helfem::dftgrid_common::DFTGridWorkerBase.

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

      void DFTGridWorker::eval_Fxc(helfem::Matrix & Ho) const {
        if(polarized) {
          throw std::runtime_error("Refusing to compute restricted Fock matrix with unrestricted density.\n");
        }

        // Work matrix
        helfem::Matrix H=helfem::Matrix::Zero(bf_ind.size(),bf_ind.size());

        {
          // LDA potential
          helfem::Vector vrho=vxc.row(0).transpose();
          // Multiply weights into potential
          vrho=vrho.array()*wtot.array();
          // Increment matrix
          helfem::dftgrid_common::increment_lda_split(H,vrho,bf_re,bf_im);
        }

        if(do_gga) {
          // vgrad is the vector coefficient of the basis-function
          // gradient pair, already assembled from vsigma (ground state)
          // or from the kernel chain rule (response).
          helfem::Matrix gr=vgrad.topRows(3).transpose();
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

        if(do_mgga_t || do_mgga_l) {
          helfem::Vector vtl=helfem::Vector::Zero(wtot.size());
          if(do_mgga_t)
            vtl += 0.5*vtau.row(0).transpose();
          if(do_mgga_l)
            vtl += 2.0*vlapl.row(0).transpose();
          vtl=vtl.array()*wtot.array();

          helfem::Vector vtl_r=vtl.array()*inv_scale_r2.array();
          helfem::Vector vtl_th=vtl.array()*inv_scale_theta2.array();
          helfem::Vector vtl_phi=vtl.array()*inv_scale_phi2.array();
          helfem::dftgrid_common::increment_lda_split(H,vtl_r,bf_rho_re,bf_rho_im);
          helfem::dftgrid_common::increment_lda_split(H,vtl_th,bf_theta_re,bf_theta_im);
          helfem::dftgrid_common::increment_lda_split(H,vtl_phi,bf_phi_re,bf_phi_im);
        }
        if(do_mgga_l) {
          helfem::Vector vl=vlapl.row(0).transpose().array()*wtot.array();
          helfem::dftgrid_common::increment_mgga_lapl_split(H,vl,bf_re,bf_im,bf_lapl_re,bf_lapl_im);
        }

        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            Ho(bf_ind[i],bf_ind[j])+=H(i,j);
      }

      void DFTGridWorker::eval_Fxc(helfem::Matrix & Hao, helfem::Matrix & Hbo, bool beta) const {
        if(!polarized) {
          throw std::runtime_error("Refusing to compute unrestricted Fock matrix with restricted density.\n");
        }

        helfem::Matrix Ha=helfem::Matrix::Zero(bf_ind.size(),bf_ind.size());
        helfem::Matrix Hb;
        if(beta)
          Hb=helfem::Matrix::Zero(bf_ind.size(),bf_ind.size());

        {
          // LDA potential
          helfem::Vector vrhoa=vxc.row(0).transpose();
          // Multiply weights into potential
          vrhoa=vrhoa.array()*wtot.array();
          // Increment matrix
          helfem::dftgrid_common::increment_lda_split(Ha,vrhoa,bf_re,bf_im);

          if(beta) {
            helfem::Vector vrhob=vxc.row(1).transpose();
            vrhob=vrhob.array()*wtot.array();
            helfem::dftgrid_common::increment_lda_split(Hb,vrhob,bf_re,bf_im);
          }
        }
        if(!Ha.allFinite() || (beta && !Hb.allFinite()))
          //throw std::logic_error("NaN encountered!\n");
          fprintf(stderr,"NaN in Hamiltonian!\n");

        if(do_gga) {
          helfem::Matrix gr_a=vgrad.topRows(3).transpose();
          for(Eigen::Index i=0;i<gr_a.rows();i++) {
            gr_a(i,0)*=wtot(i)/scale_r(i);
            gr_a(i,1)*=wtot(i)/scale_theta(i);
            gr_a(i,2)*=wtot(i)/scale_phi(i);
          }
          // Increment matrix
          increment_gga_split(Ha,gr_a,bf_re,bf_im,{&bf_rho_re,&bf_theta_re,&bf_phi_re},{&bf_rho_im,&bf_theta_im,&bf_phi_im});

          if(beta) {
            helfem::Matrix gr_b=vgrad.bottomRows(3).transpose();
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


        if(do_mgga_t || do_mgga_l) {
          helfem::Vector vtl_a=helfem::Vector::Zero(wtot.size());
          if(do_mgga_t)
            vtl_a += 0.5*vtau.row(0).transpose();
          if(do_mgga_l)
            vtl_a += 2.0*vlapl.row(0).transpose();
          vtl_a=vtl_a.array()*wtot.array();

          helfem::Vector vtl_a_r=vtl_a.array()*inv_scale_r2.array();
          helfem::Vector vtl_a_th=vtl_a.array()*inv_scale_theta2.array();
          helfem::Vector vtl_a_phi=vtl_a.array()*inv_scale_phi2.array();
          helfem::dftgrid_common::increment_lda_split(Ha,vtl_a_r,bf_rho_re,bf_rho_im);
          helfem::dftgrid_common::increment_lda_split(Ha,vtl_a_th,bf_theta_re,bf_theta_im);
          helfem::dftgrid_common::increment_lda_split(Ha,vtl_a_phi,bf_phi_re,bf_phi_im);
          if(beta) {
            helfem::Vector vtl_b=helfem::Vector::Zero(wtot.size());
            if(do_mgga_t)
              vtl_b += 0.5*vtau.row(1).transpose();
            if(do_mgga_l)
              vtl_b += 2.0*vlapl.row(1).transpose();
            vtl_b=vtl_b.array()*wtot.array();

            helfem::Vector vtl_b_r=vtl_b.array()*inv_scale_r2.array();
            helfem::Vector vtl_b_th=vtl_b.array()*inv_scale_theta2.array();
            helfem::Vector vtl_b_phi=vtl_b.array()*inv_scale_phi2.array();
            helfem::dftgrid_common::increment_lda_split(Hb,vtl_b_r,bf_rho_re,bf_rho_im);
            helfem::dftgrid_common::increment_lda_split(Hb,vtl_b_th,bf_theta_re,bf_theta_im);
            helfem::dftgrid_common::increment_lda_split(Hb,vtl_b_phi,bf_phi_re,bf_phi_im);
          }
        }
        if(do_mgga_l) {
          helfem::Vector vl_a=vlapl.row(0).transpose().array()*wtot.array();
          helfem::Vector vl_b=vlapl.row(1).transpose().array()*wtot.array();
          helfem::dftgrid_common::increment_mgga_lapl_split(Ha,vl_a,bf_re,bf_im,bf_lapl_re,bf_lapl_im);
          helfem::dftgrid_common::increment_mgga_lapl_split(Hb,vl_b,bf_re,bf_im,bf_lapl_re,bf_lapl_im);
        }

        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            Hao(bf_ind[i],bf_ind[j])+=Ha(i,j);
        if(beta)
          for(size_t i=0;i<bf_ind.size();i++)
            for(size_t j=0;j<bf_ind.size();j++)
              Hbo(bf_ind[i],bf_ind[j])+=Hb(i,j);
      }

      // check_grad_tau_lapl, grad_tau_lapl, set_grad_tau_lapl:
      // inherited from helfem::dftgrid_common::DFTGridWorkerBase.

      void DFTGridWorker::compute_bf(size_t iel) {
        // Update function list
        bf_ind=basp->bf_list(iel);
        const Eigen::Index nbf=(Eigen::Index) bf_ind.size();

        // Get radii and radial weights
        helfem::Vector r(basp->r(iel));
        helfem::Vector wrad(basp->wrad(iel));
        const Eigen::Index nrad=wrad.size();
        const Eigen::Index nang=wang.size();
        const Eigen::Index npts=nrad*nang;

        scale_r=helfem::Vector::Ones(npts);
        scale_theta.resize(npts);
        scale_phi.resize(npts);
        wtot.resize(npts);
        for(Eigen::Index ia=0;ia<nang;ia++) {
          const double s = sth(ia);
          const double wa = wang(ia);
          for(Eigen::Index ir=0;ir<nrad;ir++) {
            const Eigen::Index idx = ia*nrad + ir;
            const double ri = r(ir);
            scale_theta(idx) = ri;
            scale_phi(idx)   = ri * s;
            wtot(idx)        = wa * wrad(ir) * ri * ri;
          }
        }
        inv_scale_r2 = helfem::Vector::Ones(npts);
        inv_scale_theta2 = scale_theta.array().square().inverse();
        inv_scale_phi2 = scale_phi.array().square().inverse();

        const bool need_df = do_grad || do_lapl;
        if(!cache_valid || iel != cached_iel ||
           (need_df && !cached_do_grad) || (do_lapl && !cached_do_lapl)) {
          rad_f = basp->radial().bf(iel);
          cached_do_grad = need_df;
          cached_do_lapl = do_lapl;
          if(need_df)
            rad_df = basp->radial().df(iel);
          if(do_lapl)
            rad_lf = basp->radial().lf(iel);
          cached_iel = iel;
          cache_valid = true;
        }

        const Eigen::Index nsh = sph_re.rows();
        const Eigen::Index Nr  = rad_f.cols();
        if(nsh * Nr != nbf) {
          std::ostringstream oss;
          oss << "Mismatch! Have " << nbf << " basis function indices but "
              << (nsh * Nr) << " basis functions!\n";
          throw std::logic_error(oss.str());
        }

        bf_re.resize(nbf, npts);
        bf_im.resize(nbf, npts);
        if(do_grad) {
          bf_rho_re.resize(nbf, npts);   bf_rho_im.resize(nbf, npts);
          bf_theta_re.resize(nbf, npts); bf_theta_im.resize(nbf, npts);
          bf_phi_re.resize(nbf, npts);   bf_phi_im.resize(nbf, npts);
        }
        if(do_lapl) {
          bf_lapl_re.resize(nbf, npts);  bf_lapl_im.resize(nbf, npts);
        }

        const helfem::Matrix rad_fT = rad_f.transpose();
        const helfem::Matrix rad_dfT = do_grad ? helfem::Matrix(rad_df.transpose()) : helfem::Matrix();

        for(Eigen::Index ia=0;ia<nang;ia++) {
          const Eigen::Index col0 = ia * nrad;
          for(Eigen::Index ish=0;ish<nsh;ish++) {
            const Eigen::Index row0 = ish * Nr;
            const double sr = sph_re(ish, ia);
            const double si = sph_im(ish, ia);
            bf_re.block(row0, col0, Nr, nrad).noalias() = sr * rad_fT;
            bf_im.block(row0, col0, Nr, nrad).noalias() = si * rad_fT;
            if(do_grad) {
              bf_rho_re.block(row0, col0, Nr, nrad).noalias()   = sr * rad_dfT;
              bf_rho_im.block(row0, col0, Nr, nrad).noalias()   = si * rad_dfT;
              bf_theta_re.block(row0, col0, Nr, nrad).noalias() = dsph_th_re(ish, ia) * rad_fT;
              bf_theta_im.block(row0, col0, Nr, nrad).noalias() = dsph_th_im(ish, ia) * rad_fT;
              bf_phi_re.block(row0, col0, Nr, nrad).noalias()   = dsph_phi_re(ish, ia) * rad_fT;
              bf_phi_im.block(row0, col0, Nr, nrad).noalias()   = dsph_phi_im(ish, ia) * rad_fT;
            }
            if(do_lapl) {
              const double ll1 = double(lval_(ish) * (lval_(ish) + 1));
              for(Eigen::Index ir=0;ir<nrad;ir++) {
                const double ri = r(ir);
                const double inv_r = 1.0 / ri;
                const double inv_r2 = inv_r * inv_r;
                for(Eigen::Index j=0;j<Nr;j++) {
                  const double lrad = rad_lf(ir, j) + 2.0 * rad_df(ir, j) * inv_r - ll1 * rad_f(ir, j) * inv_r2;
                  bf_lapl_re(row0 + j, col0 + ir) = sr * lrad;
                  bf_lapl_im(row0 + j, col0 + ir) = si * lrad;
                }
              }
            }
          }
        }
      }

      void DFTGridWorker::compute_bf(size_t iel, size_t irad) {
        bf_ind=basp->bf_list(iel);
        const Eigen::Index nbf=(Eigen::Index) bf_ind.size();

        const double r0    = basp->r(iel)(irad);
        const double wrad0 = basp->wrad(iel)(irad);
        const Eigen::Index nang = wang.size();
        const double inv_r0 = 1.0 / r0;
        const double inv_r02 = inv_r0 * inv_r0;
        const double wr_r2 = wrad0 * r0 * r0;

        scale_r = helfem::Vector::Ones(nang);
        scale_theta = helfem::Vector::Constant(nang, r0);
        scale_phi = r0 * sth;
        inv_scale_r2 = helfem::Vector::Ones(nang);
        inv_scale_theta2 = helfem::Vector::Constant(nang, inv_r02);
        inv_scale_phi2 = scale_phi.array().square().inverse();
        wtot = wr_r2 * wang;

        const bool need_df = do_grad || do_lapl;
        if(!cache_valid || iel != cached_iel ||
           (need_df && !cached_do_grad) || (do_lapl && !cached_do_lapl)) {
          rad_f = basp->radial().bf(iel);
          cached_do_grad = need_df;
          cached_do_lapl = do_lapl;
          if(need_df)
            rad_df = basp->radial().df(iel);
          if(do_lapl)
            rad_lf = basp->radial().lf(iel);
          cached_iel = iel;
          cache_valid = true;
        }

        const Eigen::Index nsh = sph_re.rows();
        const Eigen::Index Nr  = rad_f.cols();
        if(nsh * Nr != nbf) {
          std::ostringstream oss;
          oss << "Mismatch! Have " << nbf << " basis function indices but "
              << (nsh * Nr) << " basis functions!\n";
          throw std::logic_error(oss.str());
        }

        bf_re.resize(nbf, nang);
        bf_im.resize(nbf, nang);
        for(Eigen::Index ish=0;ish<nsh;ish++) {
          const auto sr = sph_re.row(ish);
          const auto si = sph_im.row(ish);
          for(Eigen::Index j=0;j<Nr;j++) {
            const Eigen::Index row = ish * Nr + j;
            const double f = rad_f(irad, j);
            bf_re.row(row) = f * sr;
            bf_im.row(row) = f * si;
          }
        }
        if(do_grad) {
          bf_rho_re.resize(nbf, nang);   bf_rho_im.resize(nbf, nang);
          bf_theta_re.resize(nbf, nang); bf_theta_im.resize(nbf, nang);
          bf_phi_re.resize(nbf, nang);   bf_phi_im.resize(nbf, nang);
          for(Eigen::Index ish=0;ish<nsh;ish++) {
            const auto sr  = sph_re.row(ish);
            const auto si  = sph_im.row(ish);
            const auto dtr = dsph_th_re.row(ish);
            const auto dti = dsph_th_im.row(ish);
            const auto dpr = dsph_phi_re.row(ish);
            const auto dpi = dsph_phi_im.row(ish);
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
        if(do_lapl) {
          bf_lapl_re.resize(nbf, nang);
          bf_lapl_im.resize(nbf, nang);
          for(Eigen::Index ish=0;ish<nsh;ish++) {
            const auto sr = sph_re.row(ish);
            const auto si = sph_im.row(ish);
            const double ll1 = double(lval_(ish) * (lval_(ish) + 1));
            for(Eigen::Index j=0;j<Nr;j++) {
              const Eigen::Index row = ish * Nr + j;
              const double lrad = rad_lf(irad, j) + 2.0 * rad_df(irad, j) * inv_r0
                                - ll1 * rad_f(irad, j) * inv_r02;
              bf_lapl_re.row(row) = lrad * sr;
              bf_lapl_im.row(row) = lrad * si;
            }
          }
        }
      }

      DFTGrid::DFTGrid() {
      }

      DFTGrid::DFTGrid(const helfem::atomic::basis::TwoDBasis * basp_, int lang_, int mang_) : basp(basp_), lang(lang_), mang(mang_) {
        helfem::Vector cth, phi, wang;
        helfem::angular::angular_chebyshev(lang,mang,cth,phi,wang);
        if(helfem::verbose)
          printf("DFT angular grid of order l=%i m=%i has %i points\n",lang,mang,(int) wang.size());
      }

      DFTGrid::~DFTGrid() {
      }

      helfem::Matrix DFTGridWorker::eval_density(const helfem::Matrix & dP0) const {
        // The same contraction update_density performs, on a different
        // density matrix and without touching any member state: the
        // response needs the perturbation's density while the worker
        // still holds the reference's.
        helfem::Matrix dP(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            dP(i,j)=dP0(bf_ind[i],bf_ind[j]);

        const helfem::Matrix dPvA(dP*bf_re), dPvB(dP*bf_im);
        helfem::Matrix drho=helfem::Matrix::Zero(1,wtot.size());
        for(Eigen::Index ip=0;ip<wtot.size();ip++)
          drho(0,ip)=dPvA.col(ip).dot(bf_re.col(ip))+dPvB.col(ip).dot(bf_im.col(ip));
        return drho;
      }

      helfem::Matrix DFTGridWorker::eval_density(const helfem::Matrix & dPa0, const helfem::Matrix & dPb0) const {
        helfem::Matrix dPa(bf_ind.size(), bf_ind.size()), dPb(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            dPa(i,j)=dPa0(bf_ind[i],bf_ind[j]);
            dPb(i,j)=dPb0(bf_ind[i],bf_ind[j]);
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


      void DFTGridWorker::eval_response_fields(const helfem::Matrix & dP0,
                                               helfem::Matrix & drho,
                                               helfem::Matrix & dgrho,
                                               helfem::Matrix & dtau,
                                               helfem::Matrix & djp) const {
        // The perturbed fields are the SAME bilinear forms in the density
        // matrix as the reference ones in update_density; only the matrix
        // differs. Keeping the two in step is what makes the response
        // kernel exact, so this mirrors that code deliberately -- the
        // 1/scale_* of every gradient component and the 1/scale_*^2 of
        // every kinetic term included.
        helfem::Matrix dP(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++)
            dP(i,j)=dP0(bf_ind[i],bf_ind[j]);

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

      void DFTGridWorker::eval_response_fields(const helfem::Matrix & dPa0,
                                               const helfem::Matrix & dPb0,
                                               helfem::Matrix & drho,
                                               helfem::Matrix & dgrho,
                                               helfem::Matrix & dtau,
                                               helfem::Matrix & djp) const {
        helfem::Matrix dPa(bf_ind.size(), bf_ind.size()), dPb(bf_ind.size(), bf_ind.size());
        for(size_t i=0;i<bf_ind.size();i++)
          for(size_t j=0;j<bf_ind.size();j++) {
            dPa(i,j)=dPa0(bf_ind[i],bf_ind[j]);
            dPb(i,j)=dPb0(bf_ind[i],bf_ind[j]);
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

      static std::vector<std::pair<size_t, size_t>>
      grid_tasks(const helfem::atomic::basis::TwoDBasis * basp) {
        std::vector<std::pair<size_t, size_t>> tasks;
        for (size_t iel = 0; iel < basp->rad_Nel(); iel++)
          for (size_t irad = 0; irad < (size_t) basp->r(iel).size(); irad++)
            tasks.push_back({iel, irad});
        return tasks;
      }

      void DFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & P, helfem::Matrix & H, double & Exc, double & Nel, double & Ekin, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/false, /*allow_laplacian=*/true);
        // Eigen throughout; the worker now consumes/produces Eigen matrices.
        const Eigen::Index nbf = P.rows();
        H=helfem::Matrix::Zero(nbf, nbf);

        const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
        std::vector<helfem::Matrix> Hpart(nthread);
        std::vector<double> excp(nthread, 0.0), ekinp(nthread, 0.0), nelp(nthread, 0.0), laplp(nthread, 0.0);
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
            Hpart[tid] = helfem::Matrix::Zero(nbf, nbf);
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
          for(long it=0;it<(long) tasks.size();it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              DFTGridWorker & grid = *gridp;
              helfem::Matrix & Hloc = Hpart[tid];
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(P);
              nelp[tid]+=grid.compute_Nel();
              ekinp[tid]+=grid.compute_Ekin();
              laplp[tid]+=grid.compute_laplsum();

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

        double exc=0.0, ekin=0.0, nel=0.0, lapl=0.0;
        for (int t = 0; t < nthread; t++) {
          exc += excp[t]; ekin += ekinp[t]; nel += nelp[t]; lapl += laplp[t];
          if (Hpart[t].size()) H += Hpart[t];
        }

        // Save outputs
        Exc=exc;
        Ekin=ekin;
        Nel=nel;

        if(helfem::verbose)
          printf("Integral over laplacian %e\n",lapl);
      }

      void DFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & Pa, const helfem::Matrix & Pb, helfem::Matrix & Ha, helfem::Matrix & Hb, double & Exc, double & Nel, double & Ekin, bool beta, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/false, /*allow_laplacian=*/true);
        // Eigen throughout; the worker now consumes/produces Eigen matrices.
        const Eigen::Index nbf = Pa.rows();
        Ha=helfem::Matrix::Zero(nbf, nbf);
        Hb=helfem::Matrix::Zero(nbf, nbf);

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
            Hapart[tid] = helfem::Matrix::Zero(nbf, nbf);
            Hbpart[tid] = helfem::Matrix::Zero(nbf, nbf);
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
          for(long it=0;it<(long) tasks.size();it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              DFTGridWorker & grid = *gridp;
              helfem::Matrix & Haloc = Hapart[tid];
              helfem::Matrix & Hbloc = Hbpart[tid];
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(Pa,Pb);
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

        double exc=0.0, ekin=0.0, nel=0.0;
        for (int t = 0; t < nthread; t++) {
          exc += excp[t]; ekin += ekinp[t]; nel += nelp[t];
          if (Hapart[t].size()) { Ha += Hapart[t]; Hb += Hbpart[t]; }
        }

        // Save outputs
        Exc=exc;
        Ekin=ekin;
        Nel=nel;
      }

      void DFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & P, const std::vector<helfem::Matrix> & dP, std::vector<helfem::Matrix> & dH, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/true, /*allow_laplacian=*/true);
        const Eigen::Index nbf = P.rows();
        const size_t nt = dP.size();
        dH.assign(nt, helfem::Matrix::Zero(nbf, nbf));
        if(dP.empty())
          return;
        for(size_t ip=0;ip<nt;ip++)
          if(dP[ip].rows()!=P.rows() || dP[ip].cols()!=P.cols())
            throw std::logic_error("Perturbation has a different shape than the reference density.\n");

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
            dHpart[tid].assign(nt, helfem::Matrix::Zero(nbf, nbf));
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
          for(long it=0;it<(long) tasks.size();it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              DFTGridWorker & grid = *gridp;
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(P);
              grid.init_xc();
              grid.init_fxc();
              if(x_func>0)
                grid.compute_vxc_fxc(x_func, x_pars, thr);
              if(c_func>0)
                grid.compute_vxc_fxc(c_func, c_pars, thr);
              for(size_t ip=0; ip<nt; ip++) {
                helfem::Matrix drho, dgrho, dtau, djp;
                grid.eval_response_fields(dP[ip], drho, dgrho, dtau, djp);
                if(check_dfields) {
                  std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_atom)
#endif
                  {
                    try {
                      grid.check_response_fields(P, dP[ip], drho, dgrho, dtau, djp);
                    } catch (...) {
                      crit_eptr = std::current_exception();
                    }
                  }
                  if (crit_eptr) std::rethrow_exception(crit_eptr);
                  grid.update_density(P);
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

        if(getenv("HELFEM_CHECK_DFOCK")) {
          // The response Fock matrix must equal a central difference of
          // the ground-state one: dF = [F(P + h dP) - F(P - h dP)]/2h.
          // This tests the whole response path -- kernel, channels and
          // assembly -- against machinery already known to be correct,
          // which the field check alone cannot do.
          double worst = 0.0, scale = 0.0;
          for(size_t ip=0; ip<dP.size(); ip++) {
            // Scale the step to the perturbation. The directions handed
            // down are Krylov vectors of arbitrary norm, and a fixed step
            // on a large one leaves an O(h^2 |dP|^3) truncation that
            // swamps the thing being measured -- an exact LDA kernel
            // reported 2.6e-5 that way, which is not a kernel error at all.
            const double h = 1e-5/std::max(1.0, dP[ip].cwiseAbs().maxCoeff());
            helfem::Matrix Hp, Hm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P + h*dP[ip]), Hp, e, n, k, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P - h*dP[ip]), Hm, e, n, k, thr);
            const helfem::Matrix fd = (Hp-Hm)/(2*h);
            worst = std::max(worst, (dH[ip]-fd).cwiseAbs().maxCoeff());
            scale = std::max(scale, fd.cwiseAbs().maxCoeff());
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst/std::max(1e-30, scale));
        }
      }

      void DFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars, const helfem::Matrix & Pa, const helfem::Matrix & Pb, const std::vector<helfem::Matrix> & dPa, const std::vector<helfem::Matrix> & dPb, std::vector<helfem::Matrix> & dHa, std::vector<helfem::Matrix> & dHb, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/true, /*allow_laplacian=*/true);
        const Eigen::Index nbf = Pa.rows();
        const size_t nt = dPa.size();
        dHa.assign(nt, helfem::Matrix::Zero(nbf, nbf));
        dHb.assign(nt, helfem::Matrix::Zero(nbf, nbf));
        if(dPa.empty())
          return;
        if(dPb.size()!=dPa.size())
          throw std::logic_error("Got a different number of alpha and beta perturbations.\n");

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
            dHapart[tid].assign(nt, helfem::Matrix::Zero(nbf, nbf));
            dHbpart[tid].assign(nt, helfem::Matrix::Zero(nbf, nbf));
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
          for(long it=0;it<(long) tasks.size();it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              DFTGridWorker & grid = *gridp;
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(Pa,Pb);
              grid.init_xc();
              grid.init_fxc();
              if(x_func>0)
                grid.compute_vxc_fxc(x_func, x_pars, thr);
              if(c_func>0)
                grid.compute_vxc_fxc(c_func, c_pars, thr);
              for(size_t ip=0; ip<nt; ip++) {
                helfem::Matrix drho, dgrho, dtau, djp;
                grid.eval_response_fields(dPa[ip], dPb[ip], drho, dgrho, dtau, djp);
                if(check_dfields) {
                  std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_atom)
#endif
                  {
                    try {
                      grid.check_response_fields(Pa, Pb, dPa[ip], dPb[ip],
                                                 drho, dgrho, dtau, djp);
                    } catch (...) {
                      crit_eptr = std::current_exception();
                    }
                  }
                  if (crit_eptr) std::rethrow_exception(crit_eptr);
                  grid.update_density(Pa,Pb);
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
        if(getenv("HELFEM_CHECK_DFOCK")) {
          double worst = 0.0, scale = 0.0;
          for(size_t ip=0; ip<dPa.size(); ip++) {
            // See the restricted overload: the step is scaled to the
            // perturbation so that its own truncation stays below the
            // kernel error being looked for.
            const double h = 1e-5/std::max({1.0, dPa[ip].cwiseAbs().maxCoeff(),
                                             dPb[ip].cwiseAbs().maxCoeff()});
            helfem::Matrix Hap, Ham, Hbp, Hbm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars,
                     helfem::Matrix(Pa + h*dPa[ip]), helfem::Matrix(Pb + h*dPb[ip]),
                     Hap, Hbp, e, n, k, true, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars,
                     helfem::Matrix(Pa - h*dPa[ip]), helfem::Matrix(Pb - h*dPb[ip]),
                     Ham, Hbm, e, n, k, true, thr);
            const helfem::Matrix fda = (Hap-Ham)/(2*h), fdb = (Hbp-Hbm)/(2*h);
            worst = std::max(worst, (dHa[ip]-fda).cwiseAbs().maxCoeff());
            worst = std::max(worst, (dHb[ip]-fdb).cwiseAbs().maxCoeff());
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
