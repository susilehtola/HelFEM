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
#include "basis.h"
#include <helfem/helfem.h>
#include "quadrature.h"
#include "converge_block.h"
#include <helfem/PolynomialBasis.h>
#include <helfem/chebyshev.h>
#include <helfem/lobatto.h>
#include <Eigen/Eigenvalues>
#include "../general/angular_index_helpers.h"
#include <cstring>
#include <limits>
#include <unordered_map>
#include "../legendre/Legendre.h"
#include "../general/spherical_harmonics.h"
#include "../general/gaunt.h"
#include "../general/gsz.h"
#include "utils.h"
#include "../general/timer.h"
#include "../general/scf_helpers.h"
#include <algorithm>
#include <sstream>
#include <string>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <complex>
#include <limits>
#include <map>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace helfem {
  namespace diatomic {
    namespace basis {

      // Adaptive quadrature: see converge_block.h.
      using detail::converge_block;
      using detail::twoe_nmax;
      using detail::CapReport;

      RadialBasis::RadialBasis() {
      }

      RadialBasis::RadialBasis(const polynomial_basis::FiniteElementBasis & fem, int n_quad) : fem_(fem) {
        // Get quadrature rule
        chebyshev::chebyshev<double>(n_quad,xq_,wq_);
        for(Eigen::Index i=0;i<xq_.size();i++) {
          if(!std::isfinite(xq_[i]))
            printf("xq_[%i]=%e\n",(int) i, xq_[i]);
          if(!std::isfinite(wq_[i]))
            printf("wq_[%i]=%e\n",(int) i, wq_[i]);
        }
      }

      RadialBasis::~RadialBasis() {
      }

      int RadialBasis::nquad() const {
        return (int) xq_.size();
      }

      helfem::Vector RadialBasis::bval() const {
        return fem_.bval();
      }

      int RadialBasis::poly_id() const {
        return fem_.poly_id();
      }

      int RadialBasis::poly_nnodes() const {
        return fem_.poly_nnodes();
      }

      size_t RadialBasis::Nel() const {
        // Number of elements is
        return fem_.nelem();
      }

      size_t RadialBasis::Nbf() const {
        // Number of basis functions is Nbf*Nel - (Nel-1)*Noverlap - Noverlap
        return fem_.nbf();
      }

      size_t RadialBasis::Nprim(size_t iel) const {
	return fem_.nprim(iel);
      }

      size_t RadialBasis::max_Nprim() const {
        return fem_.max_nprim();
      }

      void RadialBasis::idx(size_t iel, size_t & ifirst, size_t & ilast) const {
        fem_.idx(iel, ifirst, ilast);
      }

      helfem::Matrix RadialBasis::radial_integral(int m, int n) const {
        std::function<double(double)> chsh;
        if(m!=0 && n!=0) {
          chsh = [m, n](double mu) { return std::pow(std::sinh(mu), m)*std::pow(std::cosh(mu), n); };
        } else if(m!=0 && n==0) {
          chsh = [m](double mu) { return std::pow(std::sinh(mu), m); };
        } else if(m==0 && n!=0) {
          chsh = [n](double mu) { return std::pow(std::cosh(mu), n); };
        }
        // Auto-converging: refine the quadrature order until the block is
        // stable to eps(double), so accuracy follows the FP type instead of
        // the caller's --nquad. The sinh/cosh weight is entire, so the
        // polynomial-exact Gauss-Lobatto rule converges geometrically (see
        // the family note atop converge_block) and no seed fallback is
        // needed.
        // Name the (m, n) in the warning. Every weight used to report as a
        // bare "radial_integral", so a cap could not be traced to its
        // integrand: a warning raised by kinetic()'s divergent (-1,0) block was
        // indistinguishable from one raised by, say, quadrupole_zz()'s (1,4),
        // which converges to machine precision even across a 1e18 dynamic
        // range. The label is what makes the report actionable.
        const std::string label = "radial_integral(" + std::to_string(m) + ","
                                  + std::to_string(n) + ")";
        return converge_block(
            [&](int nq) {
              helfem::Vector x, w;
              lobatto::lobatto_compute<double>(nq, x, w);
              return fem_.matrix_element(false, false, x, w, chsh);
            },
            std::max((int) xq_.size(), 5), label.c_str(), nullptr, false,
            // m < 0 is radial_integral(-1,0), the m^2/sinh^2 centrifugal
            // term. 1/sinh(mu) diverges logarithmically at mu=0, so the row
            // and column of the basis function that is non-zero there never
            // converge -- and that function is exactly the one dropped from
            // every m != 0 shell (see Nbf()), which is the only consumer.
            // Converge the rest of the block on its own merits.
            (m < 0) ? 1 : 0);
      }

      helfem::Matrix RadialBasis::overlap(const RadialBasis & rh, int n) const {
        // Find element pairs that share any mu range (independent of the
        // quadrature order).
        std::vector<std::vector<size_t>> overlap(fem_.nelem());
        for(size_t iel=0;iel<fem_.nelem();iel++) {
          double istart(fem_.element_begin(iel));
          double iend(fem_.element_end(iel));
          for(size_t jel=0;jel<rh.fem_.nelem();jel++) {
            double jstart(rh.fem_.element_begin(jel));
            double jend(rh.fem_.element_end(jel));
            if((jstart >= istart && jstart<iend) || (istart >= jstart && istart < jend))
              overlap[iel].push_back(jel);
          }
        }

        // Auto-converging projection: refine the quadrature order until the
        // whole (Nbf x rh.Nbf) block is stable to eps(double), so the accuracy
        // follows the FP type rather than either basis's --nquad. Seeded from
        // the finer of the two bases. The integrand (polynomials x the entire
        // sinh cosh^n weight) is analytic, so the Gauss-Lobatto rule converges
        // geometrically (see the family note atop converge_block).
        return converge_block(
            [&](int nq) {
              helfem::Vector xproj, wproj;
              lobatto::lobatto_compute<double>(nq, xproj, wproj);

              helfem::Matrix S(helfem::Matrix::Zero(Nbf(), rh.Nbf()));
              for(size_t iel=0;iel<fem_.nelem();iel++) {
                for(size_t jj=0;jj<overlap[iel].size();jj++) {
                  size_t jel=overlap[iel][jj];
                  // FE-side element ranges.
                  double imin(fem_.element_begin(iel));
                  double imax(fem_.element_end(iel));
                  double jmin(rh.fem_.element_begin(jel));
                  double jmax(rh.fem_.element_end(jel));
                  // Shared range.
                  double intstart(std::max(imin, jmin));
                  double intend(std::min(imax, jmax));
                  double intmid(0.5*(intend+intstart));
                  double intlen(0.5*(intend-intstart));

                  // The Lobatto rule includes x = +-1, whose mapped image
                  // intmid +- intlen can round a few ulps past the exact
                  // interval ends and trip eval_prim's bounds check; clamp
                  // to the interval, whose ends are exact element
                  // boundaries of one basis and interior to the other.
                  helfem::Vector mu((intmid*helfem::Vector::Ones(xproj.size())+intlen*xproj)
                                        .cwiseMax(intstart).cwiseMin(intend));
                  helfem::Vector xi(fem_.eval_prim(mu, iel));
                  helfem::Vector xj(rh.fem_.eval_prim(mu, jel));

                  size_t ifirst, ilast;
                  idx(iel, ifirst, ilast);
                  size_t jfirst, jlast;
                  rh.idx(jel, jfirst, jlast);

                  helfem::Vector wtot(wproj*intlen);
                  wtot.array() *= mu.array().sinh();
                  if(n!=0) wtot.array() *= mu.array().cosh().pow((double) n);
                  helfem::Matrix ibf(fem_.eval_dnf(xi, 0, iel));
                  helfem::Matrix jbf(rh.fem_.eval_dnf(xj, 0, jel));
                  helfem::Matrix s(ibf.transpose()*wtot.asDiagonal()*jbf);
                  S.block(ifirst, jfirst, ilast-ifirst+1, jlast-jfirst+1) += s;
                }
              }
              return S;
            },
            std::max({(int) xq_.size(), (int) rh.xq_.size(), 5}), "overlap");
      }

      helfem::Matrix RadialBasis::Plm_integral(int k, size_t iel, int L, int M, quadrature::MLegendreCache & leg) const {
        std::function<double(double)> Plm;
        if(k!=0) {
          Plm = [&leg, k, L](double mu) { return std::sinh(mu)*std::pow(std::cosh(mu), k)*leg.P(L,std::cosh(mu)); };
        } else {
          Plm = [&leg, L](double mu) { return std::sinh(mu)*leg.P(L,std::cosh(mu)); };
        }
        // Auto-converging disjoint (cross-element) 2e integral. The Gauss-
        // Chebyshev order is refined until the block is stable, so the accuracy
        // follows the FP type instead of the caller's --nquad. We keep the
        // Gauss-Chebyshev rule (not the FE's Gauss-Lobatto auto-overload)
        // deliberately: over the element that touches mu=0 the companion Q_L
        // weight is singular there (Q_L(1)=+inf), and Chebyshev's endpoint
        // clustering handles that far better than Lobatto's endpoint nodes.
        // converge_block carries the roundoff-floor stall that lets that
        // element converge quietly rather than grind to the order cap.
        return converge_block(
            [&](int n) {
              helfem::Vector x, w;
              chebyshev::chebyshev<double>(n, x, w);
              return fem_.matrix_element(iel, false, false, x, w, Plm);
            },
            std::max((int) xq_.size(), 5), "Plm_integral", nullptr, true);
      }

      helfem::Matrix RadialBasis::Qlm_integral(int k, size_t iel, int L, int M, quadrature::MLegendreCache & leg) const {
        std::function<double(double)> Qlm;
        if(k!=0) {
          Qlm = [&leg, k, L](double mu) { return std::sinh(mu)*std::pow(std::cosh(mu), k)*leg.Q(L,std::cosh(mu)); };
        } else {
          Qlm = [&leg, L](double mu) { return std::sinh(mu)*leg.Q(L,std::cosh(mu)); };
        }
        // Auto-converging disjoint 2e integral (see Plm_integral above). This
        // is the branch whose weight Q_L(cosh mu) is singular on the mu=0
        // element -- the Chebyshev rule + roundoff-floor stall handle it.
        return converge_block(
            [&](int n) {
              helfem::Vector x, w;
              chebyshev::chebyshev<double>(n, x, w);
              return fem_.matrix_element(iel, false, false, x, w, Qlm);
            },
            std::max((int) xq_.size(), 5), "Qlm_integral", nullptr, true);
      }

      helfem::Matrix RadialBasis::kinetic() const {
        std::function<double(double)> sinhmu = [](double mu) {return std::sinh(mu);};
        // Auto-converging (see radial_integral): refine the Gauss-Lobatto
        // order until the derivative block is stable to eps(double); the
        // sinh weight is entire, so the refinement is geometric.
        return converge_block(
            [&](int nq) {
              helfem::Vector x, w;
              lobatto::lobatto_compute<double>(nq, x, w);
              return fem_.matrix_element(true, true, x, w, sinhmu);
            },
            std::max((int) xq_.size(), 5), "kinetic");
      }

      helfem::Matrix RadialBasis::twoe_integral(int alpha, int beta, size_t iel, int L, int M, quadrature::MLegendreCache & leg) const {
        double mumin=fem_.element_begin(iel);
        double mumax=fem_.element_end(iel);

        // Integral by quadrature
        std::shared_ptr<const helfem::polynomial_basis::PolynomialBasis> p(fem_.basis(iel));
        helfem::Matrix tei(quadrature::twoe_integral(mumin,mumax,alpha,beta,xq_,wq_,p,L,M,leg));

        return tei;
      }

      quadrature::TwoElectronElement RadialBasis::twoe_element(size_t iel) const {
        // Build at the stored quadrature order.
        return twoe_element(iel, (int) xq_.size());
      }

      quadrature::TwoElectronElement RadialBasis::twoe_element(size_t iel, int n) const {
        // Build at a specified Gauss-Chebyshev order: a fresh n-point rule
        // instead of the stored (xq_, wq_). This is what lets compute_tei refine
        // the in-element two-electron kernel until it is converged to
        // eps(double).
        helfem::Vector x, w;
        chebyshev::chebyshev<double>(n, x, w);
        std::shared_ptr<const helfem::polynomial_basis::PolynomialBasis> p(fem_.basis(iel));
        return quadrature::twoe_element(fem_.element_begin(iel), fem_.element_end(iel), x, w, p);
      }

      helfem::Matrix RadialBasis::twoe_integral(int alpha, int beta, const quadrature::TwoElectronElement & el, int L, int M, quadrature::MLegendreCache & leg) const {
        return quadrature::twoe_integral(el, alpha, beta, L, M, leg);
      }

      helfem::Vector RadialBasis::chmu_quad() const {
        // Quadrature points for normal integrals
        helfem::Vector muq(fem_.nelem()*xq_.size()*(xq_.size()+1));
        size_t ioff=0;

        for(size_t iel=0;iel<fem_.nelem();iel++) {
          // Element ranges from
          double mumin0=fem_.element_begin(iel);
          double mumax0=fem_.element_end(iel);

          // Midpoint is at
          double mumid0(0.5*(mumax0+mumin0));
          // and half-length of interval is
          double mulen0(0.5*(mumax0-mumin0));
          // mu values are then
          helfem::Vector mu0(mumid0*helfem::Vector::Ones(xq_.size())+mulen0*xq_);

          // Store values
          muq.segment(ioff,mu0.size())=mu0;
          ioff+=mu0.size();

          // Subintervals for in-element two-electron integrals
          for(Eigen::Index isub=0;isub<xq_.size();isub++) {
            double mumin = (isub==0) ? mumin0 : mu0(isub-1);
            double mumax = mu0(isub);

            double mumid(0.5*(mumax+mumin));
            double mulen(0.5*(mumax-mumin));
            helfem::Vector mu(mumid*helfem::Vector::Ones(xq_.size())+mulen*xq_);
            muq.segment(ioff,mu.size())=mu;
            ioff+=mu.size();
          }
        }

        // Sort ascending, then take cosh
        std::sort(muq.data(), muq.data()+muq.size());
        return muq.array().cosh().matrix();
      }

      helfem::Matrix RadialBasis::bf(size_t iel) const {
        return bf(iel, xq_);
      }

      helfem::Matrix RadialBasis::bf(size_t iel, const helfem::Vector & x) const {
        return fem_.eval_dnf(x, 0, iel);
      }

      helfem::Matrix RadialBasis::df(size_t iel) const {
        return fem_.eval_dnf(xq_, 1, iel);
      }

      helfem::Matrix RadialBasis::d2f(size_t iel) const {
        return fem_.eval_dnf(xq_, 2, iel);
      }

      helfem::Vector RadialBasis::wrad(size_t iel) const {
        // This is just the radial rule, no r^2 factor included here
        return fem_.scaling_factor(iel)*wq_;
      }

      helfem::Vector RadialBasis::r(size_t iel) const {
        return fem_.eval_coord(xq_, iel);
      }

      void lm_to_l_m(const Eigen::VectorXi & lmax, Eigen::VectorXi & lval_, Eigen::VectorXi & mval_) {
        {
          std::vector<int> lv, mv;
          for(int mabs=0;mabs<lmax.size();mabs++)
            for(int l=mabs;l<=lmax(mabs);l++) {
              lv.push_back(l);
              mv.push_back(mabs);
              if(mabs>0) {
                lv.push_back(l);
                mv.push_back(-mabs);
              }
            }
          lval_=Eigen::Map<const Eigen::VectorXi>(lv.data(), (Eigen::Index) lv.size());
          mval_=Eigen::Map<const Eigen::VectorXi>(mv.data(), (Eigen::Index) mv.size());
        }
      }

      TwoDBasis::TwoDBasis() {
      }

      TwoDBasis::TwoDBasis(int Z1, int Z2, double Rhalf, const std::shared_ptr<const polynomial_basis::PolynomialBasis> &poly, int n_quad, const helfem::Vector & bval, const Eigen::VectorXi & lval, const Eigen::VectorXi & mval, bool legendre) {
        // Nuclear charge
        Z1_=Z1;
        Z2_=Z2;
        Rhalf_=Rhalf;

        // Construct radial basis
        bool zero_func_left=false; // sigma orbitals are allowed to reach the nucleus; this is cleaned up for non-sigma orbitals elsewhere in the code
        bool zero_deriv_left=false;
        bool zero_func_right=true;
        bool zero_deriv_right=true;
        polynomial_basis::FiniteElementBasis fem_(poly, bval, zero_func_left, zero_deriv_left, zero_func_right, zero_deriv_right);
        radial_=RadialBasis(fem_, n_quad);
        // Angular basis.
        lval_=lval;
        mval_=mval;

        // Gaunt coefficients
        int gmax(lval_.maxCoeff()+2);

        // Legendre function values
        if(legendre) {
          int Lmax=0;
          int Mmax=0;

          // Form L|M| and LM maps
          lm_map.clear();
          LM_map.clear();
          for(size_t iang=0;iang<lval_.size();iang++) {
            for(size_t jang=0;jang<lval_.size();jang++) {
              // l and m values
              int li(lval_(iang));
              int mi(mval_(iang));
              int lj(lval_(jang));
              int mj(mval_(jang));
              // LH m value
              int M(mj-mi);

              int Lstart=std::max(std::abs(lj-li)-2,abs(M));
              int Lend=lj+li+2;
              for(int L=Lstart;L<=Lend;L++) {
                lmidx_t p;
                p.first=L;

                // Check maxima
                Lmax=std::max(Lmax,L);
                Mmax=std::max(Mmax,std::abs(M));

                // L|M|. lmind returns idx == lm_map.size() when the
                // requested (L, |M|) sorts AFTER every existing entry
                // (e.g. right after the first push_back). Do not touch
                // lm_map[idx] in that case -- under GCC 16's hardened
                // std::vector::operator[] that is a hard abort; under
                // older libstdc++ it silently returned garbage that
                // happened to compare unequal to p, so the map was
                // built correctly by luck.
                p.second=std::abs(M);
                if(!lm_map.size()) {
                  lm_map.push_back(p);
                } else {
                  size_t idx=lmind(L,M,false);
                  if (idx == lm_map.size())
                    lm_map.push_back(p);
                  else if (!(lm_map[idx]==p))
                    lm_map.insert(lm_map.begin()+idx,p);   // lmind() ordered by lm_less
                }

                // LM (same guard as above).
                p.second=M;
                if(!LM_map.size()) {
                  LM_map.push_back(p);
                } else {
                  size_t idx=LMind(L,M,false);
                  if (idx == LM_map.size())
                    LM_map.push_back(p);
                  else if (!(LM_map[idx]==p))
                    LM_map.insert(LM_map.begin()+idx,p);
                }
              }
            }
          }

          // One-electron matrices need gmax,5,gmax
          // Two-electron matrices need Lmax+2,Lmax,Lmax+2
          int lrval(std::max(Lmax+2,gmax));
          int midval(std::max(Lmax,5));

          // |M| and |m| are bounded by the basis, not by L. Every M reaching
          // the table is a difference mk-ml of two basis m values, and every m
          // is a basis m or 0, so 2*max|m| covers both with margin. L, by
          // contrast, runs up to lk+ll+2. Without this the triangular packing
          // would size the m axes as if every |M|<=L occurred: for Cu2 at
          // lmax=46,34,28 that is 61 GB rather than 322 MB.
          const int mabs = std::max(std::abs(mval_.maxCoeff()),
                                    std::abs(mval_.minCoeff()));
          const int mcap = 2*mabs;

          Timer t;
          if(helfem::verbose) {
            printf("Computing Gaunt coefficients ... ");
            fflush(stdout);
          }
          gaunt=gaunt::Gaunt(lrval,midval,lrval,mcap);
          if(helfem::verbose) {
            printf("done (% .3f s)\n",t.get());
            fflush(stdout);
          }

        } else {
          // One-electron matrices need gmax,5,gmax
          int lrval(gmax);
          int midval(5);
          const int mabs = std::max(std::abs(mval_.maxCoeff()),
                                    std::abs(mval_.minCoeff()));
          const int mcap = 2*mabs;

          gaunt=gaunt::Gaunt(lrval,midval,lrval,mcap);
        }

        // Cache the real->dummy index map once. pure_indices() rebuilds it on
        // every call, and boundary expansion / removal runs on every Fock build.
        pure_idx = pure_indices();
      }

      TwoDBasis::~TwoDBasis() {
      }

      int TwoDBasis::Z1() const {
        return Z1_;
      }

      int TwoDBasis::Z2() const {
        return Z2_;
      }

      double TwoDBasis::Rhalf() const {
        return Rhalf_;
      }

      Eigen::VectorXi TwoDBasis::lval() const {
        return lval_;
      }

      Eigen::VectorXi TwoDBasis::mval() const {
        return mval_;
      }

      int TwoDBasis::nquad() const {
        return radial_.nquad();
      }

      helfem::Vector TwoDBasis::bval() const {
        return radial_.bval();
      }

      double TwoDBasis::mumax() const {
        helfem::Vector bval(radial_.bval());
        return bval(bval.size()-1);
      }

      int TwoDBasis::poly_id() const {
        return radial_.poly_id();
      }

      int TwoDBasis::poly_nnodes() const {
        return radial_.poly_nnodes();
      }

      size_t TwoDBasis::Ndummy() const {
        return lval_.size()*radial_.Nbf();
      }

      size_t TwoDBasis::Nbf() const {
        // Count total number of basis functions
        size_t nbf=0;
        for(size_t i=0;i<mval_.size();i++) {
          nbf+=radial_.Nbf();
          if(mval_(i)!=0)
            // Remove first function
            nbf--;
        }

        return nbf;
      }

      size_t TwoDBasis::Nrad() const {
        return radial_.Nbf();
      }

      size_t TwoDBasis::Nang() const {
        return lval_.size();
      }

      std::vector<Eigen::Index> TwoDBasis::pure_indices() const {
        // Indices of the pure functions
        std::vector<Eigen::Index> idx(Nbf());

        size_t ioff=0;
        for(size_t i=0;i<(size_t) mval_.size();i++) {
          if(mval_(i)==0) {
            for(size_t j=0;j<radial_.Nbf();j++)
              idx[ioff+j]=(Eigen::Index) (i*radial_.Nbf()+j);
            ioff+=radial_.Nbf();
          } else {
	    // Just drop the first function
            for(size_t j=0;j<radial_.Nbf()-1;j++)
              idx[ioff+j]=(Eigen::Index) (i*radial_.Nbf()+1+j);
            ioff+=radial_.Nbf()-1;
          }
        }

        return idx;
      }

      helfem::Matrix TwoDBasis::in_element_kernel(size_t iel, int L, int M) const {
        // Use the same auto-converged order as compute_tei so this diagnostic
        // reflects the kernel that was actually factorized.
        const quadrature::TwoElectronElement el(radial_.twoe_element(iel, converged_twoe_order(iel)));
        quadrature::MLegendreCache leg(std::abs(M), L);
        const helfem::Matrix T00(quadrature::twoe_integral(el, 0, 0, L, M, leg));
        const helfem::Matrix T02(quadrature::twoe_integral(el, 0, 2, L, M, leg));
        const helfem::Matrix T22(quadrature::twoe_integral(el, 2, 2, L, M, leg));

        const Eigen::Index n = T00.rows();
        helfem::Matrix W(2*n, 2*n);
        W.topLeftCorner(n,n)     =  T00;
        W.topRightCorner(n,n)    = -T02;
        W.bottomLeftCorner(n,n)  = -T02.transpose();
        W.bottomRightCorner(n,n) =  T22;
        // Symmetrize away roundoff
        return helfem::Matrix(0.5*(W + W.transpose()));
      }

      helfem::Matrix TwoDBasis::in_element_kernel_exchange(size_t iel, int L, int M) const {
        const quadrature::TwoElectronElement el(radial_.twoe_element(iel, converged_twoe_order(iel)));
        const size_t Ni(radial_.Nprim(iel));

        quadrature::MLegendreCache leg(std::abs(M), L);
        const helfem::Matrix T00(quadrature::twoe_integral(el, 0, 0, L, M, leg));
        const helfem::Matrix T02(quadrature::twoe_integral(el, 0, 2, L, M, leg));
        const helfem::Matrix T20(quadrature::twoe_integral(el, 2, 0, L, M, leg));
        const helfem::Matrix T22(quadrature::twoe_integral(el, 2, 2, L, M, leg));

        const helfem::Matrix K00(utils::exchange_tei(T00,Ni,Ni,Ni,Ni));
        const helfem::Matrix K02(utils::exchange_tei(T02,Ni,Ni,Ni,Ni));
        const helfem::Matrix K20(utils::exchange_tei(T20,Ni,Ni,Ni,Ni));
        const helfem::Matrix K22(utils::exchange_tei(T22,Ni,Ni,Ni,Ni));

        const Eigen::Index n = K00.rows();
        helfem::Matrix Kcat(n, 4*n);
        Kcat.block(0,0*n,n,n) = K00;
        Kcat.block(0,1*n,n,n) = K02;
        Kcat.block(0,2*n,n,n) = K20;
        Kcat.block(0,3*n,n,n) = K22;
        return Kcat;
      }

      std::pair<double,double> TwoDBasis::check_cd(size_t iel, int L, int M) const {
        const size_t Ni(radial_.Nprim(iel));
        const size_t ilm(lmind(L,M));
        const size_t Nel(radial_.Nel());

        // Exact kernel and the exact exchange-ordered tensors. Build at the
        // same auto-converged order compute_tei used, so the reference W here
        // matches the one that produced cd_B / cd_sigma (otherwise kerr would
        // pick up the order mismatch rather than the factorization error).
        const quadrature::TwoElectronElement el(radial_.twoe_element(iel, converged_twoe_order(iel)));
        quadrature::MLegendreCache leg(std::abs(M), L);
        const helfem::Matrix T00(quadrature::twoe_integral(el,0,0,L,M,leg));
        const helfem::Matrix T02(quadrature::twoe_integral(el,0,2,L,M,leg));
        const helfem::Matrix T20(quadrature::twoe_integral(el,2,0,L,M,leg));
        const helfem::Matrix T22(quadrature::twoe_integral(el,2,2,L,M,leg));

        const Eigen::Index n = T00.rows();
        helfem::Matrix W(2*n,2*n);
        W.topLeftCorner(n,n)     =  T00;
        W.topRightCorner(n,n)    = -T02;
        W.bottomLeftCorner(n,n)  = -T02.transpose();
        W.bottomRightCorner(n,n) =  T22;
        W = (0.5*(W + W.transpose())).eval();

        // 1) Does B diag(sigma) B' reproduce W?
        const helfem::Matrix & B = cd_B[ilm*Nel+iel];
        const helfem::Vector & sigma = cd_sigma[ilm*Nel+iel];
        helfem::Matrix Wrec(helfem::Matrix::Zero(2*n,2*n));
        for(Eigen::Index p=0;p<B.cols();p++)
          Wrec += sigma(p)*(B.col(p)*B.col(p).transpose());
        const double kerr = (W - Wrec).norm() / W.norm();

        // 2) Does the RI-K contraction match the exact exchange-ordered one?
        //    Use deterministic pseudo-random R blocks.
        helfem::Matrix R00(Ni,Ni), R02(Ni,Ni), R20(Ni,Ni), R22(Ni,Ni);
        for(size_t i=0;i<Ni;i++)
          for(size_t j=0;j<Ni;j++) {
            const double t = (double)(i*Ni + j + 1);
            R00(i,j) = std::sin(0.7*t);
            R02(i,j) = std::cos(1.3*t);
            R20(i,j) = std::sin(2.1*t + 0.4);
            R22(i,j) = std::cos(0.9*t + 1.1);
          }

        // Exact: Ksub = sum_ab ktei_ab * vec(R_ab)
        const helfem::Matrix K00(utils::exchange_tei(T00,Ni,Ni,Ni,Ni));
        const helfem::Matrix K02(utils::exchange_tei(T02,Ni,Ni,Ni,Ni));
        const helfem::Matrix K20(utils::exchange_tei(T20,Ni,Ni,Ni,Ni));
        const helfem::Matrix K22(utils::exchange_tei(T22,Ni,Ni,Ni,Ni));
        helfem::Vector kex(helfem::Vector::Zero(Ni*Ni));
        kex += K00*Eigen::Map<const helfem::Vector>(R00.data(),R00.size());
        kex += K02*Eigen::Map<const helfem::Vector>(R02.data(),R02.size());
        kex += K20*Eigen::Map<const helfem::Vector>(R20.data(),R20.size());
        kex += K22*Eigen::Map<const helfem::Vector>(R22.data(),R22.size());
        Eigen::Map<const helfem::Matrix> Kexact(kex.data(),Ni,Ni);

        // RI-K, exactly as exchange() does it
        helfem::Matrix Kri(helfem::Matrix::Zero(Ni,Ni));
        for(Eigen::Index p=0;p<B.cols();p++) {
          Eigen::Map<const helfem::Matrix> M0(B.col(p).data(),     Ni, Ni);
          Eigen::Map<const helfem::Matrix> M2(B.col(p).data() + n, Ni, Ni);
          const helfem::Matrix M0t(M0.transpose());
          const helfem::Matrix M2t(M2.transpose());
          Kri += sigma(p)*helfem::Matrix(  M0t*R00*M0t
                                         - M0t*R02*M2t
                                         - M2t*R20*M0t
                                         + M2t*R22*M2t );
        }

        const double rerr = (Kexact - Kri).norm() / Kexact.norm();
        return std::make_pair(kerr, rerr);
      }

      std::vector<Eigen::Index> TwoDBasis::m_indices(int m) const {
        return helfem::collect_shell_indices(mval_.size(),
            [&](size_t i) { return (mval_(i) == 0) ? radial_.Nbf() : radial_.Nbf() - 1; },
            [&](size_t i) { return mval_(i) == m; });
      }

      std::vector<Eigen::Index> TwoDBasis::m_indices(int m, bool odd) const {
        return helfem::collect_shell_indices(mval_.size(),
            [&](size_t i) { return (mval_(i) == 0) ? radial_.Nbf() : radial_.Nbf() - 1; },
            [&](size_t i) { return mval_(i) == m && (lval_(i) % 2 == odd); });
      }

      std::vector<std::vector<Eigen::Index>> TwoDBasis::sym_idx(int symm) const {
        std::vector<std::vector<Eigen::Index>> idx;
        if(symm==0) {
          idx.resize(1);
          idx[0].resize(Nbf());
          for(Eigen::Index i=0;i<(Eigen::Index) Nbf();i++)
            idx[0][i]=i;
        } else if(symm==1) {
          // Unique m values in ascending order (matches arma::find_unique + sort).
          std::vector<int> mv;
          for(size_t i=0;i<mval_.size();i++)
            if(std::find(mv.begin(),mv.end(),mval_(i))==mv.end())
              mv.push_back(mval_(i));
          std::sort(mv.begin(),mv.end());

          idx.resize(mv.size());
          for(size_t i=0;i<mv.size();i++)
            idx[i]=m_indices(mv[i]);
        } else if(symm==2) {
          // Unique m values in ascending order (matches arma::find_unique + sort).
          std::vector<int> mv;
          for(size_t i=0;i<mval_.size();i++)
            if(std::find(mv.begin(),mv.end(),mval_(i))==mv.end())
              mv.push_back(mval_(i));
          std::sort(mv.begin(),mv.end());

          idx.resize(2*mv.size());
          for(size_t i=0;i<mv.size();i++) {
            idx[2*i]=m_indices(mv[i],false);
            idx[2*i+1]=m_indices(mv[i],true);
          }
        } else if(symm==3) {
          // One block per |m|, holding the +|m| functions only. The -|m|
          // partner is not a separate block: it is the SAME radial
          // problem (F(+m,+m) == F(-m,-m), and the two overlaps are
          // identical), so it is carried as a mirror of this block --
          // see sym_mirror_idx -- with the two-fold degeneracy
          // folded into the block's maximum occupation instead.
          for(int m=0;m<=absm_max();m++)
            idx.push_back(m_indices(m));
        } else
          throw std::logic_error("Unknown symmetry\n");

        return idx;
      }

      void TwoDBasis::set_absm_symmetric(bool sym) {
        absm_symmetric = sym;
      }

      bool TwoDBasis::is_absm_symmetric() const {
        return absm_symmetric;
      }

      int TwoDBasis::absm_max() const {
        return std::max(std::abs(mval_.maxCoeff()), std::abs(mval_.minCoeff()));
      }

      std::vector<std::vector<Eigen::Index>> TwoDBasis::sym_mirror_idx(int symm) const {
        // The -|m| partner of each block of sym_idx, or an empty
        // index list where the block is its own partner (m=0) or the
        // symmetry does not pair blocks at all.
        std::vector<std::vector<Eigen::Index>> mirror;
        if(symm!=3) {
          mirror.resize(sym_idx(symm).size());
          return mirror;
        }
        for(int m=0;m<=absm_max();m++)
          mirror.push_back(m ? m_indices(-m) : std::vector<Eigen::Index>());
        return mirror;
      }

      std::vector<std::string> TwoDBasis::sym_labels(int symm) const {
        // Mirrors sym_idx block for block: same branches, same
        // ordering, same unique-m sort. Anything changed there has to be
        // changed here too.
        std::vector<std::string> labels;
        auto mlabel = [](int m) {
          std::ostringstream oss;
          // Explicit sign for nonzero m, but plain "m=0" rather than "m=+0".
          oss << "m=" << (m > 0 ? "+" : "") << m;
          return oss.str();
        };

        if(symm==0) {
          labels.push_back("all");
        } else if(symm==1 || symm==2) {
          std::vector<int> mv;
          for(size_t i=0;i<mval_.size();i++)
            if(std::find(mv.begin(),mv.end(),mval_(i))==mv.end())
              mv.push_back(mval_(i));
          std::sort(mv.begin(),mv.end());

          if(symm==1) {
            for(size_t i=0;i<mv.size();i++)
              labels.push_back(mlabel(mv[i]));
          } else {
            // symm==2 splits each m by the parity of l, which for a
            // homonuclear molecule is the inversion parity: even l is
            // gerade, odd l ungerade. m_indices(m,odd) selects l%2==odd,
            // so the even (g) block comes first.
            for(size_t i=0;i<mv.size();i++) {
              labels.push_back(mlabel(mv[i]) + " g");
              labels.push_back(mlabel(mv[i]) + " u");
            }
          }
        } else if(symm==3) {
          for(int m=0;m<=absm_max();m++) {
            std::ostringstream oss;
            oss << "|m|=" << m;
            labels.push_back(oss.str());
          }
        } else
          throw std::logic_error("Unknown symmetry\n");

        return labels;
      }

      std::vector<int> TwoDBasis::sym_m(int symm) const {
        // Block for block as sym_labels
        std::vector<int> mv, out;
        if(symm==1 || symm==2) {
          for(size_t i=0;i<mval_.size();i++)
            if(std::find(mv.begin(),mv.end(),mval_(i))==mv.end())
              mv.push_back(mval_(i));
          std::sort(mv.begin(),mv.end());
          for(int m : mv)
            for(int k=0;k<symm;k++)
              out.push_back(m);
        } else if(symm!=0 && symm!=3)
          throw std::logic_error("Unknown symmetry\n");
        return out;
      }

      std::vector<int> TwoDBasis::sym_parity(int symm) const {
        // Block for block as sym_labels: each m gives g, then u
        std::vector<int> out;
        if(symm==2)
          for(size_t b=0;b<sym_m(2).size();b++)
            out.push_back((int) (b%2));
        return out;
      }

      helfem::Matrix TwoDBasis::Sinvh(bool chol, int sym) const {
        // Form overlap matrix
        helfem::Matrix S(overlap());

        // Half-inverse is
        if(sym==0) {
          return scf::form_Sinvh(S, chol);
        } else {
          // Get basis function indices
          std::vector<std::vector<Eigen::Index>> midx(sym_idx(sym));
          // Construct Sinvh in each subblock
          helfem::Matrix Sinvh(helfem::Matrix::Zero(Nbf(),Nbf()));
          size_t ioff=0;
          for(size_t i=0;i<midx.size();i++) {
            if(midx[i].empty())
              continue;

            // Gather the S(midx,midx) subblock
            const size_t n(midx[i].size());
            helfem::Matrix Ssub(n,n);
            for(size_t a=0;a<n;a++)
              for(size_t b=0;b<n;b++)
                Ssub(a,b)=S(midx[i][a], midx[i][b]);

            helfem::Matrix block(scf::form_Sinvh(Ssub,chol));

            // Scatter into Sinvh(midx[i], ioff..ioff+n-1)
            for(size_t a=0;a<n;a++)
              for(size_t b=0;b<n;b++)
                Sinvh(midx[i][a], ioff+b)=block(a,b);
            // Increment offset
            ioff += n;
          }
          return Sinvh;
        }
      }

      void TwoDBasis::set_sub(helfem::Matrix & M, size_t iang, size_t jang, const helfem::Matrix & Mrad) const {
        const size_t N(radial_.Nbf());
        M.block(iang*N,jang*N,N,N)=Mrad;
      }

      void TwoDBasis::add_sub(helfem::Matrix & M, size_t iang, size_t jang, const helfem::Matrix & Mrad) const {
        const size_t N(radial_.Nbf());
        M.block(iang*N,jang*N,N,N)+=Mrad;
      }

      helfem::Matrix TwoDBasis::overlap() const {
        // Build radial matrix elements
        helfem::Matrix I10(radial_.radial_integral(1,0));
        helfem::Matrix I12(radial_.radial_integral(1,2));

        // Full overlap matrix
        helfem::Matrix S(helfem::Matrix::Zero(Ndummy(),Ndummy()));
        // Fill elements
        for(size_t iang=0;iang<lval_.size();iang++) {
          int li(lval_(iang));
          int mi(mval_(iang));

          for(size_t jang=0;jang<lval_.size();jang++) {
            int lj(lval_(jang));
            int mj(mval_(jang));

            // Calculate coupling
            if(mi==mj) {
              if(li==lj)
                set_sub(S,iang,jang,I12);

              // We can also couple through the cos^2 term
              double cpl(gaunt.cosine2_coupling(lj,mj,li,mi));
              if(cpl!=0.0)
                add_sub(S,iang,jang,-cpl*I10);
            }
          }
        }

        // Plug in prefactor
        S*=std::pow(Rhalf_,3);

        return remove_boundaries(S);
      }

      helfem::Matrix TwoDBasis::overlap(const TwoDBasis & rh) const {
        // Cross-basis overlap. Same coupling structure as overlap() but
        // with rh's radial basis on the right.
        helfem::Matrix I10(radial_.overlap(rh.radial_, 0));
        helfem::Matrix I12(radial_.overlap(rh.radial_, 2));

        const size_t Ni(radial_.Nbf());
        const size_t Nj(rh.radial_.Nbf());
        helfem::Matrix S(helfem::Matrix::Zero(Ndummy(), rh.Ndummy()));
        for(size_t iang=0;iang<lval_.size();iang++) {
          int li(lval_(iang));
          int mi(mval_(iang));
          for(size_t jang=0;jang<rh.lval_.size();jang++) {
            int lj(rh.lval_(jang));
            int mj(rh.mval_(jang));
            if(mi==mj) {
              if(li==lj)
                S.block(iang*Ni, jang*Nj, Ni, Nj) = I12;
              double cpl(gaunt.cosine2_coupling(lj, mj, li, mi));
              if(cpl!=0.0)
                S.block(iang*Ni, jang*Nj, Ni, Nj) -= cpl*I10;
            }
          }
        }
        S *= std::pow(Rhalf_, 3);
        // Trim boundaries on both sides so shapes align with Sinvh_new /
        // Sinvh_old. pure_indices() gives the gather lists.
        std::vector<Eigen::Index> ridx(pure_indices());
        std::vector<Eigen::Index> cidx(rh.pure_indices());
        helfem::Matrix Strim(ridx.size(), cidx.size());
        for(size_t a=0;a<ridx.size();a++)
          for(size_t b=0;b<cidx.size();b++)
            Strim(a,b)=S(ridx[a], cidx[b]);
        return Strim;
      }

      helfem::Matrix TwoDBasis::kinetic() const {
        // Build radial kinetic energy matrix
        helfem::Matrix Trad(radial_.kinetic());
        helfem::Matrix Ip1(radial_.radial_integral(1,0));
        helfem::Matrix Im1(radial_.radial_integral(-1,0));

        // Full kinetic energy matrix
        helfem::Matrix T(helfem::Matrix::Zero(Ndummy(),Ndummy()));
        // Fill elements
        for(size_t iang=0;iang<lval_.size();iang++) {
          set_sub(T,iang,iang,Trad);
          if(lval_(iang)!=0) {
            // We also get the l(l+1) term
            add_sub(T,iang,iang,(double) (lval_(iang)*(lval_(iang)+1))*Ip1);
          }
          if(mval_(iang)!=0) {
            // We also get the m^2 term
            add_sub(T,iang,iang,(double) (mval_(iang)*mval_(iang))*Im1);
          }
        }

        // Plug in prefactor
        T*=Rhalf_/2.0;

        return remove_boundaries(T);
      }

      helfem::Matrix TwoDBasis::nuclear() const {
        // Build radial matrices
        helfem::Matrix I10(radial_.radial_integral(1,0));
        helfem::Matrix I11(radial_.radial_integral(1,1));

        // Full nuclear attraction matrix
        helfem::Matrix V(helfem::Matrix::Zero(Ndummy(),Ndummy()));

        // Fill elements
        for(size_t iang=0;iang<lval_.size();iang++) {
          int li(lval_(iang));
          int mi(mval_(iang));

          for(size_t jang=0;jang<lval_.size();jang++) {
            int lj(lval_(jang));
            int mj(mval_(jang));

            // Calculate coupling
            if(mi==mj) {
              if(li==lj)
                set_sub(V,iang,jang,(double) (Z1_+Z2_)*I11);

              // We can also couple through the cos term
	      if(Z1_!=Z2_) {
		double cpl(gaunt.cosine_coupling(lj,mj,li,mi));
		if(cpl!=0.0)
		  add_sub(V,iang,jang,((double) (Z2_-Z1_)*cpl)*I10);
	      }
            }
          }
        }

        // Plug in prefactor
        V*=-std::pow(Rhalf_,2);

        return remove_boundaries(V);
      }

      helfem::Matrix TwoDBasis::dipole_z() const {
        // Full electric couplings
        helfem::Matrix V(helfem::Matrix::Zero(Ndummy(),Ndummy()));

        // Build radial matrix elements
        helfem::Matrix I11(radial_.radial_integral(1,1));
        helfem::Matrix I13(radial_.radial_integral(1,3));

        // Fill elements
        for(size_t iang=0;iang<lval_.size();iang++) {
          int li(lval_(iang));
          int mi(mval_(iang));

          for(size_t jang=0;jang<lval_.size();jang++) {
            int lj(lval_(jang));
            int mj(mval_(jang));

            // Calculate coupling
            if(mi==mj) {
              // Coupling through the cos term
              double cpl1(gaunt.cosine_coupling(lj,mj,li,mi));
              if(cpl1!=0.0)
                add_sub(V,iang,jang,cpl1*I13);

              // We can also couple through the cos^3 term
              double cpl3(gaunt.cosine3_coupling(lj,mj,li,mi));
              if(cpl3!=0.0)
                add_sub(V,iang,jang,-cpl3*I11);
            }
          }
        }

        // Plug in prefactors
        V*=std::pow(Rhalf_,4);

        return remove_boundaries(V);
      }

      helfem::Matrix TwoDBasis::quadrupole_zz() const {
        // Full electric couplings
        helfem::Matrix V(helfem::Matrix::Zero(Ndummy(),Ndummy()));

        // Build radial matrix elements
        helfem::Matrix I10(radial_.radial_integral(1,0));
        helfem::Matrix I12(radial_.radial_integral(1,2));
        helfem::Matrix I14(radial_.radial_integral(1,4));

        // Fill elements
        for(size_t iang=0;iang<lval_.size();iang++) {
          int li(lval_(iang));
          int mi(mval_(iang));

          for(size_t jang=0;jang<lval_.size();jang++) {
            int lj(lval_(jang));
            int mj(mval_(jang));

            // Calculate coupling
            if(mi==mj) {
              // Coupling through the cos^4 term
              double cpl4(gaunt.cosine4_coupling(lj,mj,li,mi));
              if(cpl4!=0.0)
                add_sub(V,iang,jang,cpl4*(I10-3.0*I12));

              // We can also couple through the cos^2 term
              double cpl2(gaunt.cosine2_coupling(lj,mj,li,mi));
              if(cpl2!=0.0)
                add_sub(V,iang,jang,cpl2*(3.0*I14-I10));

              // or the delta term
              if(li==lj)
                add_sub(V,iang,jang,I12-I14);
            }
          }
        }

        // Plug in prefactors
        V*=std::pow(Rhalf_,5)/2;

        return remove_boundaries(V);
      }

      helfem::Matrix TwoDBasis::Bz_field(double B) const {
        // Full couplings
        helfem::Matrix V(helfem::Matrix::Zero(Ndummy(),Ndummy()));

        // Build radial matrix elements
        helfem::Matrix I10(radial_.radial_integral(1,0)*std::pow(Rhalf_,3));
        helfem::Matrix I12(radial_.radial_integral(1,2)*std::pow(Rhalf_,3));
        helfem::Matrix I30(radial_.radial_integral(3,0)*std::pow(Rhalf_,5));
        helfem::Matrix I32(radial_.radial_integral(3,2)*std::pow(Rhalf_,5));

        // Fill elements
        for(size_t iang=0;iang<lval_.size();iang++) {
          int li(lval_(iang));
          int mi(mval_(iang));

          for(size_t jang=0;jang<lval_.size();jang++) {
            int lj(lval_(jang));
            int mj(mval_(jang));

            // Calculate coupling
            if(mi==mj) {
              // Coupling strength
              double cs(B*B/8.0);

              // Coupling through the sin^2 term
              double cpl2(gaunt.sine2_coupling(lj,mj,li,mi));
              if(cpl2!=0.0)
                add_sub(V,iang,jang,cs*cpl2*I32);

              // We can also couple through the sin^2 cos^2 term
              double cpl22(gaunt.cosine2_sine2_coupling(lj,mj,li,mi));
              if(cpl22!=0.0)
                add_sub(V,iang,jang,-cs*cpl22*I30);

              // m term
              double ds(-0.5*mj*B);
              if(ds!=0.0) {
                if(li==lj)
                  add_sub(V,iang,jang,ds*I12);

                // We can also couple through the cos^2 term
                double cpl(gaunt.cosine2_coupling(lj,mj,li,mi));
                if(cpl!=0.0)
                  add_sub(V,iang,jang,(-ds*cpl)*I10);
              }
            }
          }
        }

        return remove_boundaries(V);
      }


      // lm_map is ordered |M|-major, L-minor -- the opposite nesting to the
      // shared operator< below, which LM_map still uses.
      //
      // The associated Legendre recurrence runs forward in L at FIXED m
      // (Legendre.h: recur_plm_in_l), so one pass yields every L of a given
      // |M| for what a single (L, |M|) costs. Grouping the map by |M| is what
      // lets the integral build consume the recurrence in its natural order
      // instead of restarting it for each L.
      bool lm_less(const lmidx_t & lh, const lmidx_t & rh) {
        if(lh.second != rh.second)
          return lh.second < rh.second;   // |M| outer
        return lh.first < rh.first;       // L inner
      }

      bool operator<(const lmidx_t & lh, const lmidx_t & rh) {
        if(lh.first < rh.first)
          return true;
        if(lh.first > rh.first)
          return false;

        if(lh.second < rh.second)
          return true;
        if(lh.second > rh.second)
          return false;

        return false;
      }

      bool operator==(const lmidx_t & lh, const lmidx_t & rh) {
        return (lh.first == rh.first) && (lh.second == rh.second);
      }

      int TwoDBasis::converged_twoe_order(size_t iel) const {
        // Seed the refinement from the requested --nquad so the common case
        // converges in 1-2 steps; the loop, not the seed, sets the accuracy.
        int nstart = radial_.nquad();
        if(nstart < 5) nstart = 5;
        if(nstart > twoe_nmax) nstart = twoe_nmax;

        // Nothing to probe: no multipoles requested. Fall back to the seed.
        if(lm_map.empty())
          return nstart;

        // Probe the HARDEST multipole: the largest L and, among entries with
        // that L, the largest |M| -- the sharpest Green's function and hence
        // the one that needs the most quadrature points. Converging it
        // converges every lower multipole.
        //
        // Found by scanning rather than by taking back(): lm_map is ordered
        // |M|-major now (see lm_less), so its last entry is the largest |M|,
        // not the largest L.
        int L = lm_map[0].first, M = lm_map[0].second;
        for(const lmidx_t & e : lm_map)
          if(e.first > L || (e.first == L && e.second > M)) {
            L = e.first;
            M = e.second;
          }

        int nconv = nstart;
        converge_block(
            [&](int n) {
              const quadrature::TwoElectronElement el(radial_.twoe_element(iel, n));
              quadrature::MLegendreCache leg(std::abs(M), L);
        const helfem::Matrix T00(quadrature::twoe_integral(el, 0, 0, L, M, leg));
              const helfem::Matrix T02(quadrature::twoe_integral(el, 0, 2, L, M, leg));
              const helfem::Matrix T22(quadrature::twoe_integral(el, 2, 2, L, M, leg));
              // Assemble the 2-channel kernel W exactly as compute_tei does, so
              // the probe measures the quantity that is actually factorized.
              const Eigen::Index nn = T00.rows();
              helfem::Matrix W(2*nn, 2*nn);
              W.topLeftCorner(nn,nn)     =  T00;
              W.topRightCorner(nn,nn)    = -T02;
              W.bottomLeftCorner(nn,nn)  = -T02.transpose();
              W.bottomRightCorner(nn,nn) =  T22;
              return helfem::Matrix(0.5*(W + W.transpose()));
            },
            nstart, "in-element two-electron kernel", &nconv);
        return nconv;
      }

      void TwoDBasis::compute_tei(bool exchange) {
        // Number of distinct L values is
        size_t Nel(radial_.Nel());

        // Compute disjoint integrals
        disjoint_P0.resize(Nel*lm_map.size());
        disjoint_P2.resize(Nel*lm_map.size());
        disjoint_Q0.resize(Nel*lm_map.size());
        disjoint_Q2.resize(Nel*lm_map.size());
        // lm_map is |M|-major (see lm_less), so each |M| occupies a
        // contiguous run. Walk those runs: every L in a run shares the
        // Legendre recurrence at each quadrature point, and all four integral
        // families share it too, so one cache per (run, element) serves the
        // lot. Parallelise over (run, element) pairs rather than over ilm, so
        // each task owns its cache and no locking is needed.
        std::vector<std::pair<size_t,size_t>> mruns;
        for(size_t i=0;i<lm_map.size();) {
          size_t j=i;
          while(j<lm_map.size() && lm_map[j].second==lm_map[i].second) j++;
          mruns.push_back(std::make_pair(i,j));
          i=j;
        }
        std::vector<std::pair<size_t,size_t>> tasks;   // (run, element)
        tasks.reserve(mruns.size()*Nel);
        for(size_t g=0;g<mruns.size();g++)
          for(size_t iel=0;iel<Nel;iel++)
            tasks.push_back(std::make_pair(g,iel));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(long t=0;t<(long) tasks.size();t++) {
          const size_t g(tasks[(size_t) t].first), iel(tasks[(size_t) t].second);
          const size_t lo(mruns[g].first), hi(mruns[g].second);
          const int Mabs(lm_map[lo].second);
          int Lhi=0;
          for(size_t ilm=lo;ilm<hi;ilm++)
            Lhi=std::max(Lhi,lm_map[ilm].first);

          quadrature::MLegendreCache leg(Mabs, Lhi);
          for(size_t ilm=lo;ilm<hi;ilm++) {
            const int L(lm_map[ilm].first);
            disjoint_P0[ilm*Nel+iel]=radial_.Plm_integral(0,iel,L,Mabs,leg);
            disjoint_P2[ilm*Nel+iel]=radial_.Plm_integral(2,iel,L,Mabs,leg);
            disjoint_Q0[ilm*Nel+iel]=radial_.Qlm_integral(0,iel,L,Mabs,leg);
            disjoint_Q2[ilm*Nel+iel]=radial_.Qlm_integral(2,iel,L,Mabs,leg);
          }
        }

        // Factorize the in-element two-electron integrals.
        //
        // The kernel is the symmetric 2-channel matrix
        //     W = [  T00  -T02 ]
        //         [ -T02'  T22 ]
        // (T20 = T02' by construction, since twoe_integral(a,b) is the
        // transpose of twoe_integral(b,a)). It is 2*Nprim^2 square but has a
        // numerical rank of only ~2*Nprim, because the P_L(cosh mu_<)
        // Q_L(cosh mu_>) Green's function is semi-separable. Keep the
        // eigenvectors above a relative threshold and store
        //     W = B diag(sigma) B',  sigma = +-1,
        // which is a Cholesky-type factorization that also tolerates the
        // indefiniteness the odd-|M| blocks show.
        //
        // This puts the integrals in DF/RI form, so exchange comes out of the
        // standard RI-K contraction and no exchange-ordered tensor is needed.
        cd_thresh = 1e-12;
        cd_B.assign(Nel*lm_map.size(), helfem::Matrix());
        cd_sigma.assign(Nel*lm_map.size(), helfem::Vector());
        cd_KW.assign(Nel*lm_map.size(), helfem::Matrix());
        cd_KV.assign(Nel*lm_map.size(), helfem::Matrix());

        {
          const size_t Nang = lval_.size();
          ang_cpl.assign(2*lm_map.size(), std::vector<std::vector<AngCpl>>(Nang));
          for(size_t jang=0;jang<Nang;jang++)
            for(size_t iang=0;iang<Nang;iang++) {
              const int lj(lval_(jang)), mj(mval_(jang));
              const int li(lval_(iang)), mi(mval_(iang));
              const int M(mj-mi);
              for(int L=std::max(std::abs(lj-li)-2,std::abs(M));L<=lj+li+2;L++) {
                const double u0(gaunt.mod_coeff(lj,mj,L,M,li,mi));
                const double u1(gaunt.coeff(lj,mj,L,M,li));
                if(u0==0.0 && u1==0.0)
                  continue;
                ang_cpl[2*lmind(L,M) + (M<0)][jang].push_back({iang,u0,u1});
              }
            }
        }

#ifdef _OPENMP
#pragma omp parallel for
#endif
        for(size_t iel=0;iel<Nel;iel++) {
          // Auto-convergence: refine the Gauss-Chebyshev order on the hardest
          // multipole, then build the element ONCE at the converged order and
          // reuse it across all (L, |M|). The order is set by double's eps, not
          // by --nquad.
          const int nconv = converged_twoe_order(iel);
          const quadrature::TwoElectronElement eldata(radial_.twoe_element(iel, nconv));

          // lm_map is |M|-major, so the entries form contiguous runs of one
          // |M|. Re-point the Legendre cache at each run as it starts: every
          // L in the run then shares the recurrence at this element's points.
          quadrature::MLegendreCache leg(0,0);
          int curM = std::numeric_limits<int>::min();

          for(size_t ilm=0;ilm<lm_map.size();ilm++) {
            int L(lm_map[ilm].first);
            int M(lm_map[ilm].second);
            if(M != curM) {
              curM = M;
              int Lhi = 0;
              for(size_t i=ilm;i<lm_map.size() && lm_map[i].second==M;i++)
                Lhi = std::max(Lhi, lm_map[i].first);
              leg.reset(M, Lhi);
            }

            const helfem::Matrix T00(radial_.twoe_integral(0,0,eldata,L,M,leg));
            const helfem::Matrix T02(radial_.twoe_integral(0,2,eldata,L,M,leg));
            const helfem::Matrix T22(radial_.twoe_integral(2,2,eldata,L,M,leg));

            const Eigen::Index n = T00.rows();
            helfem::Matrix W(2*n, 2*n);
            W.topLeftCorner(n,n)     =  T00;
            W.topRightCorner(n,n)    = -T02;
            W.bottomLeftCorner(n,n)  = -T02.transpose();
            W.bottomRightCorner(n,n) =  T22;
            // Symmetrize away roundoff
            W = (0.5*(W + W.transpose())).eval();

            // Diagonal-pivoted, sign-aware Cholesky: the usual Cholesky
            // decomposition of the integrals, but picking the pivot by largest
            // |diagonal| and carrying its sign, so the indefinite odd-|M|
            // blocks are handled too. Costs O(n^2 r) rather than the O(n^3) of
            // a full eigendecomposition, which matters because this runs for
            // every (element, L, |M|).
            const Eigen::Index N = 2*n;
            helfem::Vector d(W.diagonal());
            const double dmax0 = d.cwiseAbs().maxCoeff();

            std::vector<helfem::Vector> Bcols;
            std::vector<double> sgn;
            for(Eigen::Index p=0;p<N;p++) {
              // Largest remaining diagonal, by magnitude
              Eigen::Index piv = 0;
              const double dpiv = d.cwiseAbs().maxCoeff(&piv);
              if(dmax0 <= 0.0 || dpiv <= cd_thresh*dmax0)
                break;

              const double dp = d(piv);
              const double s = (dp >= 0.0) ? 1.0 : -1.0;

              // Residual column: W(:,piv) with the vectors found so far removed
              helfem::Vector col(W.col(piv));
              for(size_t q=0;q<Bcols.size();q++)
                col -= sgn[q]*Bcols[q](piv)*Bcols[q];
              col /= std::sqrt(std::abs(dp));

              // Deflate the diagonal
              d.array() -= s*col.array().square();
              d(piv) = 0.0;

              Bcols.push_back(col);
              sgn.push_back(s);
            }

            const Eigen::Index r = (Eigen::Index) Bcols.size();
            helfem::Matrix B(N, r);
            helfem::Vector sigma(r);
            for(Eigen::Index p=0;p<r;p++) {
              B.col(p) = Bcols[p];
              sigma(p) = sgn[p];
            }

            cd_B[ilm*Nel+iel]     = B;
            cd_sigma[ilm*Nel+iel] = sigma;

            // Exchange layouts; see cd_KW in basis.h. With Ni functions in
            // the element, M0_p(i,j) = B(j*Ni+i, p) and M2_p(i,j) =
            // B(Ni^2+j*Ni+i, p). For the stacked index a = c*Ni+b (channel
            // c, function b), [M0' M2'](j,a) = B(c*Ni^2+j*Ni+b, p) and
            // [M0'; M2'](a,j) = B(a*Ni+j, p).
            const Eigen::Index Ni = (Eigen::Index) std::lround(std::sqrt((double) n));
            if(Ni*Ni != n)
              throw std::logic_error("In-element integral block is not Nprim^2 square.\n");
            helfem::Matrix KW(Ni*r, 2*Ni), KV(r*2*Ni, Ni);
            for(Eigen::Index p=0;p<r;p++)
              for(Eigen::Index c=0;c<2;c++)
                for(Eigen::Index b=0;b<Ni;b++)
                  for(Eigen::Index j=0;j<Ni;j++) {
                    const Eigen::Index a = c*Ni+b;
                    KW(j+Ni*p, a) = B(c*n+j*Ni+b, p);
                    KV(p+r*a, j) = sigma(p)*B(a*Ni+j, p);
                  }
            cd_KW[ilm*Nel+iel] = KW;
            cd_KV[ilm*Nel+iel] = KV;
          }
        }

        // No exchange-ordered tensor is built. The exchange PAIRING of these
        // integrals is full rank -- 225 of 225 for 15-node LIPs -- so it
        // cannot be compressed directly. Instead the factorization above puts
        // the integrals in DF/RI form, and exchange() gets K from the standard
        // RI-K contraction, which needs only cd_B / cd_sigma.
        (void) exchange;
      }

      std::vector<double> TwoDBasis::build_LMfac_abs() const {
        const double Rhalf5_4pi = 4.0 * M_PI * std::pow(Rhalf_, 5);
        std::vector<double> tbl(lm_map.size());
        for(size_t i = 0; i < lm_map.size(); ++i) {
          const int L  = lm_map[i].first;
          const int Ma = lm_map[i].second;  // |M|
          double fr = 1.0;
          for(int p = L + Ma; p > L - Ma; --p) fr *= p;
          tbl[i] = Rhalf5_4pi / fr;
        }
        return tbl;
      }

      size_t TwoDBasis::lmind(int L, int M, bool check) const {
        // Switch to |M|
        M=std::abs(M);
        // Find index in the L,|M| table
        lmidx_t p(L,M);
        std::vector<lmidx_t>::const_iterator low(std::lower_bound(lm_map.begin(),lm_map.end(),p,lm_less));
        if(check && low == lm_map.end()) {
          std::ostringstream oss;
          oss << "Could not find L=" << p.first << ", |M|= " << p.second << " on the list!\n";
          throw std::logic_error(oss.str());
        }
        // Index is
        size_t idx(low-lm_map.begin());
        // When check==false callers use idx == lm_map.size() as a
        // "not-found sentinel". Do not touch lm_map[idx] in that path
        // -- with libstdc++'s hardened operator[] (GCC 16 default) an
        // OOB access on operator[] is a hard abort even though the value
        // would just be compared and discarded.
        if (idx == lm_map.size())
          return idx;
        if(check && (lm_map[idx].first != L || lm_map[idx].second != M)) {
          std::ostringstream oss;
          oss << "Map error: tried to get L = " << L << ", M = " << M << " but got instead L = " << lm_map[idx].first << ", M = " << lm_map[idx].second << "!\n";
          throw std::logic_error(oss.str());
        }

        return idx;
      }

      size_t TwoDBasis::LMind(int L, int M, bool check) const {
        // Find index in the L,M table
        lmidx_t p(L,M);
        std::vector<lmidx_t>::const_iterator low(std::lower_bound(LM_map.begin(),LM_map.end(),p));
        if(check && low == LM_map.end()) {
          std::ostringstream oss;
          oss << "Could not find L=" << p.first << ", M= " << p.second << " on the list!\n";
          throw std::logic_error(oss.str());
        }
        // Index is
        size_t idx(low-LM_map.begin());
        // See lmind() above: guard the operator[] access when idx == size.
        if (idx == LM_map.size())
          return idx;
        if(check && (LM_map[idx].first != L || LM_map[idx].second != M)) {
          std::ostringstream oss;
          oss << "Map error: tried to get L = " << L << ", M = " << M << " but got instead L = " << LM_map[idx].first << ", M = " << LM_map[idx].second << "!\n";
          throw std::logic_error(oss.str());
        }

        return idx;
      }

      static double factorial_ratio(int pmax, int pmin) {
        // Check consistency of arguments
        if(pmax < pmin)
          return 1.0/factorial_ratio(pmin, pmax);

        // Calculate ratio
        double r=1.0;
        for(int p=pmax;p>pmin;p--)
          r*=p;

        return r;
      }

      std::vector<std::vector<size_t>> TwoDBasis::nonzero_blocks(const helfem::Matrix & P) const {
        const size_t Nang(lval_.size()), Nrad(radial_.Nbf());
        std::vector<std::vector<size_t>> rows(Nang);
        for(size_t iang=0;iang<Nang;iang++)
          for(size_t lang=0;lang<Nang;lang++)
            if(P.block(iang*Nrad,lang*Nrad,Nrad,Nrad).norm() >= 10*DBL_EPSILON)
              rows[iang].push_back(lang);
        return rows;
      }

      std::vector<char> TwoDBasis::coulomb_aux(const std::vector<helfem::Matrix> & Paux0,
                                               const std::vector<helfem::Matrix> & Paux2,
                                               std::vector<helfem::Matrix> & Jaux0,
                                               std::vector<helfem::Matrix> & Jaux2) const {
        const size_t Nel(radial_.Nel());
        const size_t Nkey(2*lm_map.size());

        // Cache the angular prefactor 4*pi*Rhalf_^5 / ((L+|M|)!/(L-|M|)!) for
        // every (L, |M|) in the lm_map. The (-1)^M sign is applied at the
        // lookup site since lm_map is indexed by |M| only. pow(Rhalf_,5) and
        // the factorial loop both dominated the inner-loop cost otherwise.
        const std::vector<double> LMfac_abs = build_LMfac_abs();

        // The density enters only through its element-diagonal radial
        // blocks, and the potential of a multipole is multiplicative, so J
        // comes out element-diagonal as well; nothing else is formed. An
        // element keeps its own copy of the node it shares with a
        // neighbour, as the per-element integrals expect, and the assembly
        // sums them.
        Jaux0.assign(Nkey*Nel, helfem::Matrix());
        Jaux2.assign(Nkey*Nel, helfem::Matrix());
        std::vector<char> used(Nkey, 0);

        // Each key writes only its own helpers.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(size_t key=0;key<Nkey;key++) {
          if(!Paux0[key*Nel].size())
            continue;
          used[key] = 1;

          const size_t ilm(key/2);
          const int M((key & 1) ? -lm_map[ilm].second : lm_map[ilm].second);
          const double signM = (M & 1) ? -1.0 : 1.0;
          const double LMfac(signM * LMfac_abs[ilm]);

          for(size_t iel=0;iel<Nel;iel++) {
            const Eigen::Index Ni(Paux0[key*Nel+iel].rows());
            Jaux0[key*Nel+iel] = helfem::Matrix::Zero(Ni,Ni);
            Jaux2[key*Nel+iel] = helfem::Matrix::Zero(Ni,Ni);
          }

          // Loop over input elements
          for(size_t jel=0;jel<Nel;jel++) {
            const helfem::Matrix & Psub0 = Paux0[key*Nel+jel];
            const helfem::Matrix & Psub2 = Paux2[key*Nel+jel];
            const size_t Nj(Psub0.rows());

            // Contract integrals
            double jsmall0 = LMfac*(disjoint_P0[ilm*Nel+jel]*Psub0).trace();
            double jbig0 = LMfac*(disjoint_Q0[ilm*Nel+jel]*Psub0).trace();
            double jsmall2 = LMfac*(disjoint_P2[ilm*Nel+jel]*Psub2).trace();
            double jbig2 = LMfac*(disjoint_Q2[ilm*Nel+jel]*Psub2).trace();

            // Increment J: jel>iel
            double ifac0(jbig0 - jbig2);
            double ifac2(-jbig0 + jbig2);
            for(size_t iel=0;iel<jel;iel++) {
              Jaux0[key*Nel+iel]+=ifac0*disjoint_P0[ilm*Nel+iel];
              Jaux2[key*Nel+iel]+=ifac2*disjoint_P2[ilm*Nel+iel];
            }

            // Increment J: jel<iel
            ifac0=jsmall0 - jsmall2;
            ifac2=-jsmall0 + jsmall2;
            for(size_t iel=jel+1;iel<Nel;iel++) {
              Jaux0[key*Nel+iel]+=ifac0*disjoint_Q0[ilm*Nel+iel];
              Jaux2[key*Nel+iel]+=ifac2*disjoint_Q2[ilm*Nel+iel];
            }

            // In-element contribution
            {
              const size_t iel=jel;
              const size_t Ni=Nj;

              // Column-major vectorisation of the (Nj x Nj) density blocks.
              Eigen::Map<const helfem::Vector> pv0(Psub0.data(), Psub0.size());
              Eigen::Map<const helfem::Vector> pv2(Psub2.data(), Psub2.size());

              // In-element block, from the low-rank factorization
              //   W = B diag(sigma) B',
              // applied to the 2-channel density [pv0; pv2]. This is the same
              // contraction the four T00/T02/T20/T22 matvecs used to do, at
              // O(Nprim^2 * r) instead of O(Nprim^4).
              const helfem::Matrix & B = cd_B[ilm*Nel+iel];
              const helfem::Vector & sigma = cd_sigma[ilm*Nel+iel];
              const Eigen::Index nn = (Eigen::Index) (Ni*Ni);

              helfem::Vector p2ch(2*nn);
              p2ch.head(nn) = pv0;
              p2ch.tail(nn) = pv2;

              helfem::Vector c = B.transpose()*p2ch;
              c.array() *= sigma.array();
              const helfem::Vector jv2ch = LMfac*(B*c);

              // Reshape back to (Ni x Ni), column-major
              Jaux0[key*Nel+iel] += Eigen::Map<const helfem::Matrix>(jv2ch.data(), Ni, Ni);
              Jaux2[key*Nel+iel] += Eigen::Map<const helfem::Matrix>(jv2ch.data()+nn, Ni, Ni);
            }
          }
        }
        return used;
      }

      helfem::Matrix TwoDBasis::coulomb(const helfem::Matrix & P_in) const {
        if(!cd_B.size())
          throw std::logic_error("Primitive teis have not been computed!\n");

        // Eigen throughout: no arma bridge on the Fock path.
        const helfem::Matrix P(expand_boundaries(P_in));

        // Number of radial elements
        const size_t Nel(radial_.Nel());
        // Number of radial functions
        const size_t Nrad(radial_.Nbf());
        const size_t Nang(lval_.size());
        const size_t Nkey(2*lm_map.size());

        // Only the nonzero density blocks contribute; a CASSCF pair
        // density, for one, lives in a single (m_v, m_w) sector.
        const std::vector<std::vector<size_t>> Prow(nonzero_blocks(P));
        std::vector<char> Pnz(Nang*Nang, 0);
        for(size_t kang=0;kang<Nang;kang++)
          for(size_t lang : Prow[kang])
            Pnz[kang*Nang+lang] = 1;

        // Contract the density's element blocks with the angular couplings,
        // per (L,M) key of ang_cpl. Each key writes only its own blocks.
        std::vector<helfem::Matrix> Paux0(Nkey*Nel), Paux2(Nkey*Nel);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(size_t key=0;key<Nkey;key++)
          for(size_t kang=0;kang<Nang;kang++)
            for(const AngCpl & c : ang_cpl[key][kang]) {
              if(!Pnz[kang*Nang+c.other])
                continue;
              for(size_t iel=0;iel<Nel;iel++) {
                size_t ifirst, ilast;
                radial_.idx(iel,ifirst,ilast);
                const Eigen::Index Ni(ilast-ifirst+1);
                if(!Paux0[key*Nel+iel].size()) {
                  Paux0[key*Nel+iel] = helfem::Matrix::Zero(Ni,Ni);
                  Paux2[key*Nel+iel] = helfem::Matrix::Zero(Ni,Ni);
                }
                const auto Pb = P.block(kang*Nrad+ifirst,c.other*Nrad+ifirst,Ni,Ni);
                Paux0[key*Nel+iel] += c.u0*Pb;
                Paux2[key*Nel+iel] += c.u1*Pb;
              }
            }

        std::vector<helfem::Matrix> Jaux0, Jaux2;
        const std::vector<char> used(coulomb_aux(Paux0, Paux2, Jaux0, Jaux2));

        // Full Coulomb matrix: J(i,j) = sum_{L,M} u(j,i;L,M) Jaux[L,M],
        // M = m_j - m_i. Each j writes only its own block column.
        helfem::Matrix J(helfem::Matrix::Zero(Ndummy(),Ndummy()));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(size_t jang=0;jang<Nang;jang++)
          for(size_t key=0;key<Nkey;key++) {
            if(!used[key])
              continue;
            for(const AngCpl & c : ang_cpl[key][jang])
              for(size_t iel=0;iel<Nel;iel++) {
                size_t ifirst, ilast;
                radial_.idx(iel,ifirst,ilast);
                const size_t Ni(ilast-ifirst+1);
                J.block(c.other*Nrad+ifirst,jang*Nrad+ifirst,Ni,Ni) +=
                    c.u0*Jaux0[key*Nel+iel] + c.u1*Jaux2[key*Nel+iel];
              }
          }

        return remove_boundaries(J);
      }

      TwoDBasis::CoulombBlocks TwoDBasis::coulomb_blocks(const helfem::Matrix & A_in, const helfem::Matrix & B_in) const {
        if(!cd_B.size())
          throw std::logic_error("Primitive teis have not been computed!\n");
        if(A_in.rows() != (Eigen::Index) pure_idx.size() || B_in.rows() != A_in.rows() || B_in.cols() != A_in.cols())
          throw std::logic_error("coulomb_blocks: the factors do not match the basis or each other.\n");

        const size_t Nel(radial_.Nel());
        const size_t Nrad(radial_.Nbf());
        const size_t Nang(lval_.size());
        const size_t Nkey(2*lm_map.size());

        // The factors with the boundary functions put back, as zero rows
        helfem::Matrix A(helfem::Matrix::Zero(Ndummy(), A_in.cols())), B(helfem::Matrix::Zero(Ndummy(), B_in.cols()));
        for(size_t i=0;i<pure_idx.size();i++) {
          A.row(pure_idx[i]) = A_in.row(i);
          B.row(pure_idx[i]) = B_in.row(i);
        }
        // Channels where each factor is nonzero
        std::vector<char> Anz(Nang), Bnz(Nang);
        for(size_t iang=0;iang<Nang;iang++) {
          Anz[iang] = A.middleRows(iang*Nrad,Nrad).norm() >= 10*DBL_EPSILON;
          Bnz[iang] = B.middleRows(iang*Nrad,Nrad).norm() >= 10*DBL_EPSILON;
        }

        // Element blocks of the density, A_k B_l^T, contracted with the
        // angular couplings as in coulomb()
        std::vector<helfem::Matrix> Paux0(Nkey*Nel), Paux2(Nkey*Nel);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for(size_t key=0;key<Nkey;key++)
          for(size_t kang=0;kang<Nang;kang++) {
            if(!Anz[kang])
              continue;
            for(const AngCpl & c : ang_cpl[key][kang]) {
              if(!Bnz[c.other])
                continue;
              for(size_t iel=0;iel<Nel;iel++) {
                size_t ifirst, ilast;
                radial_.idx(iel,ifirst,ilast);
                const Eigen::Index Ni(ilast-ifirst+1);
                if(!Paux0[key*Nel+iel].size()) {
                  Paux0[key*Nel+iel] = helfem::Matrix::Zero(Ni,Ni);
                  Paux2[key*Nel+iel] = helfem::Matrix::Zero(Ni,Ni);
                }
                const helfem::Matrix Pb = A.block(kang*Nrad+ifirst,0,Ni,A.cols())
                    * B.block(c.other*Nrad+ifirst,0,Ni,B.cols()).transpose();
                Paux0[key*Nel+iel] += c.u0*Pb;
                Paux2[key*Nel+iel] += c.u1*Pb;
              }
            }
          }

        std::vector<helfem::Matrix> Jaux0, Jaux2;
        const std::vector<char> used(coulomb_aux(Paux0, Paux2, Jaux0, Jaux2));

        // Assemble per channel column, as coulomb() does into the dense J
        CoulombBlocks J;
        J.col.resize(Nang);
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
          std::vector<long> pos(Nang, -1);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
          for(size_t jang=0;jang<Nang;jang++) {
            auto & col = J.col[jang];
            for(size_t key=0;key<Nkey;key++) {
              if(!used[key])
                continue;
              for(const AngCpl & c : ang_cpl[key][jang]) {
                if(pos[c.other] < 0) {
                  pos[c.other] = col.size();
                  std::vector<helfem::Matrix> blk(Nel);
                  for(size_t iel=0;iel<Nel;iel++)
                    blk[iel] = helfem::Matrix::Zero(Jaux0[key*Nel+iel].rows(), Jaux0[key*Nel+iel].cols());
                  col.emplace_back(c.other, std::move(blk));
                }
                auto & blk = col[pos[c.other]].second;
                for(size_t iel=0;iel<Nel;iel++)
                  blk[iel] += c.u0*Jaux0[key*Nel+iel] + c.u1*Jaux2[key*Nel+iel];
              }
            }
            for(const auto & e : col)
              pos[e.first] = -1;
          }
        }
        return J;
      }

      helfem::Matrix TwoDBasis::apply(const CoulombBlocks & J, const helfem::Matrix & X_in, bool transpose) const {
        const size_t Nel(radial_.Nel());
        const size_t Nrad(radial_.Nbf());
        const size_t Nang(lval_.size());
        if(X_in.rows() != (Eigen::Index) pure_idx.size() || J.col.size() != Nang)
          throw std::logic_error("TwoDBasis::apply: the operands do not match the basis.\n");

        helfem::Matrix X(helfem::Matrix::Zero(Ndummy(), X_in.cols()));
        for(size_t i=0;i<pure_idx.size();i++)
          X.row(pure_idx[i]) = X_in.row(i);

        // J(i,j) lives in column j, so J^T X is written column by column
        // and parallelizes over j; J X is written to rows i, which the
        // columns share, and stays serial. Both are a few element-block
        // products per channel pair.
        helfem::Matrix Y(helfem::Matrix::Zero(Ndummy(), X.cols()));
        auto block_product = [&](size_t jang) {
          for(const auto & e : J.col[jang])
            for(size_t iel=0;iel<Nel;iel++) {
              size_t ifirst, ilast;
              radial_.idx(iel,ifirst,ilast);
              const Eigen::Index Ni(ilast-ifirst+1);
              if(transpose)
                Y.middleRows(jang*Nrad+ifirst,Ni).noalias() += e.second[iel].transpose()*X.middleRows(e.first*Nrad+ifirst,Ni);
              else
                Y.middleRows(e.first*Nrad+ifirst,Ni).noalias() += e.second[iel]*X.middleRows(jang*Nrad+ifirst,Ni);
            }
        };
        if(transpose) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
          for(size_t jang=0;jang<Nang;jang++)
            block_product(jang);
        } else {
          for(size_t jang=0;jang<Nang;jang++)
            block_product(jang);
        }

        helfem::Matrix Yp(pure_idx.size(), X.cols());
        for(size_t i=0;i<pure_idx.size();i++)
          Yp.row(i) = Y.row(pure_idx[i]);
        return Yp;
      }

      helfem::Matrix TwoDBasis::exchange(const helfem::Matrix & P_in, bool mirror_symmetric) const {
        if(!cd_B.size())
          throw std::logic_error("Primitive teis have not been computed!\n");

        // Eigen throughout: no arma bridge on the Fock path.
        const helfem::Matrix P(expand_boundaries(P_in));

        // Number of radial elements
        size_t Nel(radial_.Nel());
        // Number of radial basis functions
        size_t Nrad(radial_.Nbf());

        // Pre-compute the (L, |M|) angular prefactor table once per call so
        // the inner loop reduces to a vector lookup + sign branch.
        const std::vector<double> LMfac_abs = build_LMfac_abs();

        // Full exchange matrix. Each jang writes its own block row, so
        // the parallel accumulation into K is race-free.
        helfem::Matrix K(helfem::Matrix::Zero(Ndummy(),Ndummy()));

        const size_t Nang = lval_.size();

        // Nonzero density blocks, by row (Prow[i] lists the l with
        // P(i,l) != 0), and bucketed by dm = m_i - m_l for the mirror
        // test below. Each block norm is taken once per build.
        const int mabs = absm_max();
        const int dmoff = 2*mabs;
        const std::vector<std::vector<size_t>> Prow(nonzero_blocks(P));
        std::vector<std::vector<std::pair<size_t,size_t>>> pairs_by_dm(4*mabs+1);
        for(size_t iang=0;iang<Nang;iang++)
          for(size_t lang : Prow[iang])
            pairs_by_dm[mval_(iang)-mval_(lang)+dmoff].emplace_back(iang,lang);

        // The (l,-m) partner of each angular channel.
        std::vector<size_t> mirror_ang(Nang, Nang);
        for(size_t a1=0;a1<Nang;a1++)
          for(size_t b1=0;b1<Nang;b1++)
            if(lval_(b1)==lval_(a1) && mval_(b1)==-mval_(a1)) { mirror_ang[a1]=b1; break; }

        // Build only the m >= 0 half of K and mirror it (see below) when
        // the density is diagonal in m and the same in its +m and -m
        // blocks. The driver asserts that through absm_symmetric for a
        // --symmetry=3 SCF; otherwise it is detected here, which is what
        // lets a perturbed density such as a CASSCF's -- built from
        // rotations tied between the +m and -m partners -- take the
        // shortcut too, while a pair density between them, which carries
        // dm != 0, does not.
        bool mirror = absm_symmetric || mirror_symmetric;
        if(!mirror) {
          // Symmetric to roundoff, which is set by the size of the density
          // as a whole: a block is a sum over orbitals that the +m and -m
          // images accumulate in different orders, so its own maximum can
          // be far below the terms it was summed from.
          const double Ptol = 10*DBL_EPSILON*P.cwiseAbs().maxCoeff();
          mirror = true;
          for(int dm=-2*mabs;dm<=2*mabs && mirror;dm++)
            if(dm != 0 && !pairs_by_dm[dm+dmoff].empty())
              mirror = false;
          for(size_t ip=0;ip<pairs_by_dm[dmoff].size() && mirror;ip++) {
            const size_t iang = pairs_by_dm[dmoff][ip].first;
            const size_t lang = pairs_by_dm[dmoff][ip].second;
            const size_t im = mirror_ang[iang], lm = mirror_ang[lang];
            if(im == Nang || lm == Nang ||
               (P.block(iang*Nrad,lang*Nrad,Nrad,Nrad) - P.block(im*Nrad,lm*Nrad,Nrad,Nrad)).cwiseAbs().maxCoeff()
               > Ptol)
              mirror = false;
          }
        }

        // Angular couplings. Output block (j,k) receives density block
        // (i,l) through each (L,M), M = mj-mi = mk-ml, with the 2x2
        // channel weights
        //   LMfac(L,M) u_x(j,i;L,M) u_y(k,l;L,M),   u_0 = mod_coeff, u_1 = coeff,
        // a product of a (j,i) and a (k,l) factor. The angular sum is
        // therefore two stages per (j,L,M):
        //   X_x[l]  = sum_i u_x(j,i) P(i,l)
        //   R_xy[k] = sum_l X_x[l] u_y(k,l)
        // and the second is one GEMM over vectorized radial blocks.
        // Summing all four factors directly over (i,l) for every (j,k),
        // as this used to, cost O(couplings^2) Nrad^2 additions and two
        // Gaunt lookups each, which after the RI-K rewrite below was
        // half of the exchange build.
        //
        // ang_cpl[2*ilm + (M<0)][j] lists the channels i that j couples
        // to through (L,M), with u_0 and u_1. The same list serves (k,l).
        const size_t Nlm = lm_map.size();
        const auto & cpl = ang_cpl;

        const size_t Nrad2(Nrad*Nrad);
        // The in-element exchange tensor of the current (L,M), per element
        std::vector<helfem::Matrix> Gel(Nel);
        for(size_t iel=0;iel<Nel;iel++) {
          size_t ifirst, ilast;
          radial_.idx(iel,ifirst,ilast);
          if(cd_KV[iel].cols() != (Eigen::Index) (ilast-ifirst+1))
            throw std::logic_error("In-element integral factors do not match the element.\n");
        }

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
          // Position of a channel in the l list of the current (j,L,M),
          // per sign of M, or -1.
          std::vector<long> lpos[2] = {std::vector<long>(Nang,-1), std::vector<long>(Nang,-1)};
          std::vector<size_t> Lset[2], Kset;
          helfem::Matrix X, U, Y, T, Wt, Vt, H, Rall, Kall;

          for(size_t ilm=0;ilm<Nlm;ilm++) {
            // The in-element integrals of this (L,M) in exchange order,
            //   G_e[(j,k),(a,b)] = sum_p W_p(j,a) V_p(b,k),
            // so that vec K(j,k) = -G_e vec Rb for every output block at
            // once (see the contraction below). Stored for every (L,M),
            // G_e grows as nnodes^4, which is why compute_tei keeps only
            // the Cholesky factors; one (L,M) at a time it is a few MB.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for(size_t iel=0;iel<Nel;iel++) {
              const helfem::Matrix & KW = cd_KW[ilm*Nel+iel];
              const helfem::Matrix & KV = cd_KV[ilm*Nel+iel];
              const Eigen::Index Ni(KV.cols()), Ni2(Ni*Ni), r(KW.rows()/Ni);
              // Wt(j+Ni*a, p) = W_p(j,a), Vt(b+2Ni*k, p) = V_p(b,k)
              Wt.resize(2*Ni2, r);
              Vt.resize(2*Ni2, r);
              for(Eigen::Index p=0;p<r;p++)
                for(Eigen::Index a=0;a<2*Ni;a++)
                  for(Eigen::Index j=0;j<Ni;j++) {
                    Wt(j+Ni*a, p) = KW(j+Ni*p, a);
                    Vt(a+2*Ni*j, p) = KV(p+r*a, j);
                  }
              H.noalias() = Wt*Vt.transpose();
              helfem::Matrix & G = Gel[iel];
              G.resize(Ni2, 4*Ni2);
              for(Eigen::Index k=0;k<Ni;k++)
                for(Eigen::Index b=0;b<2*Ni;b++)
                  for(Eigen::Index a=0;a<2*Ni;a++)
                    for(Eigen::Index j=0;j<Ni;j++)
                      G(j+Ni*k, a+2*Ni*b) = H(j+Ni*a, b+2*Ni*k);
            }

            const int Mabs(lm_map[ilm].second);
            const int nsign(Mabs ? 2 : 1);

            // Each j writes only its own rows of K, and the (L,M) are
            // taken in order, so the threads share nothing and the
            // result does not depend on the schedule.
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
            for(size_t jang=0;jang<Nang;jang++) {
              // With a +-m symmetric density, K(-m,-m) is the mirror
              // image of K(+m,+m): the same radial problem with every m
              // negated, and the Gaunt couplings are invariant under a
              // global m negation. Build the m >= 0 half and copy.
              if(mirror && mval_(jang) < 0)
                continue;

              // Density columns l reached from j, per sign of M
              for(int s=0;s<nsign;s++) {
                Lset[s].clear();
                for(const AngCpl & c : cpl[2*ilm+s][jang])
                  for(size_t l : Prow[c.other])
                    if(lpos[s][l] < 0) {
                      lpos[s][l] = Lset[s].size();
                      Lset[s].push_back(l);
                    }
              }
              // Output columns k reached from those l
              Kset.clear();
              for(size_t kang=0;kang<Nang;kang++) {
                if(mirror && mval_(kang) < 0)
                  continue;
                bool hit = false;
                for(int s=0;s<nsign && !hit;s++)
                  for(const AngCpl & c : cpl[2*ilm+s][kang])
                    if(lpos[s][c.other] >= 0) { hit = true; break; }
                if(hit)
                  Kset.push_back(kang);
              }
              const Eigen::Index nK(Kset.size());

              if(nK) {
                // Y holds R_xy[k] as column y*nK+k, rows x*Nrad2.., each
                // a column-major Nrad x Nrad block.
                Y.setZero(2*Nrad2, 2*nK);
                for(int s=0;s<nsign;s++) {
                  const Eigen::Index nL(Lset[s].size());
                  if(!nL)
                    continue;
                  const int M(s ? -Mabs : Mabs);
                  const double LMfac(((M & 1) ? -1.0 : 1.0) * LMfac_abs[ilm]);

                  X.setZero(2*Nrad2, nL);
                  for(const AngCpl & c : cpl[2*ilm+s][jang])
                    for(size_t l : Prow[c.other]) {
                      const auto Pb = P.block(c.other*Nrad, l*Nrad, Nrad, Nrad);
                      double * x = X.col(lpos[s][l]).data();
                      Eigen::Map<helfem::Matrix>(x, Nrad, Nrad) += c.u0*Pb;
                      Eigen::Map<helfem::Matrix>(x+Nrad2, Nrad, Nrad) += c.u1*Pb;
                    }

                  U.setZero(nL, 2*nK);
                  for(Eigen::Index ik=0;ik<nK;ik++)
                    for(const AngCpl & c : cpl[2*ilm+s][Kset[ik]])
                      if(lpos[s][c.other] >= 0) {
                        U(lpos[s][c.other], ik) = LMfac*c.u0;
                        U(lpos[s][c.other], nK+ik) = LMfac*c.u1;
                      }

                  Y.noalias() += X*U;
                }
              }

              for(int s=0;s<nsign;s++)
                for(size_t l : Lset[s])
                  lpos[s][l] = -1;

              if(!nK)
                continue;

              // Radial contraction into K(j,k). Within an element,
              //   K(j,k) = (jk;il) R(i,l)
              // (the complex conjugation hits i and l, as in the density
              // matrix), with the integrals in RI form
              //   T_ab[(i,j),(k,l)] = s_ab sum_P sigma_P M^P_a[i,j] M^P_b[k,l],
              // s_00 = s_22 = +1, s_02 = s_20 = -1 the signs of the 2-channel
              // kernel, which cancel against those in R'_ab: R_xy above
              // carries none. So K(j,k) = -sum_p W_p Rb V_p, with
              // W_p = [M0' M2'], V_p = sigma_p [M0'; M2'] (cd_KW, cd_KV) and
              // Rb = [R00 R01; R10 R11]. With r ~ 2 Ni vectors that is
              // 12 r Ni^3 ~ 24 Ni^4 flops per output block, in two small
              // GEMMs; the same contraction through G_e is 8 Ni^4 flops, and
              // one GEMM for all the blocks of this (j,L,M).
              for(size_t iel=0;iel<Nel;iel++) {
                size_t ifirst, ilast;
                radial_.idx(iel,ifirst,ilast);
                const Eigen::Index Ni(ilast-ifirst+1);
                const helfem::Matrix & G = Gel[iel];
                Rall.resize(4*Ni*Ni, nK);
                for(Eigen::Index ik=0;ik<nK;ik++) {
                  Eigen::Map<helfem::Matrix> Rb(Rall.col(ik).data(), 2*Ni, 2*Ni);
                  Rb.topLeftCorner(Ni,Ni)     = Eigen::Map<const helfem::Matrix>(Y.col(ik).data(), Nrad, Nrad).block(ifirst,ifirst,Ni,Ni);
                  Rb.topRightCorner(Ni,Ni)    = Eigen::Map<const helfem::Matrix>(Y.col(nK+ik).data(), Nrad, Nrad).block(ifirst,ifirst,Ni,Ni);
                  Rb.bottomLeftCorner(Ni,Ni)  = Eigen::Map<const helfem::Matrix>(Y.col(ik).data()+Nrad2, Nrad, Nrad).block(ifirst,ifirst,Ni,Ni);
                  Rb.bottomRightCorner(Ni,Ni) = Eigen::Map<const helfem::Matrix>(Y.col(nK+ik).data()+Nrad2, Nrad, Nrad).block(ifirst,ifirst,Ni,Ni);
                }
                Kall.noalias() = G*Rall;
                for(Eigen::Index ik=0;ik<nK;ik++)
                  K.block(jang*Nrad+ifirst,Kset[ik]*Nrad+ifirst,Ni,Ni) -= Eigen::Map<const helfem::Matrix>(Kall.col(ik).data(), Ni, Ni);
              }

              // Between elements the integrals are separable: when
              // r(iel) > r(jel), iel gets Q and jel gets P. The 0-2 cross
              // terms carry the kernel's minus sign.
              for(Eigen::Index ik=0;ik<nK;ik++) {
                const size_t kang(Kset[ik]);
                const Eigen::Map<const helfem::Matrix> R00(Y.col(ik).data(), Nrad, Nrad);
                const Eigen::Map<const helfem::Matrix> R10(Y.col(ik).data()+Nrad2, Nrad, Nrad);
                const Eigen::Map<const helfem::Matrix> R01(Y.col(nK+ik).data(), Nrad, Nrad);
                const Eigen::Map<const helfem::Matrix> R11(Y.col(nK+ik).data()+Nrad2, Nrad, Nrad);

                for(size_t iel=0;iel<Nel;iel++) {
                  size_t ifirst, ilast;
                  radial_.idx(iel,ifirst,ilast);
                  for(size_t jel=0;jel<Nel;jel++) {
                    if(iel == jel)
                      continue;
                    size_t jfirst, jlast;
                    radial_.idx(jel,jfirst,jlast);
                    const size_t Ni(ilast-ifirst+1);
                    const size_t Nj(jlast-jfirst+1);
                    auto Kb = K.block(jang*Nrad+ifirst,kang*Nrad+jfirst,Ni,Nj);

                    const helfem::Matrix & iint0=(iel>jel) ? disjoint_Q0[ilm*Nel+iel] : disjoint_P0[ilm*Nel+iel];
                    const helfem::Matrix & iint2=(iel>jel) ? disjoint_Q2[ilm*Nel+iel] : disjoint_P2[ilm*Nel+iel];
                    const helfem::Matrix & jint0=(iel>jel) ? disjoint_P0[ilm*Nel+jel] : disjoint_Q0[ilm*Nel+jel];
                    const helfem::Matrix & jint2=(iel>jel) ? disjoint_P2[ilm*Nel+jel] : disjoint_Q2[ilm*Nel+jel];

                    // (Niel x Njel) = (Niel x Njel) x (Njel x Njel)
                    T.noalias() = R00.block(ifirst,jfirst,Ni,Nj)*jint0.transpose();
                    T.noalias() -= R01.block(ifirst,jfirst,Ni,Nj)*jint2.transpose();
                    Kb.noalias() -= iint0*T;

                    T.noalias() = R10.block(ifirst,jfirst,Ni,Nj)*jint0.transpose();
                    T.noalias() -= R11.block(ifirst,jfirst,Ni,Nj)*jint2.transpose();
                    Kb.noalias() += iint2*T;
                  }
                }
              }
            }
          }
        }

        // Mirror the m >= 0 half onto the negative-m output blocks.
        // Channel (l,m) pairs with (l,-m); K(-mj,-mk) = K(mj,mk).
        //
        // How much this can save is set by the block structure, not by
        // this implementation. Whenever the density is block diagonal
        // in m -- every symmetry >= 1 case -- so is K, so the build
        // touches
        //     n0^2 + 2 sum_{m>0} nm^2
        // output blocks (nm = shells of that |m|), of which the mirror
        // removes sum_{m>0} nm^2. The ratio approaches 2 only when the
        // m = 0 channel is negligible, and in the usual angular bases
        // m = 0 carries the MOST shells, so the ceiling is well below:
        //     N2  lmax=13,9       358 -> 277 blocks   1.29x
        //     Cu2 lmax=46,34,28  5979 -> 4094 blocks  1.46x
        // Counting the work deterministically (output blocks, radial
        // contractions and multiply flops) reproduces those ratios
        // exactly, so the mirror already delivers everything the
        // structure allows. Wall-clock comparisons suggest a shortfall
        // only because a loaded machine adds +-20% between builds.
        if(mirror) {
          for(size_t jang=0;jang<Nang;jang++) {
            if(mval_(jang) >= 0) continue;
            const size_t jm = mirror_ang[jang];
            if(jm==Nang) continue;
            for(size_t kang=0;kang<Nang;kang++) {
              if(mval_(kang) >= 0) continue;
              const size_t km = mirror_ang[kang];
              if(km==Nang) continue;
              K.block(jang*Nrad,kang*Nrad,Nrad,Nrad) =
                  K.block(jm*Nrad,km*Nrad,Nrad,Nrad);
            }
          }
        }

        return remove_boundaries(K);
      }

      helfem::Matrix TwoDBasis::remove_boundaries(const helfem::Matrix & Fnob) const {
        const Eigen::Index N = (Eigen::Index) Ndummy();
        if(Fnob.rows() != N || Fnob.cols() != N) {
          std::ostringstream oss;
          oss << "Matrix does not have expected size! Got " << Fnob.rows() << " x " << Fnob.cols() << ", expected " << N << " x " << N << "!\n";
          throw std::logic_error(oss.str());
        }
        const Eigen::Index n = (Eigen::Index) pure_idx.size();
        helfem::Matrix Fpure(n, n);
        for(Eigen::Index j=0;j<n;j++)
          for(Eigen::Index i=0;i<n;i++)
            Fpure(i,j) = Fnob(pure_idx[i], pure_idx[j]);
        return Fpure;
      }

      helfem::Matrix TwoDBasis::expand_boundaries(const helfem::Matrix & Ppure) const {
        const Eigen::Index n = (Eigen::Index) pure_idx.size();
        if(Ppure.rows() != n || Ppure.cols() != n) {
          std::ostringstream oss;
          oss << "Matrix does not have expected size! Got " << Ppure.rows() << " x " << Ppure.cols() << ", expected " << n << " x " << n << "!\n";
          throw std::logic_error(oss.str());
        }
        helfem::Matrix Pnob(helfem::Matrix::Zero((Eigen::Index) Ndummy(), (Eigen::Index) Ndummy()));
        for(Eigen::Index j=0;j<n;j++)
          for(Eigen::Index i=0;i<n;i++)
            Pnob(pure_idx[i], pure_idx[j]) = Ppure(i,j);
        return Pnob;
      }

      Eigen::MatrixXcd TwoDBasis::eval_bf(size_t iel, size_t irad, double cth, double phi) const {
        // Evaluate spherical harmonics
        Eigen::VectorXcd sph(lval_.size());
        for(size_t i=0;i<(size_t) lval_.size();i++)
          sph(i)=::spherical_harmonics(lval_(i),mval_(i),cth,phi);

        // Evaluate radial functions (single quadrature point, 1 x Nc row)
        const helfem::Matrix rad(radial_.bf(iel).row(irad));
        const Eigen::Index Nc = rad.cols();

        // Form supermatrix. sph(i) is complex, rad is real -> cast rad.
        Eigen::MatrixXcd bf(rad.rows(),lval_.size()*Nc);
        for(size_t i=0;i<(size_t) lval_.size();i++)
          bf.middleCols(i*Nc,Nc)=sph(i)*rad.cast<std::complex<double>>();

        return bf;
      }

      helfem::Matrix TwoDBasis::eval_bf(size_t iel, size_t irad, double cth, int m) const {
        return eval_bf(iel, irad, cth, m, radial_.bf(iel));
      }

      helfem::Matrix TwoDBasis::eval_bf(size_t iel, size_t irad, double cth, int m, const helfem::Matrix & rad_all) const {
        // Figure out list of functions
        std::vector<size_t> flist;
        for(size_t i=0;i<(size_t) mval_.size();i++)
          if(mval_(i)==m)
            flist.push_back(i);

        // Evaluate spherical harmonics
        helfem::Vector sph(flist.size());
        for(size_t i=0;i<flist.size();i++)
          sph(i)=std::real(::spherical_harmonics(lval_(flist[i]),mval_(flist[i]),cth,0.0));

        // Radial functions at this quadrature point (1 x Nc row)
        const helfem::Matrix rad(rad_all.row(irad));
        const Eigen::Index Nc = rad.cols();

        // Form supermatrix
        helfem::Matrix bf(rad.rows(),flist.size()*Nc);
        for(size_t i=0;i<flist.size();i++)
          bf.middleCols(i*Nc,Nc)=sph(i)*rad;

        return bf;
      }

      Eigen::VectorXcd TwoDBasis::eval_bf(double mu, double cth, double phi) const {
	// Find out which element mu belongs to
	const helfem::Vector bval(radial_.bval());
	Eigen::Index iel;
	for(iel=0;iel<bval.size()-1;iel++)
	  if(bval(iel)<=mu && mu<=bval(iel+1))
	    break;
	if(iel==bval.size()-1) {
	  std::ostringstream oss;
	  oss << "mu value " << mu << " not found!\n";
	  throw std::logic_error(oss.str());
	}

	// x value is then
	helfem::Vector x(1);
	x(0)=2.0*(mu-bval(iel))/(bval(iel+1)-bval(iel)) - 1.0;

	// Evaluate spherical harmonics
        Eigen::VectorXcd sph(lval_.size());
        for(size_t i=0;i<(size_t) lval_.size();i++)
          sph(i)=::spherical_harmonics(lval_(i),mval_(i),cth,phi);
        // Evaluate radial functions (1 x Nc row)
        const helfem::Matrix rad(radial_.bf(iel,x));

	// Get indices of radial functions
	size_t ifirst, ilast;
        radial_.idx(iel,ifirst,ilast);

        // Form supermatrix. arma used trans() on a real matrix = plain
        // transpose; sph(i) is complex so cast the transposed radial row.
	Eigen::VectorXcd bf(Eigen::VectorXcd::Zero(Ndummy()));
	for(size_t i=0;i<(size_t) lval_.size();i++) {
	  bf.segment(i*radial_.Nbf()+ifirst,ilast-ifirst+1)=sph(i)*rad.transpose().cast<std::complex<double>>();
	}

	return bf(pure_idx);
      }

      void TwoDBasis::eval_df(size_t iel, size_t irad, double cth, double phi, Eigen::MatrixXcd & dr, Eigen::MatrixXcd & dth, Eigen::MatrixXcd & dphi) const {
        // Evaluate spherical harmonics
        Eigen::VectorXcd sph(lval_.size());
        for(size_t i=0;i<(size_t) lval_.size();i++)
          sph(i)=::spherical_harmonics(lval_(i),mval_(i),cth,phi);

        // Evaluate radial functions (single quadrature point, 1 x Nc rows)
        const helfem::Matrix frad(radial_.bf(iel).row(irad));
        const helfem::Matrix drad(radial_.df(iel).row(irad));
        const Eigen::Index Nc = frad.cols();

        // Form supermatrices
        dr = Eigen::MatrixXcd::Zero(frad.rows(),lval_.size()*Nc);
        dth = Eigen::MatrixXcd::Zero(frad.rows(),lval_.size()*Nc);
        dphi = Eigen::MatrixXcd::Zero(frad.rows(),lval_.size()*Nc);

        // Radial one is easy (complex scalar * real matrix -> cast)
        for(size_t i=0;i<(size_t) lval_.size();i++)
          dr.middleCols(i*Nc,Nc)=sph(i)*drad.cast<std::complex<double>>();
        // and so is phi
        for(size_t i=0;i<(size_t) lval_.size();i++)
          dphi.middleCols(i*Nc,Nc)=(std::complex<double>(0.0,mval_(i))*sph(i))*frad.cast<std::complex<double>>();
        // sin^2(theta) = (1 - cth)(1 + cth) avoids the catastrophic
        // cancellation in 1 - cth*cth when cth is close to +/- 1.
        const double sinth = std::sqrt(std::max((1.0-cth)*(1.0+cth), 0.0));
        const double cotth = (sinth > 0.0) ? cth/sinth : 0.0;

        // but theta is nastier
        for(size_t i=0;i<(size_t) lval_.size();i++) {
          int l(lval_(i));
          int m(mval_(i));

          // Angular factor
          std::complex<double> angfac(m*cotth*sph(i));
          if(mval_(i)<lval_(i))
            angfac+=sqrt((l-m)*(l+m+1))*std::exp(std::complex<double>(0,-phi))*::spherical_harmonics(lval_(i),mval_(i)+1,cth,phi);

          dth.middleCols(i*Nc,Nc)=angfac*frad.cast<std::complex<double>>();
        }
      }

      void TwoDBasis::eval_df(size_t iel, size_t irad, double cth, int m, helfem::Matrix & dr, helfem::Matrix & dth) const {
        // Functions belonging to this m block (same selection as
        // eval_bf(iel,irad,cth,m), so the columns line up).
        std::vector<size_t> flist;
        for(size_t i=0;i<(size_t) mval_.size();i++)
          if(mval_(i)==m)
            flist.push_back(i);

        // sin^2(theta) = (1 - cth)(1 + cth) avoids the catastrophic
        // cancellation in 1 - cth*cth when cth is close to +/- 1.
        const double sinth = std::sqrt(std::max((1.0-cth)*(1.0+cth), 0.0));
        const double cotth = (sinth > 0.0) ? cth/sinth : 0.0;

        // Angular factors, evaluated at phi = 0 where they are real.
        helfem::Vector sph(flist.size()), dsph(flist.size());
        for(size_t i=0;i<flist.size();i++) {
          const int l(lval_(flist[i]));
          const int mm(mval_(flist[i]));
          sph(i)=std::real(::spherical_harmonics(l,mm,cth,0.0));
          // d Y_l^m / d theta = m cot(th) Y_l^m + sqrt((l-m)(l+m+1)) Y_l^{m+1}
          // (the e^{-i phi} of the raising term is unity at phi = 0).
          double angfac = mm*cotth*sph(i);
          if(mm < l)
            angfac += std::sqrt((double)(l-mm)*(double)(l+mm+1))
                       * std::real(::spherical_harmonics(l,mm+1,cth,0.0));
          dsph(i)=angfac;
        }

        // Radial functions and their derivatives at the single radial point
        const helfem::Matrix frad(radial_.bf(iel).row(irad));
        const helfem::Matrix drad(radial_.df(iel).row(irad));
        const Eigen::Index Nc = frad.cols();

        dr = helfem::Matrix::Zero(frad.rows(),flist.size()*Nc);
        dth = helfem::Matrix::Zero(frad.rows(),flist.size()*Nc);
        for(size_t i=0;i<flist.size();i++) {
          dr.middleCols(i*Nc,Nc)=sph(i)*drad;
          dth.middleCols(i*Nc,Nc)=dsph(i)*frad;
        }
      }

      void TwoDBasis::eval_lf(size_t iel, size_t irad, double cth, int m, helfem::Matrix & lf) const {
        // Same function selection as eval_bf(iel,irad,cth,m) so the columns
        // line up.
        std::vector<size_t> flist;
        for(size_t i=0;i<(size_t) mval_.size();i++)
          if(mval_(i)==m)
            flist.push_back(i);

        // Geometry at this (mu, nu) point
        const double mu(radial_.r(iel)(irad));
        const double shmu(std::sinh(mu)), chmu(std::cosh(mu));
        // sin^2(nu), written to avoid cancellation near |cth| = 1
        const double sth2(std::max((1.0-cth)*(1.0+cth), 0.0));
        // h^2 = Rhalf_^2 (sinh^2 mu + sin^2 nu)
        const double h2(Rhalf_*Rhalf_*(shmu*shmu + sth2));
        const double cothmu((shmu>0.0) ? chmu/shmu : 0.0);
        // m^2/sinh^2(mu). Regular on the quadrature grid, where mu > 0; for
        // m != 0 the basis functions vanish as sinh^|m|(mu) on the axis anyway.
        const double m2_sh2((shmu>0.0) ? (m*m)/(shmu*shmu) : 0.0);

        // Radial functions and their first two mu derivatives (1 x Nc rows)
        const helfem::Matrix frad(radial_.bf(iel).row(irad));
        const helfem::Matrix drad(radial_.df(iel).row(irad));
        const helfem::Matrix d2rad(radial_.d2f(iel).row(irad));
        const Eigen::Index Nc = frad.cols();

        // R'' + coth(mu) R' is common to every l in the block
        const helfem::Matrix radop(d2rad + cothmu*drad);

        lf = helfem::Matrix::Zero(frad.rows(),flist.size()*Nc);
        for(size_t i=0;i<flist.size();i++) {
          const int l(lval_(flist[i]));
          const double sph(std::real(::spherical_harmonics(l,m,cth,0.0)));
          const double lfac(l*(l+1) + m2_sh2);
          lf.middleCols(i*Nc,Nc)
            = (sph/h2)*(radop - lfac*frad);
        }
      }

      std::vector<Eigen::Index> TwoDBasis::dummy_idx_to_real_idx(const std::vector<Eigen::Index> & idx) const {
        for(size_t i=0;i<idx.size();i++)
          if((size_t) idx[i]>=Ndummy())
            throw std::logic_error("Invalid index vector!\n");

        // idx is a subset of dummy indices, which need to be
        // converted to real indices.  we just need to build the map
        // from dummy to real indices. pure_indices() is the list of
        // real (dummy) indices, in real-index order.
        const std::vector<Eigen::Index> real_idx(pure_indices());
        // Now the list has all the info needed to construct the
        // mapping between the two
        std::map<Eigen::Index, Eigen::Index> mapping;
        for(size_t i=0;i<real_idx.size();i++) {
          mapping[real_idx[i]] = (Eigen::Index) i;
        }

        // Mapped indices
        std::vector<Eigen::Index> mapidx;
        for(size_t i=0;i<idx.size();i++) {
          // Try to find the function
          std::map<Eigen::Index, Eigen::Index>::const_iterator pos(mapping.find(idx[i]));
          // Dummy functions are not on the map
          if(pos == mapping.end())
            continue;
          // If we are here, the function is real
          mapidx.push_back(pos->second);
        }
        return mapidx;
      }

      std::vector<Eigen::Index> TwoDBasis::bf_list_dummy(size_t iel) const {
        // Radial functions in element
        size_t ifirst, ilast;
        radial_.idx(iel,ifirst,ilast);
        // Number of radial functions in element
        size_t Nr(ilast-ifirst+1);

        // Total number of radial functions
        size_t Nrad(radial_.Nbf());

        // List of functions in the element
        std::vector<Eigen::Index> idx(Nr*lval_.size());
        for(size_t iam=0;iam<(size_t) lval_.size();iam++)
          for(size_t j=0;j<Nr;j++)
            idx[iam*Nr+j]=(Eigen::Index) (Nrad*iam+ifirst+j);

        return idx;
      }

      std::vector<Eigen::Index> TwoDBasis::bf_list(size_t iel) const {
        return dummy_idx_to_real_idx(bf_list_dummy(iel));
      }

      std::vector<Eigen::Index> TwoDBasis::bf_list_dummy(size_t iel, int m) const {
        // Radial functions in element
        size_t ifirst, ilast;
        radial_.idx(iel,ifirst,ilast);
        // Number of radial functions in element
        size_t Nr(ilast-ifirst+1);

        // Total number of radial functions
        size_t Nrad(radial_.Nbf());

        // List of functions in the element
        std::vector<Eigen::Index> idx;
        for(size_t iam=0;iam<(size_t) lval_.size();iam++)
          if(mval_(iam)==m)
            for(size_t j=0;j<Nr;j++)
              idx.push_back((Eigen::Index) (Nrad*iam+ifirst+j));

        return idx;
      }

      size_t TwoDBasis::rad_Nel() const {
        return radial_.Nel();
      }

      helfem::Matrix TwoDBasis::rad_bf(size_t iel) const {
        return radial_.bf(iel);
      }

      helfem::Matrix TwoDBasis::rad_df(size_t iel) const {
        return radial_.df(iel);
      }

      helfem::Matrix TwoDBasis::rad_d2f(size_t iel) const {
        return radial_.d2f(iel);
      }

      helfem::Vector TwoDBasis::wrad(size_t iel) const {
        return radial_.wrad(iel);
      }

      helfem::Vector TwoDBasis::r(size_t iel) const {
        return radial_.r(iel);
      }

    }
  }
}
