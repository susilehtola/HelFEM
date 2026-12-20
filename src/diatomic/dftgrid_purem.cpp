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
#include "dftgrid_purem.h"
#include <helfem/helfem.h>
#include "dftgrid.h"     // increment_gga
#include <helfem/chebyshev.h>
#include "../general/spherical_harmonics.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace helfem {
  namespace diatomic {
    namespace dftgrid_purem {

      PureMDFTGridWorker::PureMDFTGridWorker() : basp(nullptr) {
      }

      PureMDFTGridWorker::~PureMDFTGridWorker() {
      }

      PureMDFTGridWorker::PureMDFTGridWorker(const helfem::diatomic::basis::TwoDBasis * basp_, int lang) : basp(basp_) {
        // nu (angular) grid only -- there is no phi grid.
        chebyshev::chebyshev(lang, cth, wang);

        // Distinct m values present in the basis
        const Eigen::VectorXi mv(basp->mval());
        for (size_t i = 0; i < (size_t) mv.size(); i++) {
          const int m = (int) mv(i);
          if (std::find(mlist.begin(), mlist.end(), m) == mlist.end())
            mlist.push_back(m);
        }
        std::sort(mlist.begin(), mlist.end());

        // Angular factors depend only on (l, m, nu) -- not on the radial point
        // -- so build them once here rather than per element / per radial point.
        const Eigen::VectorXi lv(basp->lval());
        const Eigen::Index nang = cth.size();
        lval_m.assign(mlist.size(), std::vector<int>());
        sph_m.assign(mlist.size(), std::vector<helfem::Vector>());
        dsph_m.assign(mlist.size(), std::vector<helfem::Vector>());
        for (size_t im = 0; im < mlist.size(); im++) {
          const int m = mlist[im];
          // Shells of this m block, in the order bf_list_dummy lists them
          for (size_t i = 0; i < (size_t) mv.size(); i++) {
            if ((int) mv(i) != m) continue;
            const int l = (int) lv(i);
            lval_m[im].push_back(l);

            helfem::Vector sph(nang), dsph(nang);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double c = cth(ia);
              // sin(nu) written as (1-c)(1+c) to avoid cancellation near |c| = 1
              const double sth = std::sqrt(std::max((1.0 - c) * (1.0 + c), 0.0));
              const double cotth = (sth > 0.0) ? c / sth : 0.0;

              const double Y = std::real(::spherical_harmonics(l, m, c, 0.0));
              sph(ia) = Y;
              // d Y_l^m / d nu = m cot(nu) Y_l^m + sqrt((l-m)(l+m+1)) Y_l^{m+1}
              // (the e^{-i phi} of the raising term is unity at phi = 0)
              double dY = m * cotth * Y;
              if (m < l)
                dY += std::sqrt((double)(l - m) * (double)(l + m + 1))
                       * std::real(::spherical_harmonics(l, m + 1, c, 0.0));
              dsph(ia) = dY;
            }
            sph_m[im].push_back(sph);
            dsph_m[im].push_back(dsph);
          }
        }

        cached_iel  = (size_t) -1;
        cache_valid = false;
      }

      void PureMDFTGridWorker::compute_bf(size_t iel, size_t irad) {
        const Eigen::Index nang = cth.size();
        const bool need_df = do_grad || do_tau || do_lapl;

        const double r0    = basp->r(iel)(irad);
        const double wr    = basp->wrad(iel)(irad);
        const double Rhalf = basp->Rhalf();
        const double shmu  = std::sinh(r0);

        // Scale factors and the quadrature weight. Same measure as
        // twodquadrature: the phi integral is done analytically and yields
        // the explicit factor 2*pi.
        scale_r.resize(nang);
        inv_scale_r2.resize(nang);
        inv_scale_phi2.resize(nang);
        inv_scale_phi.resize(nang);
        wtot = helfem::Vector::Zero(nang);
        for (Eigen::Index ia = 0; ia < nang; ia++) {
          // sin(nu) written to avoid cancellation near |cth| = 1
          const double sth  = std::sqrt(std::max((1.0 - cth(ia)) * (1.0 + cth(ia)), 0.0));
          // h_mu = h_nu = Rhalf sqrt(sinh^2 mu + sin^2 nu)
          const double hmu  = Rhalf * std::sqrt(shmu * shmu + sth * sth);
          // h_phi = Rhalf sinh(mu) sin(nu)
          const double hphi = Rhalf * shmu * sth;
          scale_r(ia)        = hmu;
          inv_scale_r2(ia)   = (hmu  > 0.0) ? 1.0 / (hmu * hmu)   : 0.0;
          inv_scale_phi2(ia) = (hphi > 0.0) ? 1.0 / (hphi * hphi) : 0.0;
          inv_scale_phi(ia)  = (hphi > 0.0) ? 1.0 / hphi : 0.0;
          // sin(nu) is already contained in wang; the 2*pi is the analytic
          // phi integral.
          wtot(ia) = 2.0 * M_PI * wang(ia) * wr * std::pow(Rhalf, 3) * shmu
                      * (shmu * shmu + sth * sth);
        }

        // The FEM polynomials depend only on the element, so evaluate them
        // once per element instead of once per (radial point, angular point,
        // m block) -- see the note in the header.
        if (!cache_valid || iel != cached_iel ||
            (need_df && !cached_need_df) || (do_lapl && !cached_do_lapl)) {
          rad_f = basp->rad_bf(iel);
          cached_need_df = need_df;
          cached_do_lapl = do_lapl;
          if (need_df) {
            rad_df = basp->rad_df(iel);
            if (do_lapl)
              rad_d2f = basp->rad_d2f(iel);
          }
          cached_iel  = iel;
          cache_valid = true;
        }

        // mu-dependent pieces of the Laplacian (see TwoDBasis::eval_lf)
        const double chmu   = std::cosh(r0);
        const double cothmu = (shmu > 0.0) ? chmu / shmu : 0.0;
        const double m2_base = (shmu > 0.0) ? 1.0 / (shmu * shmu) : 0.0;
        helfem::Vector inv_h2 = inv_scale_r2;   // 1/h^2 at each angular point

        // Per-m real basis functions (and in-plane derivatives if needed)
        const size_t nm = mlist.size();
        bf_ind_m.assign(nm, std::vector<Eigen::Index>());
        bf_m.assign(nm, helfem::Matrix());
        dr_m.assign(nm, helfem::Matrix());
        dth_m.assign(nm, helfem::Matrix());
        bf_lapl_m.assign(nm, helfem::Matrix());

        for (size_t im = 0; im < nm; im++) {
          const int m = mlist[im];
          bf_ind_m[im] = basp->bf_list_dummy(iel, m);
          const Eigen::Index nbf = (Eigen::Index) bf_ind_m[im].size();
          if (!nbf) continue;

          bf_m[im] = helfem::Matrix::Zero(nbf, nang);
          if (need_df) {
            dr_m[im]  = helfem::Matrix::Zero(nbf, nang);
            dth_m[im] = helfem::Matrix::Zero(nbf, nang);
          }
          if (do_lapl)
            bf_lapl_m[im] = helfem::Matrix::Zero(nbf, nang);

          const double m2_sh2 = (double)(m * m) * m2_base;

          // Radial row for this quadrature point, and the angular shells of
          // this m block. The layout matches bf_list_dummy: shell-major,
          // radial-minor, i.e. row (ish * Nr + j).
          const Eigen::Index Nr = rad_f.cols();
          const size_t nsh = lval_m[im].size();

          for (size_t ish = 0; ish < nsh; ish++) {
            const int l = lval_m[im][ish];
            const helfem::Vector & Y  = sph_m[im][ish];
            const helfem::Vector & dY = dsph_m[im][ish];

            // Radial operator for the Laplacian is common to every angular
            // point of this shell:
            //   R'' + coth(mu) R' - ( l(l+1) + m^2/sinh^2(mu) ) R
            helfem::Vector radop;
            if (do_lapl) {
              const double lfac = l * (l + 1) + m2_sh2;
              radop.resize(Nr);
              for (Eigen::Index j = 0; j < Nr; j++)
                radop(j) = rad_d2f(irad, j) + cothmu * rad_df(irad, j)
                            - lfac * rad_f(irad, j);
            }

            for (Eigen::Index j = 0; j < Nr; j++) {
              const Eigen::Index row = (Eigen::Index) ish * Nr + j;
              const double f  = rad_f(irad, j);
              bf_m[im].row(row) = Y.transpose() * f;
              if (need_df) {
                dr_m[im].row(row)  = Y.transpose()  * rad_df(irad, j);
                dth_m[im].row(row) = dY.transpose() * f;
              }
              if (do_lapl)
                bf_lapl_m[im].row(row) =
                    (Y.array() * inv_h2.array()).matrix().transpose() * radop(j);
            }
          }
        }
      }

      /// Gather the (idx, idx) sub-block of a full AO matrix.
      static helfem::Matrix gather_block(const helfem::Matrix & P, const std::vector<Eigen::Index> & idx) {
        const Eigen::Index n = (Eigen::Index) idx.size();
        helfem::Matrix out(n, n);
        for (Eigen::Index i = 0; i < n; i++)
          for (Eigen::Index j = 0; j < n; j++)
            out(i, j) = P(idx[i], idx[j]);
        return out;
      }

      /// Gather the (idx, idx) sub-block and report whether any entry is nonzero.
      static bool gather_block_nz(const helfem::Matrix & P, const std::vector<Eigen::Index> & idx,
                                  helfem::Matrix & out) {
        const Eigen::Index n = (Eigen::Index) idx.size();
        out.resize(n, n);
        bool nz = false;
        for (Eigen::Index i = 0; i < n; i++)
          for (Eigen::Index j = 0; j < n; j++) {
            const double v = P(idx[i], idx[j]);
            out(i, j) = v;
            if (v != 0.0) nz = true;
          }
        return nz;
      }

      /// Return P0 directly if it is already in the dummy basis; otherwise
      /// expand into tmp and return a reference to tmp.
      static const helfem::Matrix & ensure_expanded(const helfem::diatomic::basis::TwoDBasis * basp,
                                                    const helfem::Matrix & P0,
                                                    helfem::Matrix & tmp) {
        if (P0.rows() == (Eigen::Index) basp->Ndummy() &&
            P0.cols() == (Eigen::Index) basp->Ndummy())
          return P0;
        tmp = basp->expand_boundaries(P0);
        return tmp;
      }

      void PureMDFTGridWorker::update_density(const helfem::Matrix & P0) {
        if (!P0.size())
          throw std::runtime_error("Error - density matrix is empty!\n");
        polarized = false;

        // bf_ind_m holds DUMMY basis indices. PureMDFTGrid expands once outside
        // the (iel, irad) loop; if a direct caller passes an Nbf x Nbf matrix,
        // expand it here as a fallback.
        helfem::Matrix P_tmp;
        const helfem::Matrix & P = ensure_expanded(basp, P0, P_tmp);

        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        rho = helfem::Matrix::Zero(1, nang);
        rho_m.assign(nm, helfem::Vector::Zero(nang));
        Pv_m.assign(nm, helfem::Matrix());
        const bool share = basp->is_absm_symmetric();

        // A -m block and its +m partner carry the same density sub-block
        // and the same basis values, so Pv_m and rho_m come out identical.
        // The product Pblk * bf_m is the dominant cost here (nbf x nbf
        // times nbf x nang), so it is done once per pair and the result
        // shared -- the partner's slots are filled by copy so anything
        // reading them downstream still sees a consistent state.
        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          // Sharing the density between partners needs P(+m) == P(-m),
          // which ONLY --symmetry=3 guarantees -- it occupies m and -m
          // equally by construction. At --symmetry=0/1/2 a Pi state can
          // put its odd electron wholly in one component, and sharing
          // would silently symmetrise a density that is not symmetric.
          // (The eval_Fxc mirror below is different: it depends on V_xc
          // and the basis values, not on the density blocks, so it needs
          // no such guard.)
          const size_t imirror = share ? mirror_block(im) : nm;
          if (mlist[im] < 0 && imirror != nm) continue;
          const helfem::Matrix Pblk = gather_block(P, bf_ind_m[im]);
          Pv_m[im] = Pblk * bf_m[im];
          // rho_m(ia) = sum_i (P bf)(i,ia) bf(i,ia)
          rho_m[im] = (Pv_m[im].array() * bf_m[im].array()).colwise().sum().transpose();
          rho.row(0) += rho_m[im].transpose();
          if (mlist[im] > 0 && imirror != nm) {
            Pv_m[imirror]  = Pv_m[im];
            rho_m[imirror] = rho_m[im];
            rho.row(0) += rho_m[im].transpose();
          }
        }

        if (do_grad) {
          // Only the (mu, nu) components exist: d rho / d phi == 0 identically,
          // because |e^{i m phi}| = 1 makes rho phi-independent.
          grho  = helfem::Matrix::Zero(2, nang);
          sigma = helfem::Matrix::Zero(1, nang);
          for (size_t im = 0; im < nm; im++) {
            if (bf_ind_m[im].empty()) continue;
            const size_t imirror = share ? mirror_block(im) : nm;
            if (mlist[im] < 0 && imirror != nm) continue;
            // A mirrored pair contributes identically, so take it once
            // and weight it rather than walking both blocks.
            const double w = (mlist[im] > 0 && imirror != nm) ? 2.0 : 1.0;
            grho.row(0) += (2.0 * w) * (Pv_m[im].array() * dr_m[im].array()).colwise().sum().matrix();
            grho.row(1) += (2.0 * w) * (Pv_m[im].array() * dth_m[im].array()).colwise().sum().matrix();
          }
          for (Eigen::Index ia = 0; ia < nang; ia++) {
            // h_mu == h_nu == scale_r
            grho(0, ia) /= scale_r(ia);
            grho(1, ia) /= scale_r(ia);
            sigma(0, ia) = grho(0, ia) * grho(0, ia) + grho(1, ia) * grho(1, ia);
          }
        }

        if (do_tau || do_lapl) {
          // The gradient sum kin = sum_ij P_ij grad phi_i . grad phi_j serves
          // both tau (= kin/2) and the Laplacian identity below.
          helfem::Vector kin = helfem::Vector::Zero(nang);
          Pv_dr_m.assign(nm, helfem::Matrix());
          Pv_dth_m.assign(nm, helfem::Matrix());
          for (size_t im = 0; im < nm; im++) {
            if (bf_ind_m[im].empty()) continue;
            // Pblk * dr_m and Pblk * dth_m are two more (nbf x nbf) x
            // (nbf x nang) products per block -- together the dominant
            // cost of the meta-GGA path, and identical between mirrored
            // partners since Pblk, dr_m, dth_m and m^2 all are. Build
            // them once, share the result, and weight kin.
            const size_t imirror = share ? mirror_block(im) : nm;
            if (mlist[im] < 0 && imirror != nm) continue;
            const double wpair = (mlist[im] > 0 && imirror != nm) ? 2.0 : 1.0;
            const helfem::Matrix Pblk = gather_block(P, bf_ind_m[im]);
            Pv_dr_m[im]  = Pblk * dr_m[im];
            Pv_dth_m[im] = Pblk * dth_m[im];
            if (imirror != nm && mlist[im] > 0) {
              Pv_dr_m[imirror]  = Pv_dr_m[im];
              Pv_dth_m[imirror] = Pv_dth_m[im];
            }
            const double m2 = (double) (mlist[im] * mlist[im]);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double kr = (Pv_dr_m[im].col(ia).array()  * dr_m[im].col(ia).array()).sum()  * inv_scale_r2(ia);
              const double kt = (Pv_dth_m[im].col(ia).array() * dth_m[im].col(ia).array()).sum() * inv_scale_r2(ia);
              // Analytic phi contribution: d psi / d phi = i m psi, so
              // |d psi / d phi|^2 = m^2 |psi|^2 -> m^2 rho_m / h_phi^2.
              const double kp = m2 * rho_m[im](ia) * inv_scale_phi2(ia);
              kin(ia) += wpair * (kr + kt + kp);
            }
          }

          if (do_tau) {
            tau = helfem::Matrix::Zero(1, nang);
            tau.row(0) = 0.5 * kin.transpose();
          }

          if (do_lapl) {
            // grad^2 rho = sum_ij P_ij grad^2 (phi_i phi_j*)
            //            = 2 sum_ij P_ij phi_i (grad^2 phi)_j + 2 kin,
            // using grad^2(fg) = f grad^2 g + g grad^2 f + 2 grad f . grad g.
            // The phi pieces of the two contributions cancel identically --
            // as they must, since rho is phi-independent.
            lapl = helfem::Matrix::Zero(1, nang);
            for (size_t im = 0; im < nm; im++) {
              if (bf_ind_m[im].empty()) continue;
              const size_t imirror = share ? mirror_block(im) : nm;
              if (mlist[im] < 0 && imirror != nm) continue;
              const double w = (mlist[im] > 0 && imirror != nm) ? 2.0 : 1.0;
              lapl.row(0) += (2.0 * w) * (Pv_m[im].array() * bf_lapl_m[im].array()).colwise().sum().matrix();
            }
            lapl.row(0) += 2.0 * kin.transpose();
          }
        }

        if (needs_current())
          set_current_density(azimuthal_current(rho_m).transpose());
      }

      helfem::Vector PureMDFTGridWorker::azimuthal_current(const std::vector<helfem::Vector> & rhom) const {
        // An exp(i m phi) orbital carries Im(psi^* d_phi psi) / h_phi =
        // m |psi|^2 / h_phi, so the current is the m-weighted sum of the
        // block densities: purely azimuthal and phi-independent. A +m /
        // -m pair occupied equally -- what --symmetry=3 enforces, and
        // what update_density's block sharing then copies -- cancels to
        // zero here, as it must.
        helfem::Vector j = helfem::Vector::Zero(cth.size());
        for (size_t im = 0; im < mlist.size(); im++)
          if (mlist[im] != 0 && rhom[im].size() == j.size())
            j += (double) mlist[im] * rhom[im];
        return j.cwiseProduct(inv_scale_phi);
      }

      helfem::Matrix PureMDFTGridWorker::eval_density(const helfem::Matrix & dP0) const {
        helfem::Matrix dP_tmp;
        const helfem::Matrix & dP = ensure_expanded(basp, dP0, dP_tmp);
        const Eigen::Index nang = cth.size();
        helfem::Matrix drho = helfem::Matrix::Zero(1, nang);
        // Every m block walked in its own right: see the header for why
        // the mirrored-partner sharing update_density does is not valid
        // for an arbitrary perturbation.
        helfem::Matrix dPblk;
        for (size_t im = 0; im < mlist.size(); im++) {
          if (bf_ind_m[im].empty()) continue;
          if (!gather_block_nz(dP, bf_ind_m[im], dPblk)) continue;
          const helfem::Matrix dPv = dPblk * bf_m[im];
          drho.row(0) += (dPv.array() * bf_m[im].array()).colwise().sum().matrix();
        }
        return drho;
      }

      helfem::Matrix PureMDFTGridWorker::eval_density(const helfem::Matrix & dPa0, const helfem::Matrix & dPb0) const {
        helfem::Matrix dPa_tmp, dPb_tmp;
        const helfem::Matrix & dPa = ensure_expanded(basp, dPa0, dPa_tmp);
        const helfem::Matrix & dPb = ensure_expanded(basp, dPb0, dPb_tmp);
        const Eigen::Index nang = cth.size();
        helfem::Matrix drho = helfem::Matrix::Zero(2, nang);
        helfem::Matrix dPablk, dPbblk;
        for (size_t im = 0; im < mlist.size(); im++) {
          if (bf_ind_m[im].empty()) continue;
          if (gather_block_nz(dPa, bf_ind_m[im], dPablk)) {
            const helfem::Matrix dPav = dPablk * bf_m[im];
            drho.row(0) += (dPav.array() * bf_m[im].array()).colwise().sum().matrix();
          }
          if (gather_block_nz(dPb, bf_ind_m[im], dPbblk)) {
            const helfem::Matrix dPbv = dPbblk * bf_m[im];
            drho.row(1) += (dPbv.array() * bf_m[im].array()).colwise().sum().matrix();
          }
        }
        return drho;
      }


      void PureMDFTGridWorker::eval_response_fields(const helfem::Matrix & dP0,
                                                    helfem::Matrix & drho,
                                                    helfem::Matrix & dgrho,
                                                    helfem::Matrix & dtau,
                                                    helfem::Matrix & djp) const {
        // The perturbed fields are the SAME bilinear forms in the density
        // matrix as the reference ones in update_density; only the matrix
        // differs. That includes the analytic azimuthal term of tau: it
        // is m^2 rho_m / h_phi^2, linear in the block density, so its
        // perturbation is m^2 drho_m / h_phi^2 and needs no separate
        // derivation. Every m block is walked in its own right, exactly
        // as eval_density does: the +m / -m sharing update_density can
        // use rests on P(+m) == P(-m), which no perturbation guarantees.
        helfem::Matrix dP_tmp;
        const helfem::Matrix & dP = ensure_expanded(basp, dP0, dP_tmp);
        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        drho = helfem::Matrix::Zero(1, nang);
        if (do_grad) dgrho = helfem::Matrix::Zero(2, nang);
        else         dgrho = helfem::Matrix();
        helfem::Vector dkin = helfem::Vector::Zero(nang);
        std::vector<helfem::Vector> drhom(nm);
        helfem::Matrix dPblk;

        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          if (!gather_block_nz(dP, bf_ind_m[im], dPblk)) continue;
          const helfem::Matrix dPv = dPblk * bf_m[im];
          const helfem::Vector drho_m =
            (dPv.array() * bf_m[im].array()).colwise().sum().transpose();
          drho.row(0) += drho_m.transpose();
          drhom[im] = drho_m;

          if (do_grad) {
            dgrho.row(0) += 2.0 * (dPv.array() * dr_m[im].array()).colwise().sum().matrix();
            dgrho.row(1) += 2.0 * (dPv.array() * dth_m[im].array()).colwise().sum().matrix();
          }

          if (do_tau) {
            const helfem::Matrix dPv_dr(dPblk * dr_m[im]);
            const helfem::Matrix dPv_dth(dPblk * dth_m[im]);
            const double m2 = (double) (mlist[im] * mlist[im]);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double kr = (dPv_dr.col(ia).array()  * dr_m[im].col(ia).array()).sum()  * inv_scale_r2(ia);
              const double kt = (dPv_dth.col(ia).array() * dth_m[im].col(ia).array()).sum() * inv_scale_r2(ia);
              const double kp = m2 * drho_m(ia) * inv_scale_phi2(ia);
              dkin(ia) += kr + kt + kp;
            }
          }
        }

        if (do_grad)
          for (Eigen::Index ia = 0; ia < nang; ia++) {
            // h_mu == h_nu == scale_r
            dgrho(0, ia) /= scale_r(ia);
            dgrho(1, ia) /= scale_r(ia);
          }

        if (do_tau) {
          dtau = helfem::Matrix::Zero(1, nang);
          dtau.row(0) = 0.5 * dkin.transpose();
        } else {
          dtau = helfem::Matrix();
        }

        // The current is linear in the block densities, so its
        // perturbation is the m-weighted sum of the perturbed ones.
        if (needs_current())
          djp = azimuthal_current(drhom).transpose();
        else
          djp = helfem::Matrix();
      }

      void PureMDFTGridWorker::eval_response_fields(const helfem::Matrix & dPa0,
                                                    const helfem::Matrix & dPb0,
                                                    helfem::Matrix & drho,
                                                    helfem::Matrix & dgrho,
                                                    helfem::Matrix & dtau,
                                                    helfem::Matrix & djp) const {
        helfem::Matrix dPa_tmp, dPb_tmp;
        const helfem::Matrix & dPa = ensure_expanded(basp, dPa0, dPa_tmp);
        const helfem::Matrix & dPb = ensure_expanded(basp, dPb0, dPb_tmp);
        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        drho = helfem::Matrix::Zero(2, nang);
        // rows 0,1: alpha (mu, nu); rows 2,3: beta (mu, nu)
        if (do_grad) dgrho = helfem::Matrix::Zero(4, nang);
        else         dgrho = helfem::Matrix();
        helfem::Vector dkina = helfem::Vector::Zero(nang);
        helfem::Vector dkinb = helfem::Vector::Zero(nang);
        std::vector<helfem::Vector> drhoam(nm), drhobm(nm);
        helfem::Matrix dPablk, dPbblk;

        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          const bool nza = gather_block_nz(dPa, bf_ind_m[im], dPablk);
          const bool nzb = gather_block_nz(dPb, bf_ind_m[im], dPbblk);
          const double m2 = (double) (mlist[im] * mlist[im]);

          if (nza) {
            const helfem::Matrix dPav(dPablk * bf_m[im]);
            const helfem::Vector drhoa_m =
              (dPav.array() * bf_m[im].array()).colwise().sum().transpose();
            drho.row(0) += drhoa_m.transpose();
            drhoam[im] = drhoa_m;

            if (do_grad) {
              dgrho.row(0) += 2.0 * (dPav.array() * dr_m[im].array()).colwise().sum().matrix();
              dgrho.row(1) += 2.0 * (dPav.array() * dth_m[im].array()).colwise().sum().matrix();
            }

            if (do_tau) {
              const helfem::Matrix dPav_dr(dPablk * dr_m[im]);
              const helfem::Matrix dPav_dth(dPablk * dth_m[im]);
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double kar = (dPav_dr.col(ia).array()  * dr_m[im].col(ia).array()).sum()  * inv_scale_r2(ia);
                const double kat = (dPav_dth.col(ia).array() * dth_m[im].col(ia).array()).sum() * inv_scale_r2(ia);
                const double kap = m2 * drhoa_m(ia) * inv_scale_phi2(ia);
                dkina(ia) += kar + kat + kap;
              }
            }
          }

          if (nzb) {
            const helfem::Matrix dPbv(dPbblk * bf_m[im]);
            const helfem::Vector drhob_m =
              (dPbv.array() * bf_m[im].array()).colwise().sum().transpose();
            drho.row(1) += drhob_m.transpose();
            drhobm[im] = drhob_m;

            if (do_grad) {
              dgrho.row(2) += 2.0 * (dPbv.array() * dr_m[im].array()).colwise().sum().matrix();
              dgrho.row(3) += 2.0 * (dPbv.array() * dth_m[im].array()).colwise().sum().matrix();
            }

            if (do_tau) {
              const helfem::Matrix dPbv_dr(dPbblk * dr_m[im]);
              const helfem::Matrix dPbv_dth(dPbblk * dth_m[im]);
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double kbr = (dPbv_dr.col(ia).array()  * dr_m[im].col(ia).array()).sum()  * inv_scale_r2(ia);
                const double kbt = (dPbv_dth.col(ia).array() * dth_m[im].col(ia).array()).sum() * inv_scale_r2(ia);
                const double kbp = m2 * drhob_m(ia) * inv_scale_phi2(ia);
                dkinb(ia) += kbr + kbt + kbp;
              }
            }
          }
        }

        if (do_grad)
          for (Eigen::Index ia = 0; ia < nang; ia++)
            for (int k = 0; k < 4; k++)
              dgrho(k, ia) /= scale_r(ia);

        if (do_tau) {
          dtau = helfem::Matrix::Zero(2, nang);
          dtau.row(0) = 0.5 * dkina.transpose();
          dtau.row(1) = 0.5 * dkinb.transpose();
        } else {
          dtau = helfem::Matrix();
        }

        if (needs_current()) {
          djp.resize(2, nang);
          djp.row(0) = azimuthal_current(drhoam).transpose();
          djp.row(1) = azimuthal_current(drhobm).transpose();
        } else {
          djp = helfem::Matrix();
        }
      }

      void PureMDFTGridWorker::check_response_fields(const helfem::Matrix & P,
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

      void PureMDFTGridWorker::check_response_fields(const helfem::Matrix & Pa,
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

      void PureMDFTGridWorker::update_density(const helfem::Matrix & Pa0, const helfem::Matrix & Pb0) {
        if (!Pa0.size() || !Pb0.size())
          throw std::runtime_error("Error - density matrix is empty!\n");
        polarized = true;

        // See the restricted overload: bf_ind_m indexes the dummy basis.
        helfem::Matrix Pa_tmp, Pb_tmp;
        const helfem::Matrix & Pa = ensure_expanded(basp, Pa0, Pa_tmp);
        const helfem::Matrix & Pb = ensure_expanded(basp, Pb0, Pb_tmp);

        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        rho = helfem::Matrix::Zero(2, nang);
        rhoa_m.assign(nm, helfem::Vector::Zero(nang));
        rhob_m.assign(nm, helfem::Vector::Zero(nang));
        Pav_m.assign(nm, helfem::Matrix());
        Pbv_m.assign(nm, helfem::Matrix());

        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          const helfem::Matrix Pablk = gather_block(Pa, bf_ind_m[im]);
          const helfem::Matrix Pbblk = gather_block(Pb, bf_ind_m[im]);
          Pav_m[im] = Pablk * bf_m[im];
          Pbv_m[im] = Pbblk * bf_m[im];
          rhoa_m[im] = (Pav_m[im].array() * bf_m[im].array()).colwise().sum().transpose();
          rhob_m[im] = (Pbv_m[im].array() * bf_m[im].array()).colwise().sum().transpose();
          rho.row(0) += rhoa_m[im].transpose();
          rho.row(1) += rhob_m[im].transpose();
        }

        if (do_grad) {
          // rows 0,1: alpha (mu, nu); rows 2,3: beta (mu, nu)
          grho  = helfem::Matrix::Zero(4, nang);
          sigma = helfem::Matrix::Zero(3, nang);
          for (size_t im = 0; im < nm; im++) {
            if (bf_ind_m[im].empty()) continue;
            grho.row(0) += 2.0 * (Pav_m[im].array() * dr_m[im].array()).colwise().sum().matrix();
            grho.row(1) += 2.0 * (Pav_m[im].array() * dth_m[im].array()).colwise().sum().matrix();
            grho.row(2) += 2.0 * (Pbv_m[im].array() * dr_m[im].array()).colwise().sum().matrix();
            grho.row(3) += 2.0 * (Pbv_m[im].array() * dth_m[im].array()).colwise().sum().matrix();
          }
          for (Eigen::Index ia = 0; ia < nang; ia++) {
            for (int k = 0; k < 4; k++)
              grho(k, ia) /= scale_r(ia);
            const double gam = grho(0, ia), gan = grho(1, ia);
            const double gbm = grho(2, ia), gbn = grho(3, ia);
            sigma(0, ia) = gam * gam + gan * gan;
            sigma(1, ia) = gam * gbm + gan * gbn;
            sigma(2, ia) = gbm * gbm + gbn * gbn;
          }
        }

        if (do_tau || do_lapl) {
          helfem::Vector kina = helfem::Vector::Zero(nang);
          helfem::Vector kinb = helfem::Vector::Zero(nang);
          Pav_dr_m.assign(nm, helfem::Matrix());
          Pav_dth_m.assign(nm, helfem::Matrix());
          Pbv_dr_m.assign(nm, helfem::Matrix());
          Pbv_dth_m.assign(nm, helfem::Matrix());
          for (size_t im = 0; im < nm; im++) {
            if (bf_ind_m[im].empty()) continue;
            const helfem::Matrix Pablk = gather_block(Pa, bf_ind_m[im]);
            const helfem::Matrix Pbblk = gather_block(Pb, bf_ind_m[im]);
            Pav_dr_m[im]  = Pablk * dr_m[im];
            Pav_dth_m[im] = Pablk * dth_m[im];
            Pbv_dr_m[im]  = Pbblk * dr_m[im];
            Pbv_dth_m[im] = Pbblk * dth_m[im];
            const double m2 = (double) (mlist[im] * mlist[im]);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double kar = (Pav_dr_m[im].col(ia).array()  * dr_m[im].col(ia).array()).sum()  * inv_scale_r2(ia);
              const double kat = (Pav_dth_m[im].col(ia).array() * dth_m[im].col(ia).array()).sum() * inv_scale_r2(ia);
              const double kap = m2 * rhoa_m[im](ia) * inv_scale_phi2(ia);
              const double kbr = (Pbv_dr_m[im].col(ia).array()  * dr_m[im].col(ia).array()).sum()  * inv_scale_r2(ia);
              const double kbt = (Pbv_dth_m[im].col(ia).array() * dth_m[im].col(ia).array()).sum() * inv_scale_r2(ia);
              const double kbp = m2 * rhob_m[im](ia) * inv_scale_phi2(ia);
              kina(ia) += kar + kat + kap;
              kinb(ia) += kbr + kbt + kbp;
            }
          }

          if (do_tau) {
            tau = helfem::Matrix::Zero(2, nang);
            tau.row(0) = 0.5 * kina.transpose();
            tau.row(1) = 0.5 * kinb.transpose();
          }

          if (do_lapl) {
            // See the restricted branch: grad^2 rho_s = 2 sum_ij P^s_ij phi_i
            // (grad^2 phi)_j + 2 kin_s, per spin channel.
            lapl = helfem::Matrix::Zero(2, nang);
            for (size_t im = 0; im < nm; im++) {
              if (bf_ind_m[im].empty()) continue;
              lapl.row(0) += 2.0 * (Pav_m[im].array() * bf_lapl_m[im].array()).colwise().sum().matrix();
              lapl.row(1) += 2.0 * (Pbv_m[im].array() * bf_lapl_m[im].array()).colwise().sum().matrix();
            }
            lapl.row(0) += 2.0 * kina.transpose();
            lapl.row(1) += 2.0 * kinb.transpose();
          }
        }

        if (needs_current()) {
          helfem::Matrix j(2, nang);
          j.row(0) = azimuthal_current(rhoa_m).transpose();
          j.row(1) = azimuthal_current(rhob_m).transpose();
          set_current_density(j);
        }
      }

      double PureMDFTGridWorker::compute_Ekin() const {
        double ekin = 0.0;
        if (!do_tau) return ekin;
        for (Eigen::Index ip = 0; ip < wtot.size(); ip++) {
          if (!polarized)
            ekin += wtot(ip) * tau(0, ip);
          else
            ekin += wtot(ip) * (tau(0, ip) + tau(1, ip));
        }
        return ekin;
      }

      /// Accumulate one m block's XC contribution into the AO matrix H.
      /// `spin` selects the vxc / vsigma rows (0 = restricted or alpha,
      /// 1 = beta); `gr_rows` gives the (mu, nu) gradient rows for this spin.
      // Index of the block holding -mlist[im], or mlist.size() if there
      // is none. In the pure-m path the density is phi-independent, so
      // V_xc is the SAME field for every m block: the only m dependence
      // in the matrix elements is through m^2 and through basis values
      // that depend on |m|. H(-m) is therefore equal to H(+m), and the
      // negative half can be mirrored rather than rebuilt. This holds
      // whatever the density symmetry -- it is a property of the pure-m
      // quadrature, not of the state.
      size_t PureMDFTGridWorker::mirror_block(size_t im) const {
        for (size_t jm = 0; jm < mlist.size(); jm++)
          if (mlist[jm] == -mlist[im] && bf_ind_m[jm].size() == bf_ind_m[im].size())
            return jm;
        return mlist.size();
      }

      helfem::Matrix PureMDFTGridWorker::current_block(size_t im, Eigen::Index spin) const {
        // y_phi multiplies the pair's current Im(chi_u^* d_phi chi_v) /
        // h_phi = m f_u f_v / h_phi within the block: an LDA-type
        // increment on the real basis with the weight y m / h_phi.
        const Eigen::Index nbf = (Eigen::Index) bf_ind_m[im].size();
        helfem::Matrix Hc = helfem::Matrix::Zero(nbf, nbf);
        if (do_cur && mlist[im] != 0) {
          helfem::Vector w = vcur.row(spin).transpose();
          w.array() *= wtot.array() * inv_scale_phi.array() * (double) mlist[im];
          helfem::dftgrid_common::increment_lda<double>(Hc, w, bf_m[im]);
        }
        return Hc;
      }

      void PureMDFTGridWorker::eval_Fxc(helfem::Matrix & H) const {
        if (polarized)
          throw std::runtime_error("Refusing to compute restricted Fock matrix with unrestricted density.\n");
        const Eigen::Index nang = cth.size();

        for (size_t im = 0; im < mlist.size(); im++) {
          const std::vector<Eigen::Index> & idx = bf_ind_m[im];
          if (idx.empty()) continue;
          // Built once for +|m| and mirrored onto -|m| below.
          const size_t imirror = mirror_block(im);
          if (mlist[im] < 0 && imirror != mlist.size()) continue;
          const Eigen::Index nbf = (Eigen::Index) idx.size();
          helfem::Matrix Hm = helfem::Matrix::Zero(nbf, nbf);

          // LDA
          {
            helfem::Vector v = vxc.row(0).transpose();
            v.array() *= wtot.array();
            helfem::dftgrid_common::increment_lda<double>(Hm, v, bf_m[im]);
          }

          if (do_gga) {
            // Two live components: the phi column is identically zero in
            // the pure-m path, and the shared accumulator takes exactly as
            // many components as it is given -- so unlike the old
            // three-column call this no longer carries a dummy third.
            //
            // vgrad is the vector coefficient of the basis-function
            // gradient pair, built either from vsigma and the density
            // gradient (build_vgrad, ground state) or from the kernel
            // chain rule (set_response_potential). Reading it rather than
            // rebuilding 2 vsigma grad(rho) inline is what lets the
            // response reuse this assembly: its coefficient is a general
            // vector field, not a multiple of grad(rho).
            helfem::Matrix gr = helfem::Matrix::Zero(nang, 2);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double f = wtot(ia) / scale_r(ia);
              gr(ia, 0) = f * vgrad(0, ia);
              gr(ia, 1) = f * vgrad(1, ia);
            }
            helfem::dftgrid_common::increment_gga_split(Hm, gr, bf_m[im], helfem::Matrix(),
                                                        {&dr_m[im], &dth_m[im]}, {});
          }

          if (do_mgga_t || do_mgga_l) {
            // The Laplacian's gradient part has the same structure as tau's,
            // so it folds into the same weight: d(grad^2 rho)/dP_ij carries
            // 2 grad phi_i . grad phi_j, versus tau's 1/2.
            helfem::Vector vtl = helfem::Vector::Zero(nang);
            if (do_mgga_t) vtl += 0.5 * vtau.row(0).transpose();
            if (do_mgga_l) vtl += 2.0 * vlapl.row(0).transpose();
            vtl.array() *= wtot.array();
            helfem::Vector wr = vtl.array() * inv_scale_r2.array();
            helfem::dftgrid_common::increment_lda<double>(Hm, wr, dr_m[im]);
            helfem::dftgrid_common::increment_lda<double>(Hm, wr, dth_m[im]);
            // Analytic phi term: bf_phi = i m bf, and (i m bf)(i m bf)^dagger
            // = m^2 bf bf^T, so this is an LDA-type increment on bf itself
            // with the weight vtl m^2 / h_phi^2.
            const double m2 = (double) (mlist[im] * mlist[im]);
            if (m2 != 0.0) {
              helfem::Vector wp = vtl.array() * inv_scale_phi2.array() * m2;
              helfem::dftgrid_common::increment_lda<double>(Hm, wp, bf_m[im]);
            }
          }

          if (do_mgga_l) {
            // Remaining cross term: phi_i (grad^2 phi)_j + (grad^2 phi)_i phi_j
            helfem::Vector vl = vlapl.row(0).transpose().array() * wtot.array();
            helfem::dftgrid_common::increment_mgga_lapl<double>(Hm, vl, bf_m[im], bf_lapl_m[im]);
          }

          // The current term is the one place the sign of m enters: it
          // is odd in m, so the mirrored -m block gets it negated.
          const helfem::Matrix Hc = current_block(im, 0);

          for (Eigen::Index i = 0; i < nbf; i++)
            for (Eigen::Index j = 0; j < nbf; j++)
              H(idx[i], idx[j]) += Hm(i, j) + Hc(i, j);
          if (mlist[im] > 0 && imirror != mlist.size()) {
            const std::vector<Eigen::Index> & jdx = bf_ind_m[imirror];
            for (Eigen::Index i = 0; i < nbf; i++)
              for (Eigen::Index j = 0; j < nbf; j++)
                H(jdx[i], jdx[j]) += Hm(i, j) - Hc(i, j);
          }
        }
      }

      void PureMDFTGridWorker::eval_Fxc(helfem::Matrix & Ha, helfem::Matrix & Hb, bool beta) const {
        if (!polarized)
          throw std::runtime_error("Refusing to compute unrestricted Fock matrix with restricted density.\n");
        const Eigen::Index nang = cth.size();

        for (size_t im = 0; im < mlist.size(); im++) {
          const std::vector<Eigen::Index> & idx = bf_ind_m[im];
          if (idx.empty()) continue;
          // Same argument as the restricted path: V_xc is one field
          // shared by every m block, and both spin channels depend on m
          // only through m^2 and |m|-dependent basis values. Build +|m|
          // and mirror onto -|m|.
          const size_t imirror = mirror_block(im);
          if (mlist[im] < 0 && imirror != mlist.size()) continue;
          const Eigen::Index nbf = (Eigen::Index) idx.size();
          const double m2 = (double) (mlist[im] * mlist[im]);

          helfem::Matrix Hma = helfem::Matrix::Zero(nbf, nbf);
          helfem::Matrix Hmb = beta ? helfem::Matrix::Zero(nbf, nbf) : helfem::Matrix();

          // LDA
          {
            helfem::Vector va = vxc.row(0).transpose();
            va.array() *= wtot.array();
            helfem::dftgrid_common::increment_lda<double>(Hma, va, bf_m[im]);
            if (beta) {
              helfem::Vector vb = vxc.row(1).transpose();
              vb.array() *= wtot.array();
              helfem::dftgrid_common::increment_lda<double>(Hmb, vb, bf_m[im]);
            }
          }

          if (do_gga) {
            // See the restricted overload: vgrad already carries the
            // whole gradient coefficient, spin coupling (the vsigma_ab
            // term) included, whether it came from the ground state or
            // from the response kernel.
            helfem::Matrix gr_a = helfem::Matrix::Zero(nang, 2);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double f = wtot(ia) / scale_r(ia);
              gr_a(ia, 0) = f * vgrad(0, ia);
              gr_a(ia, 1) = f * vgrad(1, ia);
            }
            helfem::dftgrid_common::increment_gga_split(Hma, gr_a, bf_m[im], helfem::Matrix(),
                                                        {&dr_m[im], &dth_m[im]}, {});

            if (beta) {
              helfem::Matrix gr_b = helfem::Matrix::Zero(nang, 2);
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double f = wtot(ia) / scale_r(ia);
                gr_b(ia, 0) = f * vgrad(2, ia);
                gr_b(ia, 1) = f * vgrad(3, ia);
              }
              helfem::dftgrid_common::increment_gga_split(Hmb, gr_b, bf_m[im], helfem::Matrix(),
                                                        {&dr_m[im], &dth_m[im]}, {});
            }
          }

          if (do_mgga_t || do_mgga_l) {
            helfem::Vector vtl_a = helfem::Vector::Zero(nang);
            if (do_mgga_t) vtl_a += 0.5 * vtau.row(0).transpose();
            if (do_mgga_l) vtl_a += 2.0 * vlapl.row(0).transpose();
            vtl_a.array() *= wtot.array();
            helfem::Vector wra = vtl_a.array() * inv_scale_r2.array();
            helfem::dftgrid_common::increment_lda<double>(Hma, wra, dr_m[im]);
            helfem::dftgrid_common::increment_lda<double>(Hma, wra, dth_m[im]);
            if (m2 != 0.0) {
              helfem::Vector wpa = vtl_a.array() * inv_scale_phi2.array() * m2;
              helfem::dftgrid_common::increment_lda<double>(Hma, wpa, bf_m[im]);
            }
            if (beta) {
              helfem::Vector vtl_b = helfem::Vector::Zero(nang);
              if (do_mgga_t) vtl_b += 0.5 * vtau.row(1).transpose();
              if (do_mgga_l) vtl_b += 2.0 * vlapl.row(1).transpose();
              vtl_b.array() *= wtot.array();
              helfem::Vector wrb = vtl_b.array() * inv_scale_r2.array();
              helfem::dftgrid_common::increment_lda<double>(Hmb, wrb, dr_m[im]);
              helfem::dftgrid_common::increment_lda<double>(Hmb, wrb, dth_m[im]);
              if (m2 != 0.0) {
                helfem::Vector wpb = vtl_b.array() * inv_scale_phi2.array() * m2;
                helfem::dftgrid_common::increment_lda<double>(Hmb, wpb, bf_m[im]);
              }
            }
          }

          if (do_mgga_l) {
            helfem::Vector vla = vlapl.row(0).transpose().array() * wtot.array();
            helfem::dftgrid_common::increment_mgga_lapl<double>(Hma, vla, bf_m[im], bf_lapl_m[im]);
            if (beta) {
              helfem::Vector vlb = vlapl.row(1).transpose().array() * wtot.array();
              helfem::dftgrid_common::increment_mgga_lapl<double>(Hmb, vlb, bf_m[im], bf_lapl_m[im]);
            }
          }

          // The current term is odd in m; see the restricted overload.
          const helfem::Matrix Hca = current_block(im, 0);
          const helfem::Matrix Hcb = beta ? current_block(im, 1) : helfem::Matrix();

          for (Eigen::Index i = 0; i < nbf; i++)
            for (Eigen::Index j = 0; j < nbf; j++) {
              Ha(idx[i], idx[j]) += Hma(i, j) + Hca(i, j);
              if (beta) Hb(idx[i], idx[j]) += Hmb(i, j) + Hcb(i, j);
            }
          if (mlist[im] > 0 && imirror != mlist.size()) {
            const std::vector<Eigen::Index> & jdx = bf_ind_m[imirror];
            for (Eigen::Index i = 0; i < nbf; i++)
              for (Eigen::Index j = 0; j < nbf; j++) {
                Ha(jdx[i], jdx[j]) += Hma(i, j) - Hca(i, j);
                if (beta) Hb(jdx[i], jdx[j]) += Hmb(i, j) - Hcb(i, j);
              }
          }
        }
      }

      // ---------------------------------------------------------------------

      PureMDFTGrid::PureMDFTGrid() : basp(nullptr), lang(0) {
      }

      PureMDFTGrid::PureMDFTGrid(const helfem::diatomic::basis::TwoDBasis * basp_, int lang_) : basp(basp_), lang(lang_) {
        helfem::Vector cth, wang;
        chebyshev::chebyshev(lang, cth, wang);
        if(helfem::verbose)
          printf("Pure-m DFT grid: nu rule of order l=%i has %i points; the phi integral is analytic (2 pi).\n",
                lang, (int) wang.size());
      }

      PureMDFTGrid::~PureMDFTGrid() {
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

      void PureMDFTGrid::ensure_workers(int nthread) {
        if ((int) workers_.size() < nthread) {
          workers_.reserve((size_t) nthread);
          while ((int) workers_.size() < nthread)
            workers_.emplace_back(basp, lang);
        }
      }

      /// The (element, radial point) pairs the grid loops over, flattened.
      ///
      /// The pure-m grid works one radial point at a time, and a molecule has
      /// only a handful of radial elements -- five in a typical run -- so
      /// parallelising the element loop alone would leave most of a machine
      /// idle. Flattening gives one task per radial point, which is dozens.
      static std::vector<std::pair<size_t, size_t>>
      grid_tasks(const helfem::diatomic::basis::TwoDBasis *basp) {
        std::vector<std::pair<size_t, size_t>> tasks;
        for (size_t iel = 0; iel < basp->rad_Nel(); iel++)
          for (size_t irad = 0; irad < (size_t) basp->r(iel).size(); irad++)
            tasks.push_back({iel, irad});
        return tasks;
      }

      void PureMDFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars,
                                   const helfem::Matrix & P, helfem::Matrix & H_e,
                                   double & Exc, double & Nel, double & Ekin, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/false, /*allow_laplacian=*/true);
        helfem::Matrix H = helfem::Matrix::Zero(basp->Ndummy(), basp->Ndummy());
        double exc = 0.0, ekin = 0.0, nel = 0.0;
        {
          // Expand once outside the (iel, irad) loop rather than at every radial point.
          const helfem::Matrix P_exp(basp->expand_boundaries(P));
          const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
          // Each thread accumulates into its own Fock matrix and its own
          // energy sums. Partials are summed afterwards in thread order with a
          // static schedule so a given thread count reproduces itself bit-for-bit.
          std::vector<helfem::Matrix> Hpart(nthread);
          std::vector<double> excp(nthread, 0.0), ekinp(nthread, 0.0), nelp(nthread, 0.0);
          std::exception_ptr eptr = nullptr;
          std::atomic<bool> failed(false);
#ifdef _OPENMP
#pragma omp parallel if(!nested)
#endif
          {
            PureMDFTGridWorker local_fallback;
            PureMDFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = PureMDFTGridWorker(basp, lang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func, c_func);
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
                PureMDFTGridWorker & grid = *gridp;
                helfem::Matrix & Hloc = Hpart[tid];
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel, irad);
                grid.update_density(P_exp);
                nelp[tid]  += grid.compute_Nel();
                ekinp[tid] += grid.compute_Ekin();

                grid.init_xc();
                if (x_func > 0) grid.compute_xc(x_func, x_pars, thr);
                if (c_func > 0) grid.compute_xc(c_func, c_pars, thr);

                // the assembly contracts a general vector field; build it once
                grid.build_vgrad();
                grid.build_vcurrent();
                excp[tid] += grid.eval_Exc();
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
            if (Hpart[t].size()) H += Hpart[t];
        }
        Exc = exc; Ekin = ekin; Nel = nel;
        H_e = basp->remove_boundaries(H);
      }

      void PureMDFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars,
                                   const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                                   helfem::Matrix & Ha_e, helfem::Matrix & Hb_e,
                                   double & Exc, double & Nel, double & Ekin, bool beta, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/false, /*allow_laplacian=*/true);
        helfem::Matrix Ha = helfem::Matrix::Zero(basp->Ndummy(), basp->Ndummy());
        helfem::Matrix Hb = helfem::Matrix::Zero(basp->Ndummy(), basp->Ndummy());
        double exc = 0.0, ekin = 0.0, nel = 0.0;
        {
          // Expand once outside the (iel, irad) loop rather than at every radial point.
          const helfem::Matrix Pa_exp(basp->expand_boundaries(Pa));
          const helfem::Matrix Pb_exp(basp->expand_boundaries(Pb));
          const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
          // See the restricted driver above for why each thread accumulates
          // its own Fock matrices and energy sums, and why they are summed
          // in thread order.
          std::vector<helfem::Matrix> Hapart(nthread), Hbpart(nthread);
          std::vector<double> excp(nthread, 0.0), ekinp(nthread, 0.0), nelp(nthread, 0.0);
          std::exception_ptr eptr = nullptr;
          std::atomic<bool> failed(false);
#ifdef _OPENMP
#pragma omp parallel if(!nested)
#endif
          {
            PureMDFTGridWorker local_fallback;
            PureMDFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = PureMDFTGridWorker(basp, lang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func, c_func);
              gridp->set_current(current);
              Hapart[tid] = helfem::Matrix::Zero(basp->Ndummy(), basp->Ndummy());
              Hbpart[tid] = helfem::Matrix::Zero(basp->Ndummy(), basp->Ndummy());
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
                PureMDFTGridWorker & grid = *gridp;
                helfem::Matrix & Haloc = Hapart[tid];
                helfem::Matrix & Hbloc = Hbpart[tid];
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel, irad);
                grid.update_density(Pa_exp, Pb_exp);
                nelp[tid]  += grid.compute_Nel();
                ekinp[tid] += grid.compute_Ekin();

                grid.init_xc();
                if (x_func > 0) grid.compute_xc(x_func, x_pars, thr);
                if (c_func > 0) grid.compute_xc(c_func, c_pars, thr);

                // the assembly contracts a general vector field; build it once
                grid.build_vgrad();
                grid.build_vcurrent();
                excp[tid] += grid.eval_Exc();
                grid.eval_Fxc(Haloc, Hbloc, beta);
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
        Exc = exc; Ekin = ekin; Nel = nel;
        Ha_e = basp->remove_boundaries(Ha);
        // Assign the beta output unconditionally. `beta` says whether the
        // beta channel has any electrons, not whether the caller wants an
        // output matrix: the Fock assembly adds XCb whenever the calculation
        // is unrestricted, so leaving it default-constructed makes that an
        // addition of an empty matrix -- a segfault under NDEBUG, where
        // Eigen's size assertions are compiled out. Hb is zero-initialised,
        // so this is also the right value: an empty beta channel contributes
        // no exchange-correlation potential. DFTGrid::eval_Fxc already
        // assigns unconditionally; the two grids differed in contract, and
        // this one is the default path.
        Hb_e = basp->remove_boundaries(Hb);
      }

      void PureMDFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars,
                                            const helfem::Matrix & P,
                                            const std::vector<helfem::Matrix> & dP,
                                            std::vector<helfem::Matrix> & dH_e, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/true, /*allow_laplacian=*/true);
        dH_e.assign(dP.size(), helfem::Matrix());
        if (dP.empty())
          return;
        const size_t nt = dP.size();
        const Eigen::Index ndum = (Eigen::Index) basp->Ndummy();
        std::vector<helfem::Matrix> dH(nt, helfem::Matrix::Zero(ndum, ndum));
        {
          // Expand reference and perturbation densities once outside the grid loop.
          const helfem::Matrix P_exp(basp->expand_boundaries(P));
          std::vector<helfem::Matrix> dP_exp(nt);
          for (size_t ip = 0; ip < nt; ip++)
            dP_exp[ip] = basp->expand_boundaries(dP[ip]);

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
            PureMDFTGridWorker local_fallback;
            PureMDFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = PureMDFTGridWorker(basp, lang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func, c_func);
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
                PureMDFTGridWorker & grid = *gridp;
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel, irad);
                grid.update_density(P_exp);
                // init_xc allocates the potential buffers the response is
                // written into, and resets the do_gga / do_mgga flags the
                // assembly reads; compute_vxc_fxc evaluates both first and
                // second derivatives in one libxc call.
                grid.init_xc();
                grid.init_fxc();
                if (x_func > 0) grid.compute_vxc_fxc(x_func, x_pars, thr);
                if (c_func > 0) grid.compute_vxc_fxc(c_func, c_pars, thr);
                for (size_t ip = 0; ip < nt; ip++) {
                  helfem::Matrix drho, dgrho, dtau, djp;
                  grid.eval_response_fields(dP_exp[ip], drho, dgrho, dtau, djp);
                  if (check_dfields) {
                    // The perturbed fields are linear in the perturbation,
                    // so they must equal a central difference of the
                    // reference ones. This isolates eval_response_fields
                    // from the kernel and the assembly.
                    std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_purem)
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
        for (size_t ip = 0; ip < dH.size(); ip++)
          dH_e[ip] = basp->remove_boundaries(dH[ip]);
        if (getenv("HELFEM_CHECK_DFOCK")) {
          // The response Fock matrix must equal a central difference of
          // the ground-state one. This is the check that sees the
          // mirrored +m / -m blocks: the response walks both while
          // update_density may share one, so a sharing convention that
          // does not carry over shows up here and nowhere else.
          double worst = 0.0, scale = 0.0;
          for (size_t ip = 0; ip < dP.size(); ip++) {
            // Scale the step to the perturbation; see the atomic grid for
            // why a fixed one measures its own truncation instead.
            const double h = 1e-5/std::max(1.0, dP[ip].cwiseAbs().maxCoeff());
            helfem::Matrix Hp, Hm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P + h*dP[ip]), Hp, e, n, k, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P - h*dP[ip]), Hm, e, n, k, thr);
            const helfem::Matrix fd = (Hp-Hm)/(2*h);
            worst = std::max(worst, (dH_e[ip]-fd).cwiseAbs().maxCoeff());
            scale = std::max(scale, fd.cwiseAbs().maxCoeff());
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst/std::max(1e-30, scale));
        }
      }

      void PureMDFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars, int c_func, const helfem::Vector & c_pars,
                                            const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                                            const std::vector<helfem::Matrix> & dPa,
                                            const std::vector<helfem::Matrix> & dPb,
                                            std::vector<helfem::Matrix> & dHa_e,
                                            std::vector<helfem::Matrix> & dHb_e, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/true, /*allow_laplacian=*/true);
        dHa_e.assign(dPa.size(), helfem::Matrix());
        dHb_e.assign(dPa.size(), helfem::Matrix());
        if (dPa.empty())
          return;
        if (dPb.size() != dPa.size())
          throw std::logic_error("Got a different number of alpha and beta perturbations.\n");
        const size_t nt = dPa.size();
        const Eigen::Index ndum = (Eigen::Index) basp->Ndummy();
        std::vector<helfem::Matrix> dHa(nt, helfem::Matrix::Zero(ndum, ndum));
        std::vector<helfem::Matrix> dHb(nt, helfem::Matrix::Zero(ndum, ndum));
        {
          // Expand reference and perturbation densities once outside the grid loop.
          const helfem::Matrix Pa_exp(basp->expand_boundaries(Pa));
          const helfem::Matrix Pb_exp(basp->expand_boundaries(Pb));
          std::vector<helfem::Matrix> dPa_exp(nt), dPb_exp(nt);
          for (size_t ip = 0; ip < nt; ip++) {
            dPa_exp[ip] = basp->expand_boundaries(dPa[ip]);
            dPb_exp[ip] = basp->expand_boundaries(dPb[ip]);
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
            PureMDFTGridWorker local_fallback;
            PureMDFTGridWorker * gridp = nullptr;
            const int tid = nested ? 0 : helfem_omp_thread_num();
            try {
              if (nested || tid >= (int) workers_.size())
                local_fallback = PureMDFTGridWorker(basp, lang);
              gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
              gridp->check_grad_tau_lapl(x_func, c_func);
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
                PureMDFTGridWorker & grid = *gridp;
                const size_t iel = tasks[it].first, irad = tasks[it].second;
                grid.compute_bf(iel, irad);
                grid.update_density(Pa_exp, Pb_exp);
                grid.init_xc();
                grid.init_fxc();
                if (x_func > 0) grid.compute_vxc_fxc(x_func, x_pars, thr);
                if (c_func > 0) grid.compute_vxc_fxc(c_func, c_pars, thr);
                for (size_t ip = 0; ip < nt; ip++) {
                  helfem::Matrix drho, dgrho, dtau, djp;
                  grid.eval_response_fields(dPa_exp[ip], dPb_exp[ip], drho, dgrho, dtau, djp);
                  if (check_dfields) {
                    std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_purem)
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
                    grid.update_density(Pa_exp, Pb_exp);
                  }
                  grid.set_response_potential(drho, grid.get_grho(), dgrho, dtau, djp);
                  grid.eval_Fxc(dHapart[tid][ip], dHbpart[tid][ip], true);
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
        for (size_t ip = 0; ip < dHa.size(); ip++) {
          dHa_e[ip] = basp->remove_boundaries(dHa[ip]);
          dHb_e[ip] = basp->remove_boundaries(dHb[ip]);
        }
        if (getenv("HELFEM_CHECK_DFOCK")) {
          double worst = 0.0, scale = 0.0;
          for (size_t ip = 0; ip < dPa.size(); ip++) {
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
