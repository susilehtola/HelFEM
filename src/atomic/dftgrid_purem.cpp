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
#include <helfem/chebyshev.h>
#include "../general/spherical_harmonics.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace helfem {
  namespace atomic {
    namespace dftgrid_purem {

      PureMDFTGridWorker::PureMDFTGridWorker() : basp(nullptr) {
      }

      PureMDFTGridWorker::~PureMDFTGridWorker() {
      }

      PureMDFTGridWorker::PureMDFTGridWorker(const helfem::atomic::basis::TwoDBasis * basp_, int lang) : basp(basp_) {
        chebyshev::chebyshev(lang, cth, wang);
        const Eigen::Index nang = cth.size();
        sth.resize(nang);
        for (Eigen::Index ia = 0; ia < nang; ia++) {
          const double c = cth(ia);
          sth(ia) = std::sqrt(std::max((1.0 - c) * (1.0 + c), 0.0));
        }

        // Distinct m values present in the basis
        const Eigen::VectorXi mv(basp->mval());
        const Eigen::VectorXi lv(basp->lval());
        for (size_t i = 0; i < (size_t) mv.size(); i++) {
          const int m = (int) mv(i);
          if (std::find(mlist.begin(), mlist.end(), m) == mlist.end())
            mlist.push_back(m);
        }
        std::sort(mlist.begin(), mlist.end());

        // Precompute real angular factors Y_l^m(theta, 0) and dY_l^m/dtheta
        lval_m.assign(mlist.size(), std::vector<int>());
        shell_idx_m.assign(mlist.size(), std::vector<size_t>());
        sph_m.assign(mlist.size(), std::vector<helfem::Vector>());
        dsph_m.assign(mlist.size(), std::vector<helfem::Vector>());
        for (size_t im = 0; im < mlist.size(); im++) {
          const int m = mlist[im];
          for (size_t i = 0; i < (size_t) mv.size(); i++) {
            if ((int) mv(i) != m) continue;
            const int l = (int) lv(i);
            lval_m[im].push_back(l);
            shell_idx_m[im].push_back(i);

            helfem::Vector sph(nang), dsph(nang);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double c = cth(ia);
              const double s = sth(ia);
              const double cotth = (s > 0.0) ? c / s : 0.0;

              const double Y = std::real(::spherical_harmonics(l, m, c, 0.0));
              sph(ia) = Y;
              double dY = m * cotth * Y;
              if (m < l)
                dY += std::sqrt((double) (l - m) * (double) (l + m + 1))
                      * std::real(::spherical_harmonics(l, m + 1, c, 0.0));
              dsph(ia) = dY;
            }
            sph_m[im].push_back(sph);
            dsph_m[im].push_back(dsph);
          }
        }

        cached_iel = (size_t) -1;
        cache_valid = false;
        cached_need_df = false;
        cached_do_lapl = false;
      }

      void PureMDFTGridWorker::compute_bf(size_t iel, size_t irad) {
        const Eigen::Index nang = cth.size();
        const bool need_df = do_grad || do_tau || do_lapl;

        r0_cur = basp->r(iel)(irad);
        const double wr = basp->wrad(iel)(irad);
        inv_r0 = 1.0 / r0_cur;
        inv_r02 = inv_r0 * inv_r0;

        inv_scale_phi.resize(nang);
        inv_scale_phi2.resize(nang);
        wtot.resize(nang);
        const double wpref = 2.0 * M_PI * wr * r0_cur * r0_cur;
        for (Eigen::Index ia = 0; ia < nang; ia++) {
          const double hphi = r0_cur * sth(ia);
          inv_scale_phi(ia)  = (hphi > 0.0) ? 1.0 / hphi : 0.0;
          inv_scale_phi2(ia) = (hphi > 0.0) ? 1.0 / (hphi * hphi) : 0.0;
          // sin(theta) is already included in wang; 2*pi is the analytic phi integral.
          wtot(ia) = wpref * wang(ia);
        }

        if (!cache_valid || iel != cached_iel ||
            (need_df && !cached_need_df) || (do_lapl && !cached_do_lapl)) {
          rad_f = basp->radial().bf(iel);
          cached_need_df = need_df;
          cached_do_lapl = do_lapl;
          if (need_df)
            rad_df = basp->radial().df(iel);
          if (do_lapl)
            rad_lf = basp->radial().lf(iel);
          cached_iel = iel;
          cache_valid = true;
        }

        const auto range = basp->radial_element_range(iel);
        const size_t ifirst = range.first;
        const Eigen::Index Nr = rad_f.cols();
        const size_t Nradf = basp->Nrad();

        const size_t nm = mlist.size();
        bf_ind_m.assign(nm, std::vector<Eigen::Index>());
        bf_m.assign(nm, helfem::Matrix());
        dr_m.assign(nm, helfem::Matrix());
        dth_m.assign(nm, helfem::Matrix());
        bf_lapl_m.assign(nm, helfem::Matrix());

        for (size_t im = 0; im < nm; im++) {
          const size_t nsh = lval_m[im].size();
          const Eigen::Index nbf = (Eigen::Index) nsh * Nr;
          if (!nbf) continue;

          bf_ind_m[im].resize((size_t) nbf);
          for (size_t ish = 0; ish < nsh; ish++) {
            const size_t iam = shell_idx_m[im][ish];
            for (Eigen::Index j = 0; j < Nr; j++)
              bf_ind_m[im][ish * (size_t) Nr + (size_t) j] =
                  (Eigen::Index) (Nradf * iam + ifirst + (size_t) j);
          }

          bf_m[im].resize(nbf, nang);
          if (need_df) {
            dr_m[im].resize(nbf, nang);
            dth_m[im].resize(nbf, nang);
          }
          if (do_lapl)
            bf_lapl_m[im].resize(nbf, nang);

          for (size_t ish = 0; ish < nsh; ish++) {
            const int l = lval_m[im][ish];
            const double ll1 = (double) (l * (l + 1));
            const helfem::Vector & Y  = sph_m[im][ish];
            const helfem::Vector & dY = dsph_m[im][ish];

            for (Eigen::Index j = 0; j < Nr; j++) {
              const Eigen::Index row = (Eigen::Index) ish * Nr + j;
              const double f = rad_f(irad, j);
              bf_m[im].row(row) = Y.transpose() * f;
              if (need_df) {
                dr_m[im].row(row)  = Y.transpose()  * rad_df(irad, j);
                dth_m[im].row(row) = dY.transpose() * f;
              }
              if (do_lapl) {
                const double lrad = rad_lf(irad, j) + 2.0 * rad_df(irad, j) * inv_r0
                                    - ll1 * f * inv_r02;
                bf_lapl_m[im].row(row) = Y.transpose() * lrad;
              }
            }
          }
        }
      }

      static bool gather_block_nz(const helfem::Matrix & P,
                                  const std::vector<Eigen::Index> & idx,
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

      void PureMDFTGridWorker::update_density(const helfem::Matrix & P) {
        if (!P.size())
          throw std::runtime_error("Error - density matrix is empty!\n");
        polarized = false;

        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        rho = helfem::Matrix::Zero(1, nang);
        rho_m.assign(nm, helfem::Vector::Zero(nang));
        Pv_m.assign(nm, helfem::Matrix());

        // Cache non-empty gathered blocks so tau/lapl does not re-gather them.
        std::vector<helfem::Matrix> Pblks(nm);
        std::vector<char> nz_m(nm, 0);

        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          if (!gather_block_nz(P, bf_ind_m[im], Pblks[im])) continue;
          nz_m[im] = 1;
          Pv_m[im].noalias() = Pblks[im] * bf_m[im];
          rho_m[im] = (Pv_m[im].array() * bf_m[im].array()).colwise().sum().transpose();
          rho.row(0) += rho_m[im].transpose();
        }

        if (do_grad) {
          // rows 0, 1: (d rho/dr, (1/r) d rho/dtheta)
          grho  = helfem::Matrix::Zero(2, nang);
          sigma = helfem::Matrix::Zero(1, nang);
          for (size_t im = 0; im < nm; im++) {
            if (!nz_m[im]) continue;
            grho.row(0) += 2.0 * (Pv_m[im].array() * dr_m[im].array()).colwise().sum().matrix();
            grho.row(1) += (2.0 * inv_r0) * (Pv_m[im].array() * dth_m[im].array()).colwise().sum().matrix();
          }
          for (Eigen::Index ia = 0; ia < nang; ia++)
            sigma(0, ia) = grho(0, ia) * grho(0, ia) + grho(1, ia) * grho(1, ia);
        }

        if (do_tau || do_lapl) {
          helfem::Vector kin = helfem::Vector::Zero(nang);
          Pv_dr_m.assign(nm, helfem::Matrix());
          Pv_dth_m.assign(nm, helfem::Matrix());
          for (size_t im = 0; im < nm; im++) {
            if (!nz_m[im]) continue;
            Pv_dr_m[im].noalias()  = Pblks[im] * dr_m[im];
            Pv_dth_m[im].noalias() = Pblks[im] * dth_m[im];
            const double m2 = (double) (mlist[im] * mlist[im]);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double kr = Pv_dr_m[im].col(ia).dot(dr_m[im].col(ia));
              const double kt = Pv_dth_m[im].col(ia).dot(dth_m[im].col(ia)) * inv_r02;
              const double kp = m2 * rho_m[im](ia) * inv_scale_phi2(ia);
              kin(ia) += kr + kt + kp;
            }
          }

          if (do_tau) {
            tau = helfem::Matrix::Zero(1, nang);
            tau.row(0) = 0.5 * kin.transpose();
          }

          if (do_lapl) {
            lapl = helfem::Matrix::Zero(1, nang);
            for (size_t im = 0; im < nm; im++) {
              if (!nz_m[im]) continue;
              lapl.row(0) += 2.0 * (Pv_m[im].array() * bf_lapl_m[im].array()).colwise().sum().matrix();
            }
            lapl.row(0) += 2.0 * kin.transpose();
          }
        }

        if (needs_current())
          set_current_density(azimuthal_current(rho_m).transpose());
      }

      void PureMDFTGridWorker::update_density(const helfem::Matrix & Pa, const helfem::Matrix & Pb) {
        if (!Pa.size() || !Pb.size())
          throw std::runtime_error("Error - density matrix is empty!\n");
        polarized = true;

        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        rho = helfem::Matrix::Zero(2, nang);
        rhoa_m.assign(nm, helfem::Vector::Zero(nang));
        rhob_m.assign(nm, helfem::Vector::Zero(nang));
        Pav_m.assign(nm, helfem::Matrix());
        Pbv_m.assign(nm, helfem::Matrix());

        std::vector<helfem::Matrix> Pablks(nm), Pbblks(nm);
        std::vector<char> nza_m(nm, 0), nzb_m(nm, 0);

        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          if (gather_block_nz(Pa, bf_ind_m[im], Pablks[im])) {
            nza_m[im] = 1;
            Pav_m[im].noalias() = Pablks[im] * bf_m[im];
            rhoa_m[im] = (Pav_m[im].array() * bf_m[im].array()).colwise().sum().transpose();
            rho.row(0) += rhoa_m[im].transpose();
          }
          if (gather_block_nz(Pb, bf_ind_m[im], Pbblks[im])) {
            nzb_m[im] = 1;
            Pbv_m[im].noalias() = Pbblks[im] * bf_m[im];
            rhob_m[im] = (Pbv_m[im].array() * bf_m[im].array()).colwise().sum().transpose();
            rho.row(1) += rhob_m[im].transpose();
          }
        }

        if (do_grad) {
          grho  = helfem::Matrix::Zero(4, nang);
          sigma = helfem::Matrix::Zero(3, nang);
          for (size_t im = 0; im < nm; im++) {
            if (nza_m[im]) {
              grho.row(0) += 2.0 * (Pav_m[im].array() * dr_m[im].array()).colwise().sum().matrix();
              grho.row(1) += (2.0 * inv_r0) * (Pav_m[im].array() * dth_m[im].array()).colwise().sum().matrix();
            }
            if (nzb_m[im]) {
              grho.row(2) += 2.0 * (Pbv_m[im].array() * dr_m[im].array()).colwise().sum().matrix();
              grho.row(3) += (2.0 * inv_r0) * (Pbv_m[im].array() * dth_m[im].array()).colwise().sum().matrix();
            }
          }
          for (Eigen::Index ia = 0; ia < nang; ia++) {
            const double gar = grho(0, ia), gat = grho(1, ia);
            const double gbr = grho(2, ia), gbt = grho(3, ia);
            sigma(0, ia) = gar * gar + gat * gat;
            sigma(1, ia) = gar * gbr + gat * gbt;
            sigma(2, ia) = gbr * gbr + gbt * gbt;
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
            const double m2 = (double) (mlist[im] * mlist[im]);
            if (nza_m[im]) {
              Pav_dr_m[im].noalias()  = Pablks[im] * dr_m[im];
              Pav_dth_m[im].noalias() = Pablks[im] * dth_m[im];
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double kar = Pav_dr_m[im].col(ia).dot(dr_m[im].col(ia));
                const double kat = Pav_dth_m[im].col(ia).dot(dth_m[im].col(ia)) * inv_r02;
                const double kap = m2 * rhoa_m[im](ia) * inv_scale_phi2(ia);
                kina(ia) += kar + kat + kap;
              }
            }
            if (nzb_m[im]) {
              Pbv_dr_m[im].noalias()  = Pbblks[im] * dr_m[im];
              Pbv_dth_m[im].noalias() = Pbblks[im] * dth_m[im];
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double kbr = Pbv_dr_m[im].col(ia).dot(dr_m[im].col(ia));
                const double kbt = Pbv_dth_m[im].col(ia).dot(dth_m[im].col(ia)) * inv_r02;
                const double kbp = m2 * rhob_m[im](ia) * inv_scale_phi2(ia);
                kinb(ia) += kbr + kbt + kbp;
              }
            }
          }

          if (do_tau) {
            tau = helfem::Matrix::Zero(2, nang);
            tau.row(0) = 0.5 * kina.transpose();
            tau.row(1) = 0.5 * kinb.transpose();
          }

          if (do_lapl) {
            lapl = helfem::Matrix::Zero(2, nang);
            for (size_t im = 0; im < nm; im++) {
              if (nza_m[im])
                lapl.row(0) += 2.0 * (Pav_m[im].array() * bf_lapl_m[im].array()).colwise().sum().matrix();
              if (nzb_m[im])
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

      helfem::Vector PureMDFTGridWorker::azimuthal_current(const std::vector<helfem::Vector> & rhom) const {
        helfem::Vector j = helfem::Vector::Zero(cth.size());
        for (size_t im = 0; im < mlist.size(); im++)
          if (mlist[im] != 0 && rhom[im].size() == j.size())
            j += (double) mlist[im] * rhom[im];
        return j.cwiseProduct(inv_scale_phi);
      }

      void PureMDFTGridWorker::eval_response_fields(const helfem::Matrix & dP,
                                                    helfem::Matrix & drho,
                                                    helfem::Matrix & dgrho,
                                                    helfem::Matrix & dtau,
                                                    helfem::Matrix & djp) const {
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
          const helfem::Matrix dPv(dPblk * bf_m[im]);
          const helfem::Vector drho_m =
              (dPv.array() * bf_m[im].array()).colwise().sum().transpose();
          drho.row(0) += drho_m.transpose();
          drhom[im] = drho_m;

          if (do_grad) {
            dgrho.row(0) += 2.0 * (dPv.array() * dr_m[im].array()).colwise().sum().matrix();
            dgrho.row(1) += (2.0 * inv_r0) * (dPv.array() * dth_m[im].array()).colwise().sum().matrix();
          }

          if (do_tau) {
            const helfem::Matrix dPv_dr(dPblk * dr_m[im]);
            const helfem::Matrix dPv_dth(dPblk * dth_m[im]);
            const double m2 = (double) (mlist[im] * mlist[im]);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              const double kr = dPv_dr.col(ia).dot(dr_m[im].col(ia));
              const double kt = dPv_dth.col(ia).dot(dth_m[im].col(ia)) * inv_r02;
              const double kp = m2 * drho_m(ia) * inv_scale_phi2(ia);
              dkin(ia) += kr + kt + kp;
            }
          }
        }

        if (do_tau) {
          dtau = helfem::Matrix::Zero(1, nang);
          dtau.row(0) = 0.5 * dkin.transpose();
        } else {
          dtau = helfem::Matrix();
        }

        if (needs_current())
          djp = azimuthal_current(drhom).transpose();
        else
          djp = helfem::Matrix();
      }

      void PureMDFTGridWorker::eval_response_fields(const helfem::Matrix & dPa,
                                                    const helfem::Matrix & dPb,
                                                    helfem::Matrix & drho,
                                                    helfem::Matrix & dgrho,
                                                    helfem::Matrix & dtau,
                                                    helfem::Matrix & djp) const {
        const Eigen::Index nang = cth.size();
        const size_t nm = mlist.size();

        drho = helfem::Matrix::Zero(2, nang);
        if (do_grad) dgrho = helfem::Matrix::Zero(4, nang);
        else         dgrho = helfem::Matrix();
        helfem::Vector dkina = helfem::Vector::Zero(nang);
        helfem::Vector dkinb = helfem::Vector::Zero(nang);
        std::vector<helfem::Vector> drhoam(nm), drhobm(nm);
        helfem::Matrix dPablk, dPbblk;

        for (size_t im = 0; im < nm; im++) {
          if (bf_ind_m[im].empty()) continue;
          const double m2 = (double) (mlist[im] * mlist[im]);
          if (gather_block_nz(dPa, bf_ind_m[im], dPablk)) {
            const helfem::Matrix dPav(dPablk * bf_m[im]);
            const helfem::Vector drhoa_m =
                (dPav.array() * bf_m[im].array()).colwise().sum().transpose();
            drho.row(0) += drhoa_m.transpose();
            drhoam[im] = drhoa_m;

            if (do_grad) {
              dgrho.row(0) += 2.0 * (dPav.array() * dr_m[im].array()).colwise().sum().matrix();
              dgrho.row(1) += (2.0 * inv_r0) * (dPav.array() * dth_m[im].array()).colwise().sum().matrix();
            }

            if (do_tau) {
              const helfem::Matrix dPav_dr(dPablk * dr_m[im]);
              const helfem::Matrix dPav_dth(dPablk * dth_m[im]);
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double kar = dPav_dr.col(ia).dot(dr_m[im].col(ia));
                const double kat = dPav_dth.col(ia).dot(dth_m[im].col(ia)) * inv_r02;
                const double kap = m2 * drhoa_m(ia) * inv_scale_phi2(ia);
                dkina(ia) += kar + kat + kap;
              }
            }
          }
          if (gather_block_nz(dPb, bf_ind_m[im], dPbblk)) {
            const helfem::Matrix dPbv(dPbblk * bf_m[im]);
            const helfem::Vector drhob_m =
                (dPbv.array() * bf_m[im].array()).colwise().sum().transpose();
            drho.row(1) += drhob_m.transpose();
            drhobm[im] = drhob_m;

            if (do_grad) {
              dgrho.row(2) += 2.0 * (dPbv.array() * dr_m[im].array()).colwise().sum().matrix();
              dgrho.row(3) += (2.0 * inv_r0) * (dPbv.array() * dth_m[im].array()).colwise().sum().matrix();
            }

            if (do_tau) {
              const helfem::Matrix dPbv_dr(dPbblk * dr_m[im]);
              const helfem::Matrix dPbv_dth(dPbblk * dth_m[im]);
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                const double kbr = dPbv_dr.col(ia).dot(dr_m[im].col(ia));
                const double kbt = dPbv_dth.col(ia).dot(dth_m[im].col(ia)) * inv_r02;
                const double kbp = m2 * drhob_m(ia) * inv_scale_phi2(ia);
                dkinb(ia) += kbr + kbt + kbp;
              }
            }
          }
        }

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
        const double h = 1e-5;
        update_density(helfem::Matrix(P + h * dP));
        const helfem::Matrix rp(rho), gp(grho), tp(tau), jpp(jp);
        update_density(helfem::Matrix(P - h * dP));
        const helfem::Matrix rm(rho), gm(grho), tm(tau), jpm(jp);
        helfem::dftgrid_common::report_dfields("drho", drho, helfem::Matrix((rp - rm) / (2 * h)));
        if (do_grad)
          helfem::dftgrid_common::report_dfields("dgrho", dgrho, helfem::Matrix((gp - gm) / (2 * h)));
        if (do_tau)
          helfem::dftgrid_common::report_dfields("dtau", dtau, helfem::Matrix((tp - tm) / (2 * h)));
        if (needs_current())
          helfem::dftgrid_common::report_dfields("djp", djp, helfem::Matrix((jpp - jpm) / (2 * h)));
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
        update_density(helfem::Matrix(Pa + h * dPa), helfem::Matrix(Pb + h * dPb));
        const helfem::Matrix rp(rho), gp(grho), tp(tau), jpp(jp);
        update_density(helfem::Matrix(Pa - h * dPa), helfem::Matrix(Pb - h * dPb));
        const helfem::Matrix rm(rho), gm(grho), tm(tau), jpm(jp);
        helfem::dftgrid_common::report_dfields("drho", drho, helfem::Matrix((rp - rm) / (2 * h)));
        if (do_grad)
          helfem::dftgrid_common::report_dfields("dgrho", dgrho, helfem::Matrix((gp - gm) / (2 * h)));
        if (do_tau)
          helfem::dftgrid_common::report_dfields("dtau", dtau, helfem::Matrix((tp - tm) / (2 * h)));
        if (needs_current())
          helfem::dftgrid_common::report_dfields("djp", djp, helfem::Matrix((jpp - jpm) / (2 * h)));
      }

      double PureMDFTGridWorker::compute_laplsum() const {
        double sum = 0.0;
        if (lapl.cols() == wtot.size()) {
          if (!polarized) {
            for (Eigen::Index ip = 0; ip < wtot.size(); ip++)
              sum += wtot(ip) * lapl(0, ip);
          } else {
            for (Eigen::Index ip = 0; ip < wtot.size(); ip++)
              sum += wtot(ip) * (lapl(0, ip) + lapl(1, ip));
          }
        }
        return sum;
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

      size_t PureMDFTGridWorker::mirror_block(size_t im) const {
        for (size_t jm = 0; jm < mlist.size(); jm++)
          if (mlist[jm] == -mlist[im] && lval_m[jm] == lval_m[im])
            return jm;
        return mlist.size();
      }

      helfem::Matrix PureMDFTGridWorker::current_block(size_t im, Eigen::Index spin) const {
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
            // h_r = 1, h_theta = r0
            helfem::Matrix gr(nang, 2);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              gr(ia, 0) = wtot(ia) * vgrad(0, ia);
              gr(ia, 1) = (wtot(ia) * inv_r0) * vgrad(1, ia);
            }
            helfem::dftgrid_common::increment_gga_split(Hm, gr, bf_m[im], helfem::Matrix(),
                                                        {&dr_m[im], &dth_m[im]}, {});
          }

          if (do_mgga_t || do_mgga_l) {
            helfem::Vector vtl = helfem::Vector::Zero(nang);
            if (do_mgga_t) vtl += 0.5 * vtau.row(0).transpose();
            if (do_mgga_l) vtl += 2.0 * vlapl.row(0).transpose();
            vtl.array() *= wtot.array();
            // 1/h_r^2 = 1, 1/h_theta^2 = inv_r02
            helfem::dftgrid_common::increment_lda<double>(Hm, vtl, dr_m[im]);
            helfem::Vector wt = vtl * inv_r02;
            helfem::dftgrid_common::increment_lda<double>(Hm, wt, dth_m[im]);
            const double m2 = (double) (mlist[im] * mlist[im]);
            if (m2 != 0.0) {
              helfem::Vector wp = vtl.array() * inv_scale_phi2.array() * m2;
              helfem::dftgrid_common::increment_lda<double>(Hm, wp, bf_m[im]);
            }
          }

          if (do_mgga_l) {
            helfem::Vector vl = vlapl.row(0).transpose().array() * wtot.array();
            helfem::dftgrid_common::increment_mgga_lapl<double>(Hm, vl, bf_m[im], bf_lapl_m[im]);
          }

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
            helfem::Matrix gr_a(nang, 2);
            for (Eigen::Index ia = 0; ia < nang; ia++) {
              gr_a(ia, 0) = wtot(ia) * vgrad(0, ia);
              gr_a(ia, 1) = (wtot(ia) * inv_r0) * vgrad(1, ia);
            }
            helfem::dftgrid_common::increment_gga_split(Hma, gr_a, bf_m[im], helfem::Matrix(),
                                                        {&dr_m[im], &dth_m[im]}, {});
            if (beta) {
              helfem::Matrix gr_b(nang, 2);
              for (Eigen::Index ia = 0; ia < nang; ia++) {
                gr_b(ia, 0) = wtot(ia) * vgrad(2, ia);
                gr_b(ia, 1) = (wtot(ia) * inv_r0) * vgrad(3, ia);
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
            helfem::dftgrid_common::increment_lda<double>(Hma, vtl_a, dr_m[im]);
            helfem::Vector wta = vtl_a * inv_r02;
            helfem::dftgrid_common::increment_lda<double>(Hma, wta, dth_m[im]);
            if (m2 != 0.0) {
              helfem::Vector wpa = vtl_a.array() * inv_scale_phi2.array() * m2;
              helfem::dftgrid_common::increment_lda<double>(Hma, wpa, bf_m[im]);
            }
            if (beta) {
              helfem::Vector vtl_b = helfem::Vector::Zero(nang);
              if (do_mgga_t) vtl_b += 0.5 * vtau.row(1).transpose();
              if (do_mgga_l) vtl_b += 2.0 * vlapl.row(1).transpose();
              vtl_b.array() *= wtot.array();
              helfem::dftgrid_common::increment_lda<double>(Hmb, vtl_b, dr_m[im]);
              helfem::Vector wtb = vtl_b * inv_r02;
              helfem::dftgrid_common::increment_lda<double>(Hmb, wtb, dth_m[im]);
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

      PureMDFTGrid::PureMDFTGrid(const helfem::atomic::basis::TwoDBasis * basp_, int lang_) : basp(basp_), lang(lang_) {
        helfem::Vector cth, wang;
        chebyshev::chebyshev(lang, cth, wang);
        if (helfem::verbose)
          printf("Pure-m atomic DFT grid: theta rule of order l=%i has %i points; the phi integral is analytic (2 pi).\n",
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

      static std::vector<std::pair<size_t, size_t>>
      grid_tasks(const helfem::atomic::basis::TwoDBasis * basp) {
        std::vector<std::pair<size_t, size_t>> tasks;
        for (size_t iel = 0; iel < basp->rad_Nel(); iel++)
          for (size_t irad = 0; irad < (size_t) basp->r(iel).size(); irad++)
            tasks.push_back({iel, irad});
        return tasks;
      }

      void PureMDFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars,
                                  int c_func, const helfem::Vector & c_pars,
                                  const helfem::Matrix & P, helfem::Matrix & H,
                                  double & Exc, double & Nel, double & Ekin, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/false, /*allow_laplacian=*/true);
        const Eigen::Index nbf = P.rows();
        H = helfem::Matrix::Zero(nbf, nbf);
        const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
        std::vector<helfem::Matrix> Hpart(nthread);
        std::vector<double> excp(nthread, 0.0), ekinp(nthread, 0.0), nelp(nthread, 0.0), laplp(nthread, 0.0);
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
          for (long it = 0; it < (long) tasks.size(); it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              PureMDFTGridWorker & grid = *gridp;
              helfem::Matrix & Hloc = Hpart[tid];
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(P);
              nelp[tid]  += grid.compute_Nel();
              ekinp[tid] += grid.compute_Ekin();
              laplp[tid] += grid.compute_laplsum();

              grid.init_xc();
              if (x_func > 0) grid.compute_xc(x_func, x_pars, thr);
              if (c_func > 0) grid.compute_xc(c_func, c_pars, thr);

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

        double exc = 0.0, ekin = 0.0, nel = 0.0, lapl = 0.0;
        for (int t = 0; t < nthread; t++) {
          exc += excp[t]; ekin += ekinp[t]; nel += nelp[t]; lapl += laplp[t];
          if (Hpart[t].size()) H += Hpart[t];
        }
        Exc = exc; Ekin = ekin; Nel = nel;
        if (helfem::verbose)
          printf("Integral over laplacian %e\n", lapl);
      }

      void PureMDFTGrid::eval_Fxc(int x_func, const helfem::Vector & x_pars,
                                  int c_func, const helfem::Vector & c_pars,
                                  const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                                  helfem::Matrix & Ha, helfem::Matrix & Hb,
                                  double & Exc, double & Nel, double & Ekin, bool beta, double thr) {
        const bool nested = helfem_omp_in_parallel();
        const int nthread = nested ? 1 : helfem_omp_max_threads();
        if (!nested) ensure_workers(nthread);
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/false, /*allow_laplacian=*/true);
        const Eigen::Index nbf = Pa.rows();
        Ha = helfem::Matrix::Zero(nbf, nbf);
        Hb = helfem::Matrix::Zero(nbf, nbf);
        const std::vector<std::pair<size_t, size_t>> tasks = grid_tasks(basp);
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
          for (long it = 0; it < (long) tasks.size(); it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              PureMDFTGridWorker & grid = *gridp;
              helfem::Matrix & Haloc = Hapart[tid];
              helfem::Matrix & Hbloc = Hbpart[tid];
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(Pa, Pb);
              nelp[tid]  += grid.compute_Nel();
              ekinp[tid] += grid.compute_Ekin();

              grid.init_xc();
              if (x_func > 0) grid.compute_xc(x_func, x_pars, thr);
              if (c_func > 0) grid.compute_xc(c_func, c_pars, thr);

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

        double exc = 0.0, ekin = 0.0, nel = 0.0;
        for (int t = 0; t < nthread; t++) {
          exc += excp[t]; ekin += ekinp[t]; nel += nelp[t];
          if (Hapart[t].size()) { Ha += Hapart[t]; Hb += Hbpart[t]; }
        }
        Exc = exc; Ekin = ekin; Nel = nel;
      }

      void PureMDFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars,
                                           int c_func, const helfem::Vector & c_pars,
                                           const helfem::Matrix & P,
                                           const std::vector<helfem::Matrix> & dP,
                                           std::vector<helfem::Matrix> & dH, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/false, thr, /*response=*/true, /*allow_laplacian=*/true);
        const Eigen::Index nbf = P.rows();
        const size_t nt = dP.size();
        dH.assign(nt, helfem::Matrix::Zero(nbf, nbf));
        if (dP.empty())
          return;
        for (size_t ip = 0; ip < nt; ip++)
          if (dP[ip].rows() != P.rows() || dP[ip].cols() != P.cols())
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
          PureMDFTGridWorker local_fallback;
          PureMDFTGridWorker * gridp = nullptr;
          const int tid = nested ? 0 : helfem_omp_thread_num();
          try {
            if (nested || tid >= (int) workers_.size())
              local_fallback = PureMDFTGridWorker(basp, lang);
            gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
            gridp->check_grad_tau_lapl(x_func, c_func);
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
          for (long it = 0; it < (long) tasks.size(); it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              PureMDFTGridWorker & grid = *gridp;
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(P);
              grid.init_xc();
              grid.init_fxc();
              if (x_func > 0) grid.compute_vxc_fxc(x_func, x_pars, thr);
              if (c_func > 0) grid.compute_vxc_fxc(c_func, c_pars, thr);
              for (size_t ip = 0; ip < nt; ip++) {
                helfem::Matrix drho, dgrho, dtau, djp;
                grid.eval_response_fields(dP[ip], drho, dgrho, dtau, djp);
                if (check_dfields) {
                  std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_atom_purem)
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

        if (getenv("HELFEM_CHECK_DFOCK")) {
          double worst = 0.0, scale = 0.0;
          for (size_t ip = 0; ip < nt; ip++) {
            const double h = 1e-5 / std::max(1.0, dP[ip].cwiseAbs().maxCoeff());
            helfem::Matrix Hp, Hm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P + h * dP[ip]), Hp, e, n, k, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars, helfem::Matrix(P - h * dP[ip]), Hm, e, n, k, thr);
            const helfem::Matrix fd = (Hp - Hm) / (2 * h);
            worst = std::max(worst, (dH[ip] - fd).cwiseAbs().maxCoeff());
            scale = std::max(scale, fd.cwiseAbs().maxCoeff());
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst / std::max(1e-30, scale));
        }
      }

      void PureMDFTGrid::eval_Fxc_response(int x_func, const helfem::Vector & x_pars,
                                           int c_func, const helfem::Vector & c_pars,
                                           const helfem::Matrix & Pa, const helfem::Matrix & Pb,
                                           const std::vector<helfem::Matrix> & dPa,
                                           const std::vector<helfem::Matrix> & dPb,
                                           std::vector<helfem::Matrix> & dHa,
                                           std::vector<helfem::Matrix> & dHb, double thr) {
        const bool nested = helfem_omp_in_parallel();
        helfem::dftgrid_common::validate_grid_functionals(
            workers_, nested, x_func, x_pars, c_func, c_pars,
            /*polarized=*/true, thr, /*response=*/true, /*allow_laplacian=*/true);
        const Eigen::Index nbf = Pa.rows();
        const size_t nt = dPa.size();
        dHa.assign(nt, helfem::Matrix::Zero(nbf, nbf));
        dHb.assign(nt, helfem::Matrix::Zero(nbf, nbf));
        if (dPa.empty())
          return;
        if (dPb.size() != dPa.size())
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
          PureMDFTGridWorker local_fallback;
          PureMDFTGridWorker * gridp = nullptr;
          const int tid = nested ? 0 : helfem_omp_thread_num();
          try {
            if (nested || tid >= (int) workers_.size())
              local_fallback = PureMDFTGridWorker(basp, lang);
            gridp = (!nested && tid < (int) workers_.size()) ? &workers_[tid] : &local_fallback;
            gridp->check_grad_tau_lapl(x_func, c_func);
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
          for (long it = 0; it < (long) tasks.size(); it++) {
            if (failed.load(std::memory_order_relaxed))
              continue;
            try {
              PureMDFTGridWorker & grid = *gridp;
              const size_t iel = tasks[it].first, irad = tasks[it].second;
              grid.compute_bf(iel, irad);
              grid.update_density(Pa, Pb);
              grid.init_xc();
              grid.init_fxc();
              if (x_func > 0) grid.compute_vxc_fxc(x_func, x_pars, thr);
              if (c_func > 0) grid.compute_vxc_fxc(c_func, c_pars, thr);
              for (size_t ip = 0; ip < nt; ip++) {
                helfem::Matrix drho, dgrho, dtau, djp;
                grid.eval_response_fields(dPa[ip], dPb[ip], drho, dgrho, dtau, djp);
                if (check_dfields) {
                  std::exception_ptr crit_eptr;
#ifdef _OPENMP
#pragma omp critical(helfem_dfields_atom_purem)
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
                  grid.update_density(Pa, Pb);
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

        if (getenv("HELFEM_CHECK_DFOCK")) {
          double worst = 0.0, scale = 0.0;
          for (size_t ip = 0; ip < nt; ip++) {
            const double h = 1e-5 / std::max({1.0, dPa[ip].cwiseAbs().maxCoeff(),
                                              dPb[ip].cwiseAbs().maxCoeff()});
            helfem::Matrix Hap, Ham, Hbp, Hbm;
            double e, n, k;
            eval_Fxc(x_func, x_pars, c_func, c_pars,
                     helfem::Matrix(Pa + h * dPa[ip]), helfem::Matrix(Pb + h * dPb[ip]),
                     Hap, Hbp, e, n, k, true, thr);
            eval_Fxc(x_func, x_pars, c_func, c_pars,
                     helfem::Matrix(Pa - h * dPa[ip]), helfem::Matrix(Pb - h * dPb[ip]),
                     Ham, Hbm, e, n, k, true, thr);
            const helfem::Matrix fda = (Hap - Ham) / (2 * h), fdb = (Hbp - Hbm) / (2 * h);
            worst = std::max(worst, (dHa[ip] - fda).cwiseAbs().maxCoeff());
            worst = std::max(worst, (dHb[ip] - fdb).cwiseAbs().maxCoeff());
            scale = std::max(scale, fda.cwiseAbs().maxCoeff());
            scale = std::max(scale, fdb.cwiseAbs().maxCoeff());
          }
          fprintf(stderr, "DFOCK worst |analytic-FD| = %.3e  (scale %.3e, "
                  "rel %.3e)\n", worst, scale, worst / std::max(1e-30, scale));
        }
      }

    }
  }
}
