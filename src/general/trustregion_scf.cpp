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
#include "trustregion_scf.h"

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef EIGEN_USE_BLAS
extern "C" {
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a,
             const int *lda, double *w, double *work, const int *lwork,
             int *iwork, const int *liwork, int *info);
}
#endif

namespace helfem {
  namespace trscf {

    namespace {
      /// An occupation this close to empty or full counts as integer: the
      /// filling coordinate of such a block sits on a kink (an orbital
      /// just filled) or a bound (the block is empty), not in the smooth
      /// interior, so it is not a free parameter.
      const double occ_tol = 1e-6;
      /// Floor on |lambda - mu| in the preconditioner, matching
      /// OpenTrustRegion's own precond_floor.
      const double precond_floor = 1e-10;

      /// Fast thread-safe symmetric eigendecomposition (ascending eigenvalues).
      /// Uses LAPACK's divide-and-conquer dsyevd_ when LP64 LAPACK is linked
      /// (EIGEN_USE_BLAS), which is ~1.75x faster than Eigen's QR solver
      /// serially and ~9.6x faster when parallelized across blocks.
      void sym_eig(const helfem::Matrix &A, helfem::Vector &evals,
                   helfem::Matrix &evecs) {
        const Eigen::Index n = A.rows();
        if (n == 0) {
          evals.resize(0);
          evecs.resize(0, 0);
          return;
        }
        if (n == 1) {
          evals = helfem::Vector::Constant(1, A(0, 0));
          evecs = helfem::Matrix::Ones(1, 1);
          return;
        }
#ifdef EIGEN_USE_BLAS
        evecs = A;
        evals.resize(n);
        const char jobz = 'V', uplo = 'L';
        const int ni = (int)n;
        int lwork = -1, liwork = -1, info = 0;
        double wkopt = 0.0;
        int iwkopt = 0;
        dsyevd_(&jobz, &uplo, &ni, evecs.data(), &ni, evals.data(), &wkopt,
                &lwork, &iwkopt, &liwork, &info);
        if (info == 0) {
          lwork = std::max(1, (int)wkopt);
          liwork = std::max(1, iwkopt);
          std::vector<double> work((size_t)lwork);
          std::vector<int> iwork((size_t)liwork);
          dsyevd_(&jobz, &uplo, &ni, evecs.data(), &ni, evals.data(),
                  work.data(), &lwork, iwork.data(), &liwork, &info);
          if (info == 0)
            return;
        }
#endif
        Eigen::SelfAdjointEigenSolver<helfem::Matrix> es(A);
        evals = es.eigenvalues();
        evecs = es.eigenvectors();
      }

      /// exp(A) for a real antisymmetric A. i*A is Hermitian, so
      /// diagonalizing it exponentiates the eigenvalues exactly and the
      /// result is orthogonal by construction -- no scaling-and-squaring
      /// truncation, and no dependence on Eigen's unsupported modules.
      helfem::Matrix expm_skew(const helfem::Matrix &A) {
        const Eigen::Index n = A.rows();
        if (n == 0)
          return helfem::Matrix(0, 0);
        const std::complex<double> im(0.0, 1.0);
        Eigen::MatrixXcd H = im * A.cast<std::complex<double>>();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(H);
        Eigen::VectorXcd ph =
            (-im * es.eigenvalues().cast<std::complex<double>>()).array().exp();
        return (es.eigenvectors() * ph.asDiagonal() *
                es.eigenvectors().adjoint())
            .real();
      }

      /// U * exp(kappa), where kappa is antisymmetric and supported only
      /// on rows and columns 0..m-1 (the occupied and fractionally
      /// occupied orbitals; rotations among the virtuals are redundant
      /// and are not parameters).
      ///
      /// That support means kappa has rank at most 2m: its range lies in
      /// span{e_0..e_{m-1}} plus the virtual part of its first m columns.
      /// Projecting onto an orthonormal basis Q = [I_m, 0; 0, Zq] of those 2m
      /// directions turns the exponential into a 2m x 2m problem,
      /// exp(kappa) = I + Q (exp(Q'kappa Q) - I) Q', computed directly from
      /// the thin QR factor without forming Q or multiplying dense n x n
      /// matrices -- O(n^2 m) instead of O(n^3).
      helfem::Matrix apply_kappa(const helfem::Matrix &U,
                                 const helfem::Matrix &kappa, Eigen::Index m) {
        const Eigen::Index n = kappa.rows();
        if (m <= 0 || kappa.cwiseAbs().maxCoeff() == 0.0)
          return U;
        if (2 * m >= n)
          // The projection would not shrink anything.
          return U * expm_skew(kappa);

        const Eigen::Index nv = n - m;
        // Orthonormal basis of the virtual part of the first m columns.
        const auto Kvo = kappa.bottomLeftCorner(nv, m);
        Eigen::HouseholderQR<helfem::Matrix> qr(Kvo);
        const helfem::Matrix Zq =
            qr.householderQ() * helfem::Matrix::Identity(nv, m);
        const helfem::Matrix B = Zq.transpose() * Kvo; // m x m

        helfem::Matrix kt = helfem::Matrix::Zero(2 * m, 2 * m);
        kt.topLeftCorner(m, m) = kappa.topLeftCorner(m, m);
        kt.bottomLeftCorner(m, m) = B;
        kt.topRightCorner(m, m) = -B.transpose();
        // Antisymmetrize away roundoff so expm_skew's Hermitian eigensolver
        // sees an exact skew-symmetric matrix.
        kt = 0.5 * (kt - kt.transpose());
        helfem::Matrix E = expm_skew(kt);
        E.diagonal().array() -= 1.0;

        // U * Q = [U_occ, U_vir * Zq]
        helfem::Matrix UQ(n, 2 * m);
        UQ.leftCols(m) = U.leftCols(m);
        UQ.rightCols(m).noalias() = U.rightCols(nv) * Zq;
        const helfem::Matrix W = UQ * E; // n x 2m

        helfem::Matrix out = U;
        out.leftCols(m).noalias() += W.leftCols(m);
        out.rightCols(nv).noalias() += W.rightCols(m) * Zq.transpose();
        return out;
      }

      /// Symmetric (Loewdin) reorthonormalization, to stop the reference
      /// orbitals drifting off the orthogonal manifold over many
      /// macroiterations of rounded exponentials. Returns true if U was
      /// modified; skips when already orthonormal to <1e-13 and uses a
      /// single quadratically convergent Newton-Schulz step when drift is
      /// small (<1e-7), avoiding a full O(n^3) eigensolve on every macro step.
      bool reorthonormalize(helfem::Matrix &U) {
        const Eigen::Index n = U.cols();
        if (n == 0)
          return false;
        const helfem::Matrix S = U.transpose() * U;
        const double err =
            (S - helfem::Matrix::Identity(n, n)).cwiseAbs().maxCoeff();
        if (err < 1e-13)
          return false;
        if (err < 1e-7) {
          helfem::Matrix M = -S;
          M.diagonal().array() += 3.0;
          U = (0.5 * (U * M)).eval();
          return true;
        }
        helfem::Vector evals;
        helfem::Matrix evecs;
        sym_eig(S, evals, evecs);
        const helfem::Vector isq = evals.array().rsqrt();
        U = U * (evecs * isq.asDiagonal() * evecs.transpose());
        return true;
      }


      /// Orthonormal basis of the sum-zero subspace of R^n (Helmert).
      /// Column m has m ones, then -m, then zeros. Orthonormal, so the
      /// parameter metric stays isotropic instead of singling out one
      /// block the way eliminating q_0 would.
      helfem::Matrix helmert(size_t n) {
        if (n < 2)
          return helfem::Matrix::Zero((Eigen::Index)n, 0);
        helfem::Matrix U =
            helfem::Matrix::Zero((Eigen::Index)n, (Eigen::Index)n - 1);
        for (Eigen::Index m = 1; m < (Eigen::Index)n; m++) {
          const double nrm = std::sqrt((double)m * (m + 1));
          for (Eigen::Index i = 0; i < m; i++)
            U(i, m - 1) = 1.0 / nrm;
          U(m, m - 1) = -(double)m / nrm;
        }
        return U;
      }
    } // namespace

    Optimizer::Optimizer(const helfem::Matrix &Sinvh,
                         const std::vector<double> &maxocc,
                         const std::vector<size_t> &blocks_per_particle,
                         FockBuilder fock, ResponseBuilder response)
        : Optimizer(std::vector<helfem::Matrix>(maxocc.size(), Sinvh), maxocc,
                    blocks_per_particle, fock, response) {}

    Optimizer::Optimizer(const std::vector<helfem::Matrix> &Sinvh,
                         const std::vector<double> &maxocc,
                         const std::vector<size_t> &blocks_per_particle,
                         FockBuilder fock, ResponseBuilder response)
        : Sinvh_(Sinvh), maxocc_(maxocc), fock_(fock), response_(response) {
      if (Sinvh_.size() != maxocc_.size()) {
        std::ostringstream oss;
        oss << "Got " << Sinvh_.size() << " orthonormalizers for "
            << maxocc_.size() << " blocks.\n";
        throw std::logic_error(oss.str());
      }
      size_t b = 0;
      for (size_t p = 0; p < blocks_per_particle.size(); p++) {
        std::vector<size_t> blocks;
        for (size_t i = 0; i < blocks_per_particle[p]; i++, b++) {
          blocks.push_back(b);
          particle_.push_back(p);
        }
        pblocks_.push_back(blocks);
      }
      if (b != maxocc_.size()) {
        std::ostringstream oss;
        oss << "Block count mismatch: " << b << " blocks across the particle "
            << "types but " << maxocc_.size() << " maximum occupations.\n";
        throw std::logic_error(oss.str());
      }
    }

    void Optimizer::fill_occupations(size_t b, double q, helfem::Vector &f,
                                     Eigen::Index &k) const {
      const Eigen::Index n = norb(b);
      const double w = maxocc_[b];
      f = helfem::Vector::Zero(n);
      for (Eigen::Index i = 0; i < n; i++)
        f(i) = std::min(std::max(q - (double)i * w, 0.0), w);

      // The active orbital is the first one that is not full to within
      // the tolerance -- found by scanning rather than as floor(q/w),
      // which lands on the orbital BELOW at an exact shell filling as
      // soon as q is a rounded 11.999999999 rather than 12. That
      // off-by-one would make a closed shell look partly open, and would
      // make the aufbau check read the filled orbital's energy instead of
      // the empty one's.
      k = n - 1;
      for (Eigen::Index i = 0; i < n; i++)
        if (f(i) < w - occ_tol) {
          k = i;
          break;
        }
    }

    void Optimizer::set_reference(const std::vector<helfem::Matrix> &orbs,
                                  const std::vector<helfem::Vector> &occs) {
      if (orbs.size() != nblock() || occs.size() != nblock())
        throw std::logic_error(
            "Wrong number of blocks handed to the second-order optimizer.\n");

      U_ = orbs;
      q_.assign(nblock(), 0.0);
      f_.resize(nblock());
      active_.assign(nblock(), 0);
      C_.resize(nblock());

      for (size_t b = 0; b < nblock(); b++) {
        if (orbs[b].rows() != norb(b) || orbs[b].cols() != norb(b)) {
          std::ostringstream oss;
          oss << "Block " << b << " has " << orbs[b].rows() << "x"
              << orbs[b].cols() << " orbitals, expected " << norb(b) << "x"
              << norb(b) << ".\n";
          throw std::logic_error(oss.str());
        }
        // The occupations are read only as a block electron count: which
        // orbital is the fractional one follows from the ordering, which
        // the first-order solver leaves in ascending orbital energy.
        q_[b] = occs[b].sum();
        for (Eigen::Index i = 1; i < occs[b].size(); i++)
          if (occs[b](i) > occs[b](i - 1) + occ_tol) {
            std::ostringstream oss;
            oss << "Block " << b << " has occupation " << occs[b](i)
                << " above orbital " << i - 1 << "'s " << occs[b](i - 1)
                << ". The second-order parametrization fills each block in "
                << "orbital order, so the orbitals must arrive sorted by "
                << "energy.\n";
            throw std::logic_error(oss.str());
          }
        fill_occupations(b, q_[b], f_[b], active_[b]);
        C_[b] = Sinvh_[b] * U_[b];
      }
    }

    void Optimizer::build_layout() {
      pair_i_.assign(nblock(), std::vector<Eigen::Index>());
      pair_j_.assign(nblock(), std::vector<Eigen::Index>());
      koff_.assign(nblock(), 0);
      active_in_layout_.assign(nblock(), 0);
      is_free_block_.assign(nblock(), 0);

      size_t off = 0;
      for (size_t b = 0; b < nblock(); b++) {
        const Eigen::Index n = norb(b);
        koff_[b] = off;
        const Eigen::Index k = active_[b];
        // A rotation changes the density only if the two orbitals differ
        // in occupation, so the non-redundant set is exactly the pairs
        // with f_i != f_j. Under aufbau filling that is: both below k
        // means both full; both above k means both empty; and -- the case
        // that is easy to miss -- if orbital k itself carries nothing,
        // which is what a block sitting at an exact shell filling or an
        // empty block looks like, then (k, j > k) is empty-against-empty
        // too.
        //
        // Missing that last one made every empty block contribute Nrad-1
        // parameters that were all exactly redundant: zero gradient, zero
        // Hessian. They cost more than their arithmetic. They inflate the
        // parameter count, they seed the Davidson subspace with null
        // directions, and they make the trust-region norm count distances
        // along coordinates that do not move the energy at all.
        const bool active_occupied = (f_[b](k) > occ_tol);
        for (Eigen::Index i = 0; i < n; i++)
          for (Eigen::Index j = i + 1; j < n; j++) {
            if (i < k && j < k)
              continue;
            if (i > k && j > k)
              continue;
            if (i == k && !active_occupied)
              continue;
            pair_i_[b].push_back(i);
            pair_j_[b].push_back(j);
            if (i == k)
              active_in_layout_[b] = 1;
          }
        if (active_occupied && k < n)
          active_in_layout_[b] = 1;
        off += pair_i_[b].size();
      }
      qoff_ = off;

      // Free occupation coordinates: the blocks whose fractionally
      // occupied orbital really is fractional. A block at an exact shell
      // filling sits on the kink where one orbital has just filled and
      // the next has not started, and an empty block sits on q = 0; in
      // neither case is the filling a smooth coordinate, and in neither
      // case should a local second-order step be the thing that decides
      // to open a closed shell. That decision is made by the KKT check
      // in run(), from the orbital energies.
      sumzero_.assign(pblocks_.size(), helfem::Matrix());
      free_.assign(pblocks_.size(), std::vector<size_t>());
      for (size_t p = 0; p < pblocks_.size(); p++) {
        for (size_t b : pblocks_[p]) {
          // The active orbital is never full by construction, so a block
          // is free exactly when that orbital carries something -- and
          // fractional occupations were asked for at all.
          if (fractional_ && f_[b](active_[b]) > occ_tol) {
            free_[p].push_back(b);
            is_free_block_[b] = 1;
            active_in_layout_[b] = 1;
          }
        }
        sumzero_[p] = helmert(free_[p].size());
        off += (size_t)sumzero_[p].cols();
      }
      nparam_ = off;

      entry_active_ = active_;
      pattern_changed_ = false;
    }

    bool Optimizer::pattern_stale() const {
      // Only the free blocks can move: the others have no parameter to
      // move them. A free block leaves the pattern when its fractional
      // orbital fills or empties, at which point the pair list built
      // around that orbital, and the sum-zero basis built around the set
      // of free blocks, both describe a different problem.
      // The active index is checked for EVERY block, not just the free
      // ones: a frozen block moving would mean something changed an
      // occupation that has no parameter, and that is worth catching
      // rather than trusting it cannot happen.
      for (size_t b = 0; b < nblock(); b++)
        if (active_[b] != entry_active_[b])
          return true;
      for (size_t p = 0; p < pblocks_.size(); p++)
        for (size_t b : free_[p])
          if (f_[b](active_[b]) <= occ_tol ||
              f_[b](active_[b]) >= maxocc_[b] - occ_tol)
            return true;
      return false;
    }

    void Optimizer::report_conditioning(int verbosity) const {
      if (verbosity < 1 || nparam_ == 0)
        return;

      // The orbital part of the uncoupled diagonal. Its spread IS the
      // conditioning of the model: a rotation whose (f_i-f_j)(F_jj-F_ii)
      // is tiny is a direction the quadratic model barely sees.
      helfem::Vector d(hdiag_.head((Eigen::Index)qoff_).cwiseAbs());
      if (qoff_ > 0) {
        std::vector<double> s(d.data(), d.data() + d.size());
        std::sort(s.begin(), s.end());
        const double top = s.back();
        size_t below3 = 0, below6 = 0;
        for (double v : s) {
          if (v < 1e-3 * top) below3++;
          if (v < 1e-6 * top) below6++;
        }
        printf("  orbital Hessian diagonal: %.3e to %.3e, median %.3e\n",
               s.front(), top, s[s.size() / 2]);
        printf("  %i of %i rotations below 1e-3 of the largest, %i below "
               "1e-6: those are the directions the model cannot resolve\n",
               (int)below3, (int)qoff_, (int)below6);
      }

      if (exact_val_.size())
        printf("  exactly built subspace: %i parameters, eigenvalues %.3e to "
               "%.3e\n",
               (int)exact_val_.size(), exact_val_.minCoeff(),
               exact_val_.maxCoeff());

      // How much room each free filling has before it hits a shell edge.
      // That headroom is the radius within which the energy is smooth in
      // this coordinate: past it the gradient jumps from one orbital
      // energy to the next, and a step that crosses it is being scored by
      // a quadratic model of a function that has a corner in the way.
      for (size_t p = 0; p < pblocks_.size(); p++)
        for (size_t b : free_[p]) {
          const double fk = f_[b](active_[b]);
          printf("  block %i filling: orbital %i holds %.6f of %.1f, so the "
                 "smooth range runs %.6f down and %.6f up\n",
                 (int)b, (int)active_[b], fk, maxocc_[b], fk, maxocc_[b] - fk);
        }
      fflush(stdout);
    }

    bool Optimizer::release_kkt_violation(int verbosity) {
      // The KKT conditions of  min E(n)  s.t.  0 <= n_i <= w,  sum n_i = N
      // are, with eps_i = dE/dn_i by Janak's theorem,
      //
      //     0 < n_i < w   =>   eps_i == eps_F
      //         n_i = w   =>   eps_i <= eps_F
      //         n_i = 0   =>   eps_i >= eps_F
      //
      // A block frozen at an integer occupation satisfies the second or
      // third of those only by luck. When it does not, the point is a
      // stationary point of the RESTRICTED problem -- the one with that
      // block pinned -- and not of the problem being solved, which is why
      // the gradient can be tiny there and the energy still wrong.
      //
      // The fix is not to report it. Multiplier signs say which way charge
      // wants to move, so move a little that way: the block then has a
      // fractional occupation, becomes a free coordinate when the layout is
      // rebuilt, and the optimizer can carry the rest.
      const double nudge = 1e-3;

      for (size_t p = 0; p < pblocks_.size(); p++) {
        if (free_[p].empty()) {
          // All integer: open the two blocks between which the aufbau is
          // violated, if any.
          size_t btop, bnext;
          double emax, emin;
          if (!integer_aufbau_violation(p, btop, bnext, emax, emin))
            continue;
          if (verbosity >= 1) {
            printf("\nBlock %i is held full up to an orbital at % .6f, above "
                   "the empty orbital of block %i at % .6f:\n         the "
                   "integer occupations are not aufbau. Moving charge between "
                   "them.\n",
                   (int)btop, emax, (int)bnext, emin);
            fflush(stdout);
          }
          q_[btop] -= nudge;
          q_[bnext] += nudge;
          return true;
        }
        const double efermi = fermi_level(p);

        for (size_t b : pblocks_[p]) {
          if (std::find(free_[p].begin(), free_[p].end(), b) != free_[p].end())
            continue;
          double etop, enext;
          frozen_edges(b, etop, enext);

          // Frozen full, but its topmost filled orbital sits above the
          // Fermi level: it should give charge up.
          if (etop > efermi + 1e-8) {
            size_t to = free_[p][0];
            for (size_t c : free_[p])
              if (F_[c](active_[c], active_[c]) < F_[to](active_[to], active_[to]))
                to = c;
            if (verbosity >= 1) {
              printf("\nBlock %i is pinned full at % .6f, above the Fermi level "
                     "% .6f, so the solution\n         satisfies the "
                     "stationarity of a restricted problem and not the KKT "
                     "conditions of this one.\n         Releasing it towards "
                     "block %i.\n",
                     (int)b, etop, efermi, (int)to);
              fflush(stdout);
            }
            q_[b] -= nudge;
            q_[to] += nudge;
            return true;
          }

          // Frozen empty (or at a shell edge), but the orbital that would
          // fill next sits below the Fermi level: it should take charge on.
          if (enext < efermi - 1e-8) {
            size_t from = free_[p][0];
            for (size_t c : free_[p])
              if (F_[c](active_[c], active_[c]) > F_[from](active_[from], active_[from]))
                from = c;
            if (q_[from] <= nudge)
              continue;
            if (verbosity >= 1) {
              printf("\nBlock %i is pinned with its next orbital at % .6f, below "
                     "the Fermi level % .6f,\n         which violates the KKT "
                     "conditions. Releasing it from block %i.\n",
                     (int)b, enext, efermi, (int)from);
              fflush(stdout);
            }
            q_[b] += nudge;
            q_[from] -= nudge;
            return true;
          }
        }
      }
      return false;
    }

    bool Optimizer::aufbau_integer(int verbosity) {
      // Whole electrons, in energy order across the blocks of each
      // particle type. The energies are those of each block's Fock matrix
      // diagonalized as a whole: at a converged point that mixes only full
      // with full and empty with empty, and anywhere else it is the
      // Roothaan step that defines an integer pattern to start from. The
      // rotation is kept only if the pattern changes, since otherwise it
      // would move the density under an energy that no longer matches.
      std::vector<helfem::Matrix> W(nblock());
      std::vector<helfem::Vector> eps(nblock());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nblock(); b++)
        sym_eig(F_[b], eps[b], W[b]);

      std::vector<double> q(nblock(), 0.0);
      for (size_t p = 0; p < pblocks_.size(); p++) {
        double left = 0.0;
        std::vector<std::pair<double, size_t>> orbs;
        for (size_t b : pblocks_[p]) {
          left += q_[b];
          for (Eigen::Index i = 0; i < eps[b].size(); i++)
            orbs.emplace_back(eps[b](i), b);
        }
        std::stable_sort(orbs.begin(), orbs.end(),
                         [](const std::pair<double, size_t> &a,
                            const std::pair<double, size_t> &c) { return a.first < c.first; });
        // Whole electrons, not whole orbitals: the last orbital to fill may
        // take fewer than it holds, since one orbital can stand for a
        // whole shell. The count left is an integer throughout.
        left = std::round(left);
        for (const auto &o : orbs) {
          if (left <= 0.0)
            break;
          const double n = std::min(maxocc_[o.second], left);
          q[o.second] += n;
          left -= n;
        }
      }

      bool changed = false;
      for (size_t b = 0; b < nblock(); b++)
        changed = changed || std::abs(q[b] - q_[b]) > occ_tol;
      if (!changed)
        return false;

      if (verbosity >= 1) {
        printf("\nThe occupations are not aufbau. Re-occupying in energy "
               "order:\n");
        for (size_t b = 0; b < nblock(); b++)
          if (std::abs(q[b] - q_[b]) > occ_tol)
            printf("  block %i: %.6f -> %.6f electrons\n", (int)b, q_[b], q[b]);
        fflush(stdout);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nblock(); b++)
        U_[b] = U_[b] * W[b];
      q_ = q;
      return true;
    }

    double Optimizer::fermi_level(size_t p) const {
      double efermi = -std::numeric_limits<double>::infinity();
      for (size_t b : free_[p])
        efermi = std::max(efermi, F_[b](active_[b], active_[b]));
      return efermi;
    }

    void Optimizer::check_aufbau(int verbosity) const {
      // The blocks held frozen are frozen because their topmost orbital
      // is exactly full or exactly empty. That is only the right answer
      // if the orbital that would fill next lies above the Fermi level;
      // otherwise the solution is stationary but not aufbau, and the
      // occupation pattern handed over was wrong.
      //
      // A block frozen at an integer occupation can be wrong in two ways,
      // and by Janak's theorem dE/dn_i = eps_i both are read off the same
      // orbital energies -- the canonical ones, see canonicalize(). It may
      // want to RECEIVE charge, if the orbital that would fill next lies
      // below the Fermi level. Or it may want to GIVE UP charge, if its
      // topmost filled orbital lies above it -- which is the more
      // dangerous of the two, because the solve then converges tidily to
      // the pure-state solution and reports a perfectly small gradient.
      // Measured on Fe handed over at 20 first-order iterations: 4s full
      // at -0.163 against 3d at -0.248, converged to 2.2e-9, and 0.032 Eh
      // above the ensemble minimum with nothing in the output to say so.
      if (verbosity < 1)
        return;
      for (size_t p = 0; p < pblocks_.size(); p++) {
        if (free_[p].empty()) {
          size_t btop, bnext;
          double emax, emin;
          if (integer_aufbau_violation(p, btop, bnext, emax, emin)) {
            printf("%s: block %i is held full up to an orbital at % .6f, "
                   "above the empty orbital of block %i at % .6f.\n"
                   "         The integer occupations are not aufbau%s.\n",
                   fixed_ ? "Note" : "WARNING", (int)btop, emax, (int)bnext,
                   emin, fixed_ ? ", as the fixed occupations prescribe" : "");
            fflush(stdout);
          }
          continue;
        }
        const double efermi = fermi_level(p);
        for (size_t b : pblocks_[p]) {
          if (std::find(free_[p].begin(), free_[p].end(), b) != free_[p].end())
            continue;
          double etop, enext;
          frozen_edges(b, etop, enext);
          if (enext < efermi - 1e-8)
            printf("WARNING: block %i is held at an integer occupation, but its "
                   "next orbital lies at % .6f, below the Fermi level % .6f.\n"
                   "         The occupation pattern is not aufbau-stable.\n",
                   (int)b, enext, efermi);
          if (etop > efermi + 1e-8)
            printf("WARNING: block %i is held full up to an orbital at % .6f, "
                   "above the Fermi level % .6f.\n"
                   "         Moving charge out of it would lower the energy, "
                   "so this is a pure-state solution and not the ensemble "
                   "one.\n",
                   (int)b, etop, efermi);
          fflush(stdout);
        }
      }
    }

    bool Optimizer::truncate_at_kinks(std::vector<double> &q) const {
      // E(q) has a kink wherever a free block's fractional orbital fills or
      // empties: the gradient jumps from eps_k to eps_{k+1}, and the
      // quadratic model does not hold across it. A step that crosses one
      // from a poor starting point overshoots the shell closing, leaves a
      // sliver of charge (~1e-4) in the next orbital, and the next step
      // drains it and overshoots back -- each crossing a pattern change,
      // without end. So the occupation part of the step stops at the first
      // kink: scaled as a whole, which keeps the electron count, with the
      // block that reaches it put exactly on it. q >= 0 is the lower kink
      // of the first orbital, so this is also what keeps the fillings
      // feasible. Only the free fillings move; the frozen ones have no
      // parameter, and no charge can leak into them.
      bool kink = false;
      for (size_t p = 0; p < pblocks_.size(); p++) {
        double t = 1.0, qkink = 0.0;
        size_t bkink = 0;
        for (size_t b : free_[p]) {
          const double lo = (double)active_[b] * maxocc_[b];
          const double hi = lo + maxocc_[b];
          const double d = q[b] - q_[b];
          const double bound = (d < 0.0) ? lo : hi;
          if ((d < 0.0 && q[b] < lo) || (d > 0.0 && q[b] > hi)) {
            const double tb = (bound - q_[b]) / d;
            if (tb < t) {
              t = tb;
              bkink = b;
              qkink = bound;
            }
          }
        }
        if (t < 1.0) {
          for (size_t b : free_[p])
            q[b] = q_[b] + t * (q[b] - q_[b]);
          q[bkink] = qkink;
          kink = true;
        }
      }
      return kink;
    }

    void Optimizer::decode(const double *x, std::vector<helfem::Matrix> &kappa,
                           std::vector<double> &dq) const {
      kappa.resize(nblock());
      for (size_t b = 0; b < nblock(); b++)
        kappa[b] = helfem::Matrix::Zero(norb(b), norb(b));
      for (size_t b = 0; b < nblock(); b++)
        for (size_t p = 0; p < pair_i_[b].size(); p++) {
          const double v = x[koff_[b] + p];
          kappa[b](pair_i_[b][p], pair_j_[b][p]) = v;
          kappa[b](pair_j_[b][p], pair_i_[b][p]) = -v;
        }

      dq.assign(nblock(), 0.0);
      size_t off = qoff_;
      for (size_t p = 0; p < pblocks_.size(); p++) {
        const Eigen::Index ny = sumzero_[p].cols();
        if (ny <= 0)
          continue;
        Eigen::Map<const helfem::Vector> y(x + off, ny);
        const helfem::Vector d = sumzero_[p] * y;
        for (size_t i = 0; i < free_[p].size(); i++)
          dq[free_[p][i]] = d((Eigen::Index)i);
        off += (size_t)ny;
      }
    }

    bool Optimizer::displace(const std::vector<helfem::Matrix> &kappa,
                             const std::vector<double> &dq,
                             std::vector<helfem::Matrix> &U,
                             std::vector<double> &q) const {
      const size_t nb = nblock();
      U.resize(nb);
      q.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nb; b++) {
        U[b] = apply_kappa(U_[b], kappa[b], active_[b] + 1);
        q[b] = q_[b] + dq[b];
      }
      return truncate_at_kinks(q);
    }

    void Optimizer::densities(const std::vector<helfem::Matrix> &U,
                              const std::vector<double> &q,
                              helfem::Cube &P) const {
      const size_t nb = nblock();
      P.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nb; b++) {
        if (q[b] <= 0.0 || norb(b) == 0) {
          P[b] = helfem::Matrix::Zero(nfem(b), nfem(b));
          continue;
        }
        helfem::Vector f;
        Eigen::Index k;
        fill_occupations(b, q[b], f, k);
        // Only orbitals up to the fractionally occupied one carry any
        // density, so the density build is O(Nfem^2 * nocc), not O(N^3).
        const Eigen::Index nocc = (f(k) > 0.0) ? (k + 1) : k;
        if (nocc <= 0) {
          P[b] = helfem::Matrix::Zero(nfem(b), nfem(b));
          continue;
        }
        const helfem::Matrix Cocc = Sinvh_[b] * U[b].leftCols(nocc);
        P[b] = Cocc * f.head(nocc).asDiagonal() * Cocc.transpose();
      }
    }

    void Optimizer::gradient(double *g) const {
      for (size_t b = 0; b < nblock(); b++) {
        const helfem::Matrix &F = F_[b];
        const helfem::Vector &f = f_[b];
        for (size_t p = 0; p < pair_i_[b].size(); p++) {
          const Eigen::Index i = pair_i_[b][p], j = pair_j_[b][p];
          g[koff_[b] + p] = 2.0 * F(i, j) * (f(j) - f(i));
        }
      }

      // dE/dq_b is the Fock expectation value of the orbital whose
      // occupation the filling coordinate moves.
      size_t off = qoff_;
      for (size_t p = 0; p < pblocks_.size(); p++) {
        const Eigen::Index ny = sumzero_[p].cols();
        if (ny <= 0)
          continue;
        helfem::Vector gq((Eigen::Index)free_[p].size());
        for (size_t i = 0; i < free_[p].size(); i++) {
          const size_t b = free_[p][i];
          gq((Eigen::Index)i) = F_[b](active_[b], active_[b]);
        }
        const helfem::Vector gy = sumzero_[p].transpose() * gq;
        for (Eigen::Index i = 0; i < ny; i++)
          g[off + (size_t)i] = gy(i);
        off += (size_t)ny;
      }
    }

    helfem::Matrix Optimizer::occupation_hessian(
        const std::vector<size_t> &blocks) const {
      // The exact second derivative of the energy with respect to the
      // requested block fillings. Since the density is linear in the
      // occupations at fixed orbitals, there is no d^2P/dq^2 term and the
      // whole thing is the kernel sandwiched between the active orbital
      // densities:
      //     H(i,j) = <k_{b_i} k_{b_i} | W | k_{b_j} k_{b_j}>,  W = J + f_xc.
      // Only the requested (free) blocks are probed, and non-target slices
      // are left empty (0x0) to avoid allocating O(nb^2) zero matrices.
      const size_t nb = nblock();
      const size_t nprobe = blocks.size();
      if (nprobe == 0)
        return helfem::Matrix(0, 0);

      helfem::Cube P_tmp;
      const helfem::Cube &Pref = (P_.size() == nb) ? P_ : (densities(U_, q_, P_tmp), P_tmp);

      std::vector<helfem::Cube> probe(nprobe), resp;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (size_t ic = 0; ic < nprobe; ic++) {
        const size_t c = blocks[ic];
        probe[ic].resize(nb);
        const helfem::Vector ck = C_[c].col(active_[c]);
        probe[ic][c] = ck * ck.transpose();
      }
      response_(Pref, probe, resp);
      stats_.n_response++;

      helfem::Matrix H((Eigen::Index)nprobe, (Eigen::Index)nprobe);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (size_t ic = 0; ic < nprobe; ic++) {
        const helfem::Cube &rc = resp[ic];
        const bool full = (rc.size() == nb);
        for (size_t ib = 0; ib < nprobe; ib++) {
          const size_t b = blocks[ib];
          const helfem::Matrix &dFb = full ? rc[b] : rc[particle_[b]];
          const helfem::Vector cb = C_[b].col(active_[b]);
          H((Eigen::Index)ib, (Eigen::Index)ic) = cb.dot(dFb * cb);
        }
      }
      return 0.5 * (H + H.transpose());
    }

    void Optimizer::hessian(const std::vector<helfem::Vector> &X,
                            std::vector<helfem::Vector> &HX) const {
      const size_t nt = X.size();
      const size_t nb = nblock();
      HX.assign(nt, helfem::Vector::Zero((Eigen::Index)nparam_));
      if (nt == 0)
        return;

      helfem::Cube P_tmp;
      const helfem::Cube &Pref = (P_.size() == nb) ? P_ : (densities(U_, q_, P_tmp), P_tmp);

      // First-order density change of each trial vector,
      //     D = [kappa, diag f] + diag(df),
      // pushed to the FEM basis for the response builder.
      // Because kappa and f are supported only on the occupied/active
      // orbitals 0..m-1, D has rank at most 2m and C * D * C^T costs
      // O(nfem^2 * m) rather than O(nfem^3).
      std::vector<std::vector<helfem::Matrix>> kap(nt);
      std::vector<std::vector<double>> dq(nt);
      std::vector<helfem::Cube> dP(nt);
      for (size_t t = 0; t < nt; t++) {
        decode(X[t].data(), kap[t], dq[t]);
        dP[t].resize(nb);
      }

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic)
#endif
      for (size_t t = 0; t < nt; t++) {
        for (size_t b = 0; b < nb; b++) {
          const Eigen::Index n = norb(b);
          const Eigen::Index k = active_[b];
          const Eigen::Index m =
              std::min(n, active_in_layout_[b] ? (k + 1) : k);
          if (m == 0) {
            // Leave empty (0x0); all response builders skip empty slices.
            continue;
          }
          if (2 * m < n) {
            const Eigen::Index nv = n - m;
            const auto f_o = f_[b].head(m);
            const auto K_oo = kap[t][b].topLeftCorner(m, m);
            const auto K_ov = kap[t][b].topRightCorner(m, nv);
            helfem::Matrix Db_oo =
                K_oo * f_o.asDiagonal() - f_o.asDiagonal() * K_oo;
            if (k < m)
              Db_oo(k, k) += dq[t][b];
            const helfem::Matrix Db_ov = -(f_o.asDiagonal() * K_ov);
            const auto C_o = C_[b].leftCols(m);
            const auto C_v = C_[b].rightCols(nv);
            const helfem::Matrix Xm = C_v * Db_ov.transpose(); // nfem x m
            const helfem::Matrix Ym = C_o * Db_oo;             // nfem x m
            dP[t][b].noalias() = (Ym + Xm) * C_o.transpose();
            dP[t][b].noalias() += C_o * Xm.transpose();
          } else {
            helfem::Matrix Db = kap[t][b] * f_[b].asDiagonal();
            Db -= f_[b].asDiagonal() * kap[t][b];
            if (k < n)
              Db(k, k) += dq[t][b];
            dP[t][b] = C_[b] * Db * C_[b].transpose();
          }
        }
      }

      std::vector<helfem::Cube> dF;
      response_(Pref, dP, dF);
      stats_.n_response++;
      stats_.n_hessian += nt;

      for (size_t t = 0; t < nt; t++) {
        std::vector<double> hq(nb, 0.0);
        const bool full_dF = (dF[t].size() == nb);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for (size_t b = 0; b < nb; b++) {
          const Eigen::Index n = norb(b);
          const Eigen::Index k = active_[b];
          const Eigen::Index m =
              std::min(n, active_in_layout_[b] ? (k + 1) : k);
          if (m == 0)
            continue;

          const helfem::Matrix &F = F_[b];
          const helfem::Vector &f = f_[b];
          const helfem::Matrix &kb = kap[t][b];
          const helfem::Matrix &dFb =
              full_dF ? dF[t][b] : dF[t][particle_[b]];
          const double dfk = dq[t][b];

          if (2 * m < n) {
            if (!pair_i_[b].empty() && pair_i_[b].back() >= m)
              throw std::logic_error(
                  "Optimizer::hessian: pair row index exceeds active block size");
            const Eigen::Index nv = n - m;
            const auto f_o = f.head(m);
            const auto C_o = C_[b].leftCols(m);
            // Response Fock matrix top m rows in the MO basis: C_o^T * dFb * C
            const helfem::Matrix dF_Co = dFb * C_o; // nfem x m
            const helfem::Matrix dFmo_top = dF_Co.transpose() * C_[b]; // m x n

            // Uncoupled part: only the top m rows of S and A are needed, and
            // K_ov_f * F_bot = -diag(f_o) * (K_ov * F_bot), so a single
            // O(n^2 * m) GEMM serves both S and (K * F).
            const auto K_oo = kb.topLeftCorner(m, m);
            const auto K_ov = kb.topRightCorner(m, nv);
            const helfem::Matrix K_oo_f =
                K_oo * f_o.asDiagonal() - f_o.asDiagonal() * K_oo;
            const helfem::Matrix K_ov_f = -(f_o.asDiagonal() * K_ov);
            const auto F_oo = F.topLeftCorner(m, m);
            const auto F_ov = F.topRightCorner(m, nv);
            const auto F_top = F.topRows(m);
            const auto F_bot = F.bottomRows(nv);

            const helfem::Matrix KovFbot = K_ov * F_bot; // m x n

            helfem::Matrix FK_top(m, n);
            FK_top.leftCols(m).noalias() = F_oo * K_oo - F_ov * K_ov.transpose();
            FK_top.rightCols(nv).noalias() = F_oo * K_ov;
            const helfem::Matrix S_top = FK_top - (K_oo * F_top + KovFbot);

            helfem::Matrix FKK_top(m, n);
            FKK_top.leftCols(m).noalias() =
                F_oo * K_oo_f + F_ov * K_ov_f.transpose();
            FKK_top.rightCols(nv).noalias() = F_oo * K_ov_f;
            const helfem::Matrix KKF_top =
                K_oo_f * F_top - (f_o.asDiagonal() * KovFbot);

            helfem::Matrix A_top = FKK_top - KKF_top - (f_o.asDiagonal() * S_top);
            A_top.leftCols(m) += S_top.leftCols(m) * f_o.asDiagonal();

            for (size_t p = 0; p < pair_i_[b].size(); p++) {
              const Eigen::Index i = pair_i_[b][p], j = pair_j_[b][p];
              assert(i < m);
              const double ddf = (j == k ? dfk : 0.0) - (i == k ? dfk : 0.0);
              HX[t][(Eigen::Index)(koff_[b] + p)] =
                  A_top(i, j) + 2.0 * F(i, j) * ddf +
                  2.0 * dFmo_top(i, j) * (f(j) - f(i));
            }
            if (is_free_block_[b]) {
              assert(k < m);
              hq[b] = S_top(k, k) + dFmo_top(k, k);
            }
          } else {
            // Response Fock matrix back in the MO basis
            const helfem::Matrix dFmo = C_[b].transpose() * dFb * C_[b];

            // Uncoupled part: the second-order term of exp(kappa) acting on
            // the reference density, d/dkappa of Tr(F [kappa,[kappa,diag f]])/2.
            const helfem::Matrix K = kb * f.asDiagonal() - f.asDiagonal() * kb;
            const helfem::Matrix S = F * kb - kb * F;
            const helfem::Matrix A =
                (F * K - K * F) + (S * f.asDiagonal() - f.asDiagonal() * S);

            for (size_t p = 0; p < pair_i_[b].size(); p++) {
              const Eigen::Index i = pair_i_[b][p], j = pair_j_[b][p];
              // df is nonzero only at the active orbital
              const double ddf = (j == k ? dfk : 0.0) - (i == k ? dfk : 0.0);
              HX[t][(Eigen::Index)(koff_[b] + p)] =
                  A(i, j) + 2.0 * F(i, j) * ddf +
                  2.0 * dFmo(i, j) * (f(j) - f(i));
            }
            // Occupation direction: the mixed kappa-occupation term plus
            // the kernel coupling.
            if (k < n)
              hq[b] = S(k, k) + dFmo(k, k);
          }
        }

        size_t off = qoff_;
        for (size_t p = 0; p < pblocks_.size(); p++) {
          const Eigen::Index ny = sumzero_[p].cols();
          if (ny <= 0)
            continue;
          helfem::Vector v((Eigen::Index)free_[p].size());
          for (size_t i = 0; i < free_[p].size(); i++)
            v((Eigen::Index)i) = hq[free_[p][i]];
          const helfem::Vector hy = sumzero_[p].transpose() * v;
          for (Eigen::Index i = 0; i < ny; i++)
            HX[t][(Eigen::Index)(off + (size_t)i)] = hy(i);
          off += (size_t)ny;
        }
      }
    }

    void Optimizer::build_exact_subspace(
        const helfem::Matrix &Hqq_free,
        const std::vector<size_t> &free_blocks) {
      // Every occupation parameter, and only those. Their uncoupled
      // diagonal is exactly zero, so the diagonal preconditioner has
      // nothing whatever to say about the directions that matter most.
      // Because the occupation-occupation Hessian is exact and already
      // built in Hqq_free (including any cross-spin coupling), projecting
      // Hqq_free onto the sum-zero Helmert basis Z gives the exact
      // subspace Hessian Hs = Z^T * Hqq_free * Z directly with zero extra
      // hessian() or response_() calls.
      exact_idx_.clear();
      for (size_t i = qoff_; i < nparam_; i++)
        exact_idx_.push_back(i);

      const Eigen::Index ns = (Eigen::Index)exact_idx_.size();
      if (ns == 0) {
        exact_vec_ = helfem::Matrix();
        exact_val_ = helfem::Vector();
        return;
      }

      const Eigen::Index nf = (Eigen::Index)free_blocks.size();
      helfem::Matrix Z = helfem::Matrix::Zero(nf, ns);
      Eigen::Index row = 0, col = 0;
      for (size_t p = 0; p < pblocks_.size(); p++) {
        const Eigen::Index ny = sumzero_[p].cols();
        if (ny <= 0)
          continue;
        const Eigen::Index np = (Eigen::Index)free_[p].size();
        Z.block(row, col, np, ny) = sumzero_[p];
        row += np;
        col += ny;
      }

      helfem::Matrix Hs = Z.transpose() * Hqq_free * Z;
      Hs = 0.5 * (Hs + Hs.transpose());
      for (Eigen::Index i = 0; i < ns; i++)
        hdiag_((Eigen::Index)qoff_ + i) = Hs(i, i);

      sym_eig(Hs, exact_val_, exact_vec_);
    }

    void Optimizer::precondition(const double *r, double mu,
                                 double *out) const {
      // Diagonal everywhere except the exactly built subspace, where the
      // shifted block is inverted in its own eigenbasis.
      //
      // OpenTrustRegion drives one callback from two places with two
      // different contracts, distinguished only by the shift it passes.
      // At mu = 0 it is standing in for abs_diag_precond, which is
      // explicitly a POSITIVE-DEFINITE preconditioner: the truncated
      // conjugate gradient path takes sqrt(x . M x) with it, so a
      // negative eigenvalue there produces a NaN step length and the
      // solve dies on its first macroiteration. At a nonzero shift it is
      // standing in for level_shifted_diag_precond, which wants the
      // signed inverse of H - mu. Hence the absolute value below,
      // matching what those two routines do elementwise.
      const bool absolute = (mu == 0.0);
      auto invert = [&](double d) {
        if (absolute)
          return 1.0 / std::max(std::abs(d), precond_floor);
        if (std::abs(d) < precond_floor)
          d = (d < 0.0) ? -precond_floor : precond_floor;
        return 1.0 / d;
      };

      for (size_t i = 0; i < nparam_; i++)
        out[i] = r[i] * invert(hdiag_((Eigen::Index)i) - mu);

      const Eigen::Index ns = (Eigen::Index)exact_idx_.size();
      if (ns == 0)
        return;

      helfem::Vector rs(ns);
      for (Eigen::Index i = 0; i < ns; i++)
        rs(i) = r[exact_idx_[(size_t)i]];
      helfem::Vector ys = exact_vec_.transpose() * rs;
      for (Eigen::Index i = 0; i < ns; i++)
        ys(i) *= invert(exact_val_(i) - mu);
      rs = exact_vec_ * ys;
      for (Eigen::Index i = 0; i < ns; i++)
        out[exact_idx_[(size_t)i]] = rs(i);
    }

    void Optimizer::evaluate_reference() {
      const size_t nb = nblock();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nb; b++) {
        reorthonormalize(U_[b]);
        fill_occupations(b, q_[b], f_[b], active_[b]);
        C_[b] = Sinvh_[b] * U_[b];
      }
      helfem::Cube F;
      densities(U_, q_, P_);
      energy_ = fock_(P_, F);
      F_.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nb; b++)
        F_[b] = C_[b].transpose() * F[b] * C_[b];
    }

    void Optimizer::canonicalize() {
      // Rotations among the full orbitals of a block, or among its empty
      // ones, do not change the density, so they are not parameters and
      // the optimizer leaves those orbitals however they come out --
      // mixed. A diagonal element of F in mixed orbitals can then lie far
      // inside their spectrum, and that is exactly what the KKT check and
      // the aufbau report read: from the bare guess, Fe2 (in ERKALE's port)
      // stopped 13 mEh above the minimum with an empty sigma orbital 22 mEh
      // below the Fermi level, unseen. Diagonalizing F within each set
      // leaves the density and the energy alone, puts the true edges of
      // the spectrum on the diagonal, and makes the fill order the energy
      // order, so that a block filling past its fractional orbital
      // continues into its lowest empty one, and empties from its highest
      // full one. The full orbitals are 0..k-1 and the empty ones follow,
      // so both sets are contiguous and stay in place.
      const size_t nb = nblock();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t b = 0; b < nb; b++) {
        const Eigen::Index n = norb(b);
        Eigen::Index nfull = 0, first_empty = n;
        while (nfull < n && f_[b](nfull) >= maxocc_[b] - occ_tol)
          nfull++;
        for (Eigen::Index i = nfull; i < n; i++)
          if (f_[b](i) <= occ_tol) {
            first_empty = i;
            break;
          }
        helfem::Matrix W = helfem::Matrix::Identity(n, n);
        for (const auto &range : {std::make_pair((Eigen::Index)0, nfull),
                                  std::make_pair(first_empty, n)}) {
          const Eigen::Index m = range.second - range.first;
          if (m < 2)
            continue;
          helfem::Vector evals;
          helfem::Matrix evecs;
          sym_eig(F_[b].block(range.first, range.first, m, m), evals, evecs);
          W.block(range.first, range.first, m, m) = evecs;
        }
        U_[b] = U_[b] * W;
        C_[b] = Sinvh_[b] * U_[b];
        F_[b] = W.transpose() * F_[b] * W;
      }
    }

    void Optimizer::frozen_edges(size_t b, double &etop, double &enext) const {
      // active_ is the first orbital that is not full. In a frozen block
      // of a fractional run it is empty, unless the block is full to the
      // last orbital; with integer occupations it may also be partly
      // filled -- one electron in a five-fold d orbital -- and is then
      // both the highest occupied orbital and the lowest one not full.
      const Eigen::Index k = active_[b];
      const double inf = std::numeric_limits<double>::infinity();
      if (f_[b](k) > occ_tol)
        etop = F_[b](k, k);
      else
        etop = (k > 0) ? F_[b](k - 1, k - 1) : -inf;
      enext = (f_[b](k) < maxocc_[b] - occ_tol) ? F_[b](k, k) : inf;
    }

    bool Optimizer::integer_aufbau_violation(size_t p, size_t &btop,
                                             size_t &bnext, double &emax,
                                             double &emin) const {
      // With no free block there is no Fermi level to compare against, but
      // the integer occupations can still be wrong: a full orbital in one
      // block above an empty one in another. Fe2 passes through exactly
      // that (delta full above an empty sigma) on its way to the minimum.
      emax = -std::numeric_limits<double>::infinity();
      emin = std::numeric_limits<double>::infinity();
      btop = bnext = 0;
      for (size_t b : pblocks_[p]) {
        double etop, enext;
        frozen_edges(b, etop, enext);
        if (etop > emax) {
          emax = etop;
          btop = b;
        }
        if (enext < emin) {
          emin = enext;
          bnext = b;
        }
      }
      return btop != bnext && emax > emin + 1e-8;
    }

    void Optimizer::adopt(const std::vector<helfem::Matrix> &U,
                          const std::vector<double> &q, double *grad,
                          double *h_diag,
                          const helfem::Cube *precomputed_P,
                          const helfem::Cube *precomputed_F,
                          double precomputed_energy) {
      const size_t nb = nblock();
      U_ = U;
      q_ = q;
      cached_obj_valid_ = false;

      if (precomputed_P && precomputed_F) {
        int any_reorth = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(|:any_reorth) schedule(dynamic)
#endif
        for (size_t b = 0; b < nb; b++) {
          if (reorthonormalize(U_[b]))
            any_reorth = 1;
          fill_occupations(b, q_[b], f_[b], active_[b]);
          C_[b] = Sinvh_[b] * U_[b];
        }
        if (any_reorth) {
          // Orbitals shifted during reorthonormalization, so rebuild P and F.
          helfem::Cube F;
          densities(U_, q_, P_);
          energy_ = fock_(P_, F);
          F_.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
          for (size_t b = 0; b < nb; b++)
            F_[b] = C_[b].transpose() * F[b] * C_[b];
        } else {
          P_ = *precomputed_P;
          energy_ = precomputed_energy;
          F_.resize(nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
          for (size_t b = 0; b < nb; b++)
            F_[b] = C_[b].transpose() * (*precomputed_F)[b] * C_[b];
        }
      } else {
        evaluate_reference();
      }
      stats_.n_update++;
      // A step was accepted, so the runaway counter starts over.
      hess_this_macro_ = 0;
      best_energy_ = energy_;
      best_step_ = helfem::Vector();

      if (grad)
        gradient(grad);

      // Uncoupled Hessian diagonal. Along the occupation directions it is
      // identically zero, which is exactly why they are handled by the
      // exact block below rather than by this.
      hdiag_ = helfem::Vector::Zero((Eigen::Index)nparam_);
      for (size_t b = 0; b < nb; b++) {
        const helfem::Matrix &F2 = F_[b];
        const helfem::Vector &f = f_[b];
        for (size_t p = 0; p < pair_i_[b].size(); p++) {
          const Eigen::Index i = pair_i_[b][p], j = pair_j_[b][p];
          hdiag_((Eigen::Index)(koff_[b] + p)) =
              2.0 * (f(i) - f(j)) * (F2(j, j) - F2(i, i));
        }
      }

      if (nparam_ > qoff_) {
        std::vector<size_t> free_blocks;
        for (size_t p = 0; p < pblocks_.size(); p++) {
          if (sumzero_[p].cols() <= 0)
            continue;
          for (size_t b : free_[p])
            free_blocks.push_back(b);
        }
        const helfem::Matrix Hqq_free = occupation_hessian(free_blocks);
        build_exact_subspace(Hqq_free, free_blocks);
      } else {
        exact_idx_.clear();
        exact_vec_ = helfem::Matrix();
        exact_val_ = helfem::Vector();
      }
      if (pattern_stale())
        pattern_changed_ = true;
      if (stats_.n_update == 1)
        report_conditioning(report_verbosity_);

      if (h_diag)
        for (size_t i = 0; i < nparam_; i++)
          h_diag[i] = hdiag_((Eigen::Index)i);
    }

    Result Optimizer::run(const Options &opts) {
      if (U_.empty())
        throw std::logic_error(
            "The second-order optimizer has no reference to start from.\n");

      report_verbosity_ = opts.verbosity;
      stats_ = Result();
      cached_obj_valid_ = false;

      otr::Callbacks cb;
      cb.update = [&](const double *x, double &func, double *grad,
                      double *h_diag) {
        if (cached_obj_valid_ &&
            (size_t)cached_x_.size() == nparam_ &&
            std::memcmp(cached_x_.data(), x, nparam_ * sizeof(double)) == 0) {
          // Reuse the accepted trial step evaluated by cb.objective(x)
          // without repeating apply_kappa, densities, and fock_.
          auto U = std::move(cached_U_);
          auto q = std::move(cached_q_);
          auto P = std::move(cached_P_);
          auto F = std::move(cached_F_);
          const double e = cached_energy_;
          cached_obj_valid_ = false;
          adopt(U, q, grad, h_diag, &P, &F, e);
          func = energy_;
          return true;
        }
        std::vector<helfem::Matrix> kappa;
        std::vector<double> dq;
        decode(x, kappa, dq);
        std::vector<helfem::Matrix> U;
        std::vector<double> q;
        displace(kappa, dq, U, q);
        adopt(U, q, grad, h_diag);
        func = energy_;
        return true;
      };
      cb.objective = [&](const double *x, double &func) {
        std::vector<helfem::Matrix> kappa;
        std::vector<double> dq;
        decode(x, kappa, dq);
        std::vector<helfem::Matrix> U;
        std::vector<double> q;
        const bool kink = displace(kappa, dq, U, q);
        helfem::Cube P, F;
        densities(U, q, P);
        func = fock_(P, F);
        stats_.n_objective++;
        // A step cut short at a kink that still lowers the energy is where
        // to restart: the block that reached the kink is now integer, and
        // the parametrization has to be rebuilt around it. Failing the
        // callback is the clean way out of OpenTrustRegion, the same one
        // the Hessian-product ceiling takes; run() treats it as a stop.
        if (kink && func < energy_) {
          cached_obj_valid_ = false;
          kink_stop_ = true;
          kink_step_ = Eigen::Map<const helfem::Vector>(x, (Eigen::Index)nparam_);
          return false;
        }
        // Cache this trial evaluation: if OpenTrustRegion accepts it,
        // cb.update will be called next with the exact same x.
        cached_x_ = Eigen::Map<const helfem::Vector>(x, (Eigen::Index)nparam_);
        cached_U_ = std::move(U);
        cached_q_ = std::move(q);
        cached_P_ = std::move(P);
        cached_F_ = std::move(F);
        cached_energy_ = func;
        cached_obj_valid_ = true;
        // Remember the best point offered. A stalling solve is not failing
        // to FIND a good step, it is refusing to accept one: the step it
        // discards was measured lowering the energy by 5.3e-4 and landing
        // on the minimum. Keeping it costs one vector.
        if (func < best_energy_) {
          best_energy_ = func;
          best_step_ = cached_x_;
        }
        return true;
      };
      cb.hessian_vector = [&](const double *x, double *hx) {
        // The ceiling has to be enforced here, not between
        // macroiterations, because the runaway it guards against happens
        // inside a single one: OpenTrustRegion re-enters its
        // microiteration loop until a step is accepted, and never asks the
        // convergence callback in between. Reporting failure is the clean
        // way out -- an exception would have to unwind through Fortran.
        if (hess_budget_ && hess_this_macro_ >= hess_budget_) {
          budget_spent_ = true;
          return false;
        }
        hess_this_macro_++;
        std::vector<helfem::Vector> X(
            1, Eigen::Map<const helfem::Vector>(x, (Eigen::Index)nparam_));
        std::vector<helfem::Vector> HX;
        hessian(X, HX);
        for (size_t i = 0; i < nparam_; i++)
          hx[i] = HX[0]((Eigen::Index)i);
        return true;
      };
      if (opts.exact_precond)
        cb.precondition = [&](const double *r, double mu, double *out) {
          precondition(r, mu, out);
          return true;
        };
      hess_budget_ = (opts.max_hessian > 0)
                         ? (size_t)opts.max_hessian
                         : 5 * (size_t)std::max(1, opts.otr.n_micro);
      const size_t hess_budget = hess_budget_;
      cb.converged = [&](bool &stop) {
        // Not a convergence test but a bail-out, on either of two counts:
        // the reference has left the occupation pattern the
        // parametrization was built around, so continuing would optimize
        // the wrong coordinates; or the work ceiling is spent, which means
        // the rejection loop is running away and more of it will not help.
        // Either way the gradient check after the solve reports honestly
        // what was actually reached.
        stop = pattern_changed_;
        return true;
      };

      // The occupation pattern is discrete and the parametrization is
      // smooth only inside one; a shell closing under the optimizer is a
      // change of pattern, not of coordinates. So the solve runs inside a
      // loop that rebuilds the parametrization around whatever pattern the
      // reference has arrived at.
      //
      // That loop ends when a pattern comes back without a lower energy:
      // a revisit at the same energy can only repeat what happened last
      // time. Each pattern -- the fractional orbital of every block and
      // which blocks are free -- is recorded with its entry energy.
      //
      // The handed-over reference is evaluated first, so that its energy
      // is the first pattern's entry energy and its orbitals can be made
      // canonical before the first layout. Each later rebuild
      // canonicalizes too, so that a block that filled or emptied carries
      // on with its lowest empty or highest full orbital. (Nothing derived
      // from the reference needs refreshing after that: every solve opens
      // by adopting the reference at zero displacement.)
      const otr::Settings otrset = opts.otr;
      if (opts.fixed_occupations && opts.fractional)
        throw std::invalid_argument("Fixed occupations and fractional "
                                    "occupations are mutually exclusive.\n");
      evaluate_reference();
      fractional_ = opts.fractional;
      fixed_ = opts.fixed_occupations;
      if (!opts.fractional) {
        // Integer occupations from the start: a handover that spread
        // charge over degenerate orbitals is re-occupied whole. Fixed
        // occupations must already be whole.
        bool integer = true;
        for (size_t b = 0; b < nblock(); b++)
          integer = integer && std::abs(q_[b] - std::round(q_[b])) <= occ_tol;
        if (!integer && opts.fixed_occupations)
          throw std::invalid_argument("Fixed occupations must be whole "
                                      "numbers of electrons per block.\n");
        if (!integer && aufbau_integer(opts.verbosity))
          evaluate_reference();
      }
      // The best converged integer pattern, for when integer aufbau
      // oscillates: the solve then ends there, not wherever the cycle was
      // noticed.
      double best_conv_energy = std::numeric_limits<double>::infinity();
      std::vector<helfem::Matrix> best_conv_U;
      std::vector<double> best_conv_q;
      std::vector<std::pair<std::vector<Eigen::Index>, double>> visited;
      for (int pass = 0;; pass++) {
        canonicalize();
        build_layout();

        std::vector<Eigen::Index> pattern(active_);
        for (const auto &fp : free_)
          for (size_t b : fp)
            pattern.push_back((Eigen::Index)b);
        bool cycle = false;
        for (const auto &v : visited)
          if (v.first == pattern &&
              energy_ >= v.second - 1e-10 * std::abs(energy_))
            cycle = true;
        if (cycle) {
          if (opts.verbosity >= 1) {
            printf("\nThe occupation pattern recurs without a lower energy; "
                   "stopping.\n");
            fflush(stdout);
          }
          if (best_conv_energy < energy_) {
            U_ = best_conv_U;
            q_ = best_conv_q;
            evaluate_reference();
            canonicalize();
            build_layout();
            if (opts.verbosity >= 1) {
              printf("Returning to the lowest converged pattern, at %.10f.\n",
                     energy_);
              fflush(stdout);
            }
          }
          break;
        }
        visited.emplace_back(pattern, energy_);

        if (opts.verbosity >= 1) {
          size_t nfree = 0;
          for (const auto &fp : free_)
            nfree += fp.size();
          printf("\n%s over %i parameters: %i orbital rotations and %i "
                 "occupation transfers among %i fractionally occupied "
                 "blocks.\n",
                 pass ? "Restarting the second-order optimization"
                      : "\nSecond-order optimization",
                 (int)nparam_, (int)qoff_, (int)(nparam_ - qoff_), (int)nfree);
          if (nparam_ == qoff_)
            printf("No block carries a fractional occupation, so only the "
                   "orbitals are optimized.\n");
          fflush(stdout);
        }

        budget_spent_ = false;
        kink_stop_ = false;
        bool max_macro_hit = false;
        for (int attempt = 0;; attempt++) {
          try {
            const otr::Report rep = otr::solve((int)nparam_, cb, otrset);
            stats_.stability_checked = rep.stability_checked;
            stats_.min_eigval = rep.min_eigval;
            break;
          } catch (otr::Error &e) {
            // A spent budget or a stop at a kink comes back as a callback
            // failure, which the library turns into an error return. The
            // reference is whatever the last accepted step installed
            // either way, so the energy and gradient reported below are a
            // real point on the surface -- just not a converged one.
            if (budget_spent_ || kink_stop_)
              break;
            // Error 102 (error_solver_max_iter) means the macroiteration cap
            // was reached, NOT a symmetric saddle: stop cleanly and report
            // the current unconverged reference instead of randomly kicking
            // the orbitals and retrying.
            if (e.code() == 102) {
              max_macro_hit = true;
              break;
            }
            // At a saddle that exists by symmetry -- spin-symmetric UHF H2
            // at R=5 -- the gradient is exactly orthogonal to the unstable
            // mode, so the lowest augmented-Hessian eigenvector lies
            // entirely along that mode and OpenTrustRegion stops ("trial
            // subspace too small"). More random trial vectors cannot help:
            // the orthogonality is exact. Breaking the symmetry does --
            // a small rotation in a fixed pseudo-random direction gives the
            // gradient a component along the mode -- and costs nothing at a
            // true minimum, where the solve simply comes back. Whether a
            // run gets here at all depends on the 15th digit of the
            // starting point. Anything still failing after two kicks is
            // left to propagate.
            if (attempt >= 2)
              throw;
            std::mt19937 rng(12345u + (unsigned)attempt);
            std::normal_distribution<double> nd;
            helfem::Vector kick = helfem::Vector::Zero((Eigen::Index)nparam_);
            for (size_t i = 0; i < qoff_; i++)
              kick((Eigen::Index)i) = nd(rng);
            if (kick.norm() > 0.0)
              kick *= 1e-3 / kick.norm();
            std::vector<helfem::Matrix> kappa;
            std::vector<double> dq;
            decode(kick.data(), kappa, dq);
            std::vector<helfem::Matrix> U;
            std::vector<double> q;
            displace(kappa, dq, U, q);
            adopt(U, q, nullptr, nullptr);
            if (opts.verbosity >= 1) {
              printf("\nOpenTrustRegion stopped: %s         Rotating the orbitals "
                     "by 1e-3 in a fixed random direction, which breaks a "
                     "symmetric saddle, and retrying the pass.\n", e.what());
              fflush(stdout);
            }
          }
        }
        if (kink_stop_ && pass < opts.max_restarts) {
          std::vector<helfem::Matrix> kappa;
          std::vector<double> dq;
          decode(kink_step_.data(), kappa, dq);
          std::vector<helfem::Matrix> U;
          std::vector<double> q;
          displace(kappa, dq, U, q);
          adopt(U, q, nullptr, nullptr);
          if (opts.verbosity >= 1) {
            printf("\nA step filled or emptied a fractional orbital, lowering "
                   "the energy to %.10f;\n         restarting at the shell "
                   "closing.\n", energy_);
            fflush(stdout);
          }
          stats_.n_restart++;
          continue;
        }
        // A stalled solve gets its own step back. Retrying was tried twice
        // and failed twice -- a fresh subspace reproduced the stall
        // exactly, and a progressively looser residual target recovered
        // worse than simply starting loose -- but both of those retried
        // from where the stall left the reference, which is the wrong
        // place. The right place is the best point the stalled pass
        // actually visited: OpenTrustRegion evaluated it, saw it lower the
        // energy, and threw it away for missing a residual target it never
        // had to meet to be an improvement.
        // Whether the solve stopped because it spent its budget or
        // because OpenTrustRegion declared maximum precision, the question
        // is the same: did it decline a step that was an improvement? Both
        // stall modes end that way, and the second one does not even reach
        // the budget -- Curium stops after 87 products with the gradient
        // still at 1.2e-3.
        helfem::Vector gpass((Eigen::Index)nparam_);
        gradient(gpass.data());
        const double gpass_rms = gpass.norm() / std::sqrt((double)nparam_);
        const bool pass_converged = gpass_rms <= otrset.conv_tol;
        if (!max_macro_hit && !pass_converged && best_step_.size() &&
            best_energy_ < energy_ - 1e-12 * std::abs(energy_) &&
            pass < opts.max_restarts) {
          std::vector<helfem::Matrix> kappa;
          std::vector<double> dq;
          decode(best_step_.data(), kappa, dq);
          std::vector<helfem::Matrix> U;
          std::vector<double> q;
          displace(kappa, dq, U, q);
          if (opts.verbosity >= 1) {
            printf("\nA macroiteration stalled having found a step worth "
                   "%.3e in energy and declined it.\n         Taking that "
                   "step and continuing from there.\n",
                   energy_ - best_energy_);
            fflush(stdout);
          }
          adopt(U, q, nullptr, nullptr);
          stats_.n_restart++;
          continue;
        }
        // Before giving up on a pass, ask whether the point it reached is
        // a KKT point at all. If a frozen block is pinned on the wrong side
        // of the Fermi level, release it and go again: the restricted
        // problem it solved is not the problem. The orbital energies are
        // the multipliers of those conditions, and far from convergence
        // they are noise, so the question waits for a small gradient; and
        // they are the canonical ones, the edges of the spectrum of the
        // full and of the empty orbitals, not diagonal elements in
        // whatever mixture the optimizer left them. Canonicalizing changes
        // neither the energy nor the RMS gradient, and the next solve
        // starts by adopting the reference afresh.
        const bool kkt_ready = !max_macro_hit && !pattern_changed_ &&
                               pass < opts.max_restarts &&
                               gpass_rms <= std::max(otrset.conv_tol, kkt_gate);
        if (kkt_ready)
          canonicalize();
        if (kkt_ready && !opts.fractional && energy_ < best_conv_energy) {
          best_conv_energy = energy_;
          best_conv_U = U_;
          best_conv_q = q_;
        }
        // Fixed occupations are the user's choice, aufbau or not.
        if (kkt_ready && (opts.fractional ? release_kkt_violation(opts.verbosity)
                          : !opts.fixed_occupations && aufbau_integer(opts.verbosity))) {
          std::vector<helfem::Matrix> U = U_;
          std::vector<double> q = q_;
          adopt(U, q, nullptr, nullptr);
          stats_.n_restart++;
          continue;
        }
        if (budget_spent_ || max_macro_hit || !pattern_changed_ ||
            pass >= opts.max_restarts)
          break;
        stats_.n_restart++;
        if (opts.verbosity >= 1) {
          printf("\nThe occupation pattern changed under the optimizer -- a "
                 "shell filled or emptied -- so the parametrization is "
                 "rebuilt around the new one.\n");
          fflush(stdout);
        }
      }

      // Report from the converged reference rather than trusting the
      // library's own bookkeeping: OpenTrustRegion returns success when
      // its line search stalls, so a zero error code is not by itself a
      // statement that the gradient came down.
      helfem::Vector g((Eigen::Index)nparam_);
      gradient(g.data());
      stats_.energy = energy_;
      stats_.grad_rms = g.norm() / std::sqrt((double)nparam_);
      stats_.converged = (stats_.grad_rms <= opts.otr.conv_tol);
      // OpenTrustRegion is silent about a stable point and reports only an
      // unstable one (which it then follows downhill), so say it here.
      if (stats_.converged && stats_.stability_checked && opts.verbosity >= 1) {
        // A slightly negative eigenvalue passes: OpenTrustRegion does not
        // distinguish it from the noise of the DFT integration grid.
        printf("\nStability analysis: the lowest Hessian eigenvalue among the "
               "%i parameters is %.3e, so this is a minimum within the "
               "symmetry blocks%s.\n", (int)nparam_, stats_.min_eigval,
               stats_.min_eigval < 0.0 ? " to within the stability threshold"
                                       : "");
        fflush(stdout);
      }

      if (!stats_.converged && opts.verbosity >= 1) {
        printf("\nWARNING: the second-order optimization stopped with RMS "
               "gradient %.3e, above the requested %.3e.\n",
               stats_.grad_rms, opts.otr.conv_tol);
        if (budget_spent_)
          printf("         One macroiteration spent %i Hessian-vector products "
                 "without accepting a step,\n         so the trust region was "
                 "rejecting everything it was offered. Hand over from a\n"
                 "         different point (--preiter) or raise --somaxhess.\n",
                 (int)hess_budget);
        fflush(stdout);
      }
      canonicalize();
      check_aufbau(opts.verbosity);

      return stats_;
    }

    bool Optimizer::verify(double step, double tol, int verbosity,
                           bool exact_hessian) {
      build_layout();
      report_verbosity_ = verbosity;
      stats_ = Result();

      // Establish the reference, its energy, gradient and Hessian data.
      helfem::Vector g((Eigen::Index)nparam_), hd((Eigen::Index)nparam_);
      adopt(U_, q_, g.data(), hd.data());
      const double E0 = energy_;

      // Energy at a displacement from the FIXED reference. Nothing here
      // may adopt: the finite differences have to be taken in one
      // coordinate system.
      const std::vector<helfem::Matrix> U0 = U_;
      const std::vector<double> q0 = q_;
      auto energy_at = [&](const helfem::Vector &x) {
        std::vector<helfem::Matrix> kappa;
        std::vector<double> dq;
        decode(x.data(), kappa, dq);
        std::vector<helfem::Matrix> U;
        std::vector<double> q;
        displace(kappa, dq, U, q);
        helfem::Cube P, F;
        densities(U, q, P);
        return fock_(P, F);
      };

      std::mt19937 rng(20250824);
      std::normal_distribution<double> gauss(0.0, 1.0);
      auto random_dir = [&]() {
        helfem::Vector d((Eigen::Index)nparam_);
        for (Eigen::Index i = 0; i < d.size(); i++)
          d(i) = gauss(rng);
        d /= d.norm();
        return d;
      };

      // What the finite differences can actually resolve. A central
      // difference of the energy carries a roundoff error eps*|E|/h and a
      // truncation error of order h^2 times the third derivative, for
      // which h^2*|d.H.d| is the right order-of-magnitude stand-in.
      // Without this floor the check fails on any reference that is
      // already converged, where the directional derivatives are
      // legitimately at the noise level and a RELATIVE comparison says
      // nothing about whether the analytic derivatives are right.
      const double eps = std::numeric_limits<double>::epsilon();
      const double roundoff = eps * std::abs(E0) / step;
      auto agrees = [&](double ana, double num, double atol) {
        return std::abs(num - ana) <=
               tol * std::max(std::abs(ana), std::abs(num)) + atol;
      };
      auto relerr = [&](double ana, double num) {
        return std::abs(num - ana) /
               std::max(1e-10, std::abs(num) + std::abs(ana));
      };

      bool ok = true;
      if (verbosity >= 1)
        printf("\nFinite-difference check of the second-order derivatives, "
               "step %.1e over %i parameters\n", step, (int)nparam_);

      // --- gradient: directional derivative of the energy. Each
      // direction needs its own curvature for the truncation floor, so
      // the Hessian-vector products come first.
      std::vector<helfem::Vector> D;
      D.push_back(helfem::Vector(g / g.norm()));
      for (int i = 0; i < 3; i++)
        D.push_back(random_dir());
      std::vector<helfem::Vector> HD;
      hessian(D, HD);

      for (size_t trial = 0; trial < 3; trial++) {
        const helfem::Vector &d = D[trial];
        const double num = (energy_at(step * d) - energy_at(-step * d)) /
                           (2.0 * step);
        const double ana = g.dot(d);
        const double atol =
            10.0 * (roundoff + step * step * std::abs(d.dot(HD[trial])));
        const bool pass = agrees(ana, num, atol);
        if (verbosity >= 1)
          printf("  gradient . d%-2zu  analytic % .10e  numerical % .10e  "
                 "rel.err %.2e  noise %.1e%s\n",
                 trial, ana, num, relerr(ana, num), atol, pass ? "" : "   ***");
        ok = ok && pass;
      }

      // --- Hessian: the bilinear form, by four-point polarization. This
      // checks the whole H d vector against the energy surface rather
      // than only the quadratic form along one direction.
      const double hess_atol = roundoff / step;
      double worst_hess = 0.0;
      const std::pair<int, int> pairs[] = {{0, 0}, {1, 1}, {1, 2}, {2, 3}};
      for (const auto &pr : pairs) {
        const helfem::Vector &d1 = D[(size_t)pr.first];
        const helfem::Vector &d2 = D[(size_t)pr.second];
        const helfem::Vector sum = d1 + d2, dif = d1 - d2;
        const double num = (energy_at(step * sum) + energy_at(-step * sum) -
                            energy_at(step * dif) - energy_at(-step * dif)) /
                           (4.0 * step * step);
        const double ana = d1.dot(HD[(size_t)pr.second]);
        const bool pass = agrees(ana, num, hess_atol);
        worst_hess = std::max(worst_hess, relerr(ana, num));
        if (verbosity >= 1)
          printf("  d%i . H d%-2i     analytic % .10e  numerical % .10e  "
                 "rel.err %.2e  noise %.1e%s\n",
                 pr.first, pr.second, ana, num, relerr(ana, num), hess_atol,
                 (pass || !exact_hessian) ? "" : "   ***");
        ok = ok && (pass || !exact_hessian);
      }

      // --- and the symmetry of the analytic Hessian itself, which the
      // polarization above cannot see.
      for (size_t a = 1; a < D.size(); a++)
        for (size_t b = a + 1; b < D.size(); b++) {
          const double ab = D[a].dot(HD[b]), ba = D[b].dot(HD[a]);
          const bool pass = agrees(ab, ba, 0.0);
          if (verbosity >= 2)
            printf("  symmetry d%zu/d%zu  % .10e vs % .10e  rel.err %.2e%s\n",
                   a, b, ab, ba, relerr(ab, ba), pass ? "" : "   ***");
          ok = ok && pass;
        }

      if (verbosity >= 1) {
        printf("  reference energy % .10f\n", E0);
        if (!exact_hessian)
          printf("  The Hessian is measured here rather than tested: %.2f%% "
                 "is the worst\n  deviation from the finite-difference "
                 "reference. Only the convergence\n  rate depends on it -- "
                 "every step is validated against the exact energy.\n",
                 100.0 * worst_hess);
        printf("%s\n", ok ? "  All derivatives agree."
                          : "  DERIVATIVES DISAGREE -- the second-order "
                            "optimizer is not trustworthy here.");
        fflush(stdout);
      }
      return ok;
    }

  } // namespace trscf
} // namespace helfem
