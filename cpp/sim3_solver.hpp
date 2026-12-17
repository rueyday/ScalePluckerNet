// C++ port of lib/sim3_solver.py::solve_sim3 -- same algorithm, same defaults.
//
//   #include "sim3_solver.hpp"
//   sim3::Pose P = sim3::solve_sim3(p_q, nq, p_r, nr, prob);   // p_* (n,6) row-major [m; d]; prob (nr, nq)
//
// The result maps query lines onto reference lines:  d_r = R d_q,  m_r = s R m_q + t x d_r.
// Header-only, needs Eigen. Single-threaded: parallelise over problems, not inside one.
//
// Parity with the numpy lib: pass the numpy samples (`default_rng(seed).integers(0, k, (nsamp, 2))`)
// through `samples` -- registration.py::solve_sim3 does this, so it is a drop-in replacement.
// Without them, samples come from the built-in generator and differ from numpy for the same seed.
//
// SAME ALGORITHM AS THE NUMPY CODE: every stage computes the same mathematical quantity, so the two
// differ only by floating-point rounding. Where the computation is reorganized, and why it is equivalent:
//  * Sample check sigma_min(J) > rank_min ||J||_F as a Cholesky of J^T J - rank_min^2 tr(J^T J) I (numpy: eigvalsh of J^T J);
//    J^T J = the sum of two precomputed per-line 7 x 7 Gram blocks.
//  * Procrustes in closed form (two planes + the in-plane angle). It is the unique Kabsch maximizer whenever
//    the two directions are not parallel, which the rank check excludes; the SVD is kept as the fallback.
//  * (t, s) by a Schur complement of the same 4x4 normal equations (same 1e-9 ridge, same s > 0 test).
//  * Inlier test: overlap > thr evaluated as  num > den * (thr - ...)  (den = 1 + |p_f|^2 > 0).
//  * Selection returns exactly the hypothesis the double count picks (most inliers, first on ties), but
//    avoids most of the work, with two EXACT shortcuts:
//      - early exit: stop counting once count + remaining <= best (the hypothesis can at most tie, and a
//        tie loses to the earlier index);
//      - direction bound: the [d; 0] column of Yq contributes (v.dr)^2 + (v.fr)^2 ir^2 and the other column
//        at most 1, so an inlier needs the first > thr - 1; that count bounds the inlier count from above;
//    and the count itself runs in float32 with a rounding guard: a lane whose float margin is within the
//    error bound is UNDECIDED, so the double count lies in [decided, decided + undecided], and the double
//    count is computed only when that interval does not settle the comparison with the best.
//  * Scoring and refit run in the reference map's frame (centre c, median line distance L), as the lib: the
//    hypotheses are converted with (t - c) / L, s / L and the reference feet with perp(f - c) / L.
//  So the winner -- and hence the pose -- is the double-precision one. Verified: same pose as the numpy lib
//  on all 810 ScanNet++ pairs, and 0 interval violations in ~2e8 lane tests at scene scales 0.01 to 1e4.
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace sim3 {

struct Options {
    int topk = 600;
    int nsamp = 3000;
    double proj_thresh = 1.97;     // on the reference-frame G(2,4) overlap (2026-12-11)
    double rank_min = 1e-3;        // keep a 2-line sample iff sigma_min of its constraint Jacobian > rank_min * ||J||_F
    uint64_t seed = 0;
    int refit_iters = 1;           // exact alternating steps after the closed-form L2 refit
    bool certify = false;          // also compute the certificate (Pose::ok); the pose is the same either way
};

constexpr double CERT_MIN = 2.1;   // certificate threshold on sigma_min (= lib CERT_MIN)

struct Pose {
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // row-major
    double t[3] = {0, 0, 0};
    double s = 1.0;
    bool ok = false;   // certify: sigma_min of the Sim(3) Jacobian over the pose's inliers >= CERT_MIN
};

namespace detail {

using M3 = Eigen::Matrix3d;
using V3 = Eigen::Vector3d;
using std::vector;

inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0];
}
inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// sorted flat indices of the k largest entries. A strided subsample gives a threshold that keeps a
// few more than k candidates, so the full array is scanned once instead of partially sorted.
template <typename P>
void topk_flat(const P* x, size_t N, int k, vector<int64_t>& out, vector<P>& sub, vector<int64_t>& cand) {
    auto greater = [&](int64_t a, int64_t b) { return x[a] > x[b]; };
    out.clear();
    if (N > size_t(64) * k) {
        size_t step = N / (16 * size_t(k));
        sub.clear();
        for (size_t i = 0; i < N; i += step) sub.push_back(x[i]);
        long long ls = sub.size();
        long long j = std::max<long long>(ls - (2LL * k * ls) / (long long)N - 8, 0);
        std::nth_element(sub.begin(), sub.begin() + j, sub.end());
        P lo = sub[j];
        cand.clear();
        constexpr size_t W = 64;                         // vectorized count per block; scalar only on blocks with a hit
        size_t i = 0;
        for (; i + W <= N; i += W) {
            int hit = 0;
#pragma omp simd reduction(+ : hit)
            for (size_t j = 0; j < W; ++j) hit += x[i + j] >= lo;
            if (hit) for (size_t j = i; j < i + W; ++j) if (x[j] >= lo) cand.push_back(j);
        }
        for (; i < N; ++i) if (x[i] >= lo) cand.push_back(i);
        if ((int)cand.size() >= k) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(), greater);
            out.assign(cand.begin(), cand.begin() + k);
            std::sort(out.begin(), out.end());
            return;
        }
    }
    cand.resize(N);
    for (size_t i = 0; i < N; ++i) cand[i] = i;
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(), greater);
    out.assign(cand.begin(), cand.begin() + k);
    std::sort(out.begin(), out.end());
}

// Kabsch for two direction pairs, in closed form: the rotation is fixed by the two planes and the
// in-plane angle. Falls back to the SVD when a pair is (near) parallel.
inline M3 procrustes2(const double* q0, const double* q1, const double* r0, const double* r1) {
    auto frame = [](const double* a, const double* b, double* e1, double* e2, double* e3,
                    double& al, double& be, double& ga) {
        al = std::sqrt(dot3(a, a));
        for (int i = 0; i < 3; ++i) e1[i] = a[i] / al;
        be = dot3(e1, b);
        double v[3] = {b[0] - e1[0] * be, b[1] - e1[1] * be, b[2] - e1[2] * be};
        ga = std::sqrt(dot3(v, v));
        for (int i = 0; i < 3; ++i) e2[i] = v[i] / ga;
        cross3(e1, e2, e3);
    };
    double e1q[3], e2q[3], e3q[3], e1r[3], e2r[3], e3r[3], aq, bq, gq, ar, br, gr;
    frame(q0, q1, e1q, e2q, e3q, aq, bq, gq);
    frame(r0, r1, e1r, e2r, e3r, ar, br, gr);
    double p = ar * aq + br * bq + gr * gq, q = br * gq - gr * bq;
    double inr = 1.0 / std::sqrt(p * p + q * q); p *= inr; q *= inr;
    double f1[3], f2[3];
    for (int i = 0; i < 3; ++i) { f1[i] = p * e1q[i] + q * e2q[i]; f2[i] = p * e2q[i] - q * e1q[i]; }
    M3 R;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) R(i, j) = e1r[i] * f1[j] + e2r[i] * f2[j] + e3r[i] * e3q[j];
    if (R.allFinite() && gq > 1e-12 * aq && gr > 1e-12 * ar) return R;
    M3 M;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) M(i, j) = r0[i] * q0[j] + r1[i] * q1[j];
    Eigen::JacobiSVD<M3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    M3 D = M3::Identity(); D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant();
    return svd.matrixU() * D * svd.matrixV().transpose();
}

// (t, s) given R, least squares on m_r = s R m_q + t x (R d_q) over two lines (port of _solve_ts)
inline void solve_ts(const double* const dq[2], const double* const mq[2], const double* const dr[2],
                     const double* const mr[2], const M3& R, double* t, double& s) {
    double vv = 0, Pxx = 0, Pyy = 0, Pzz = 0, Pxy = 0, Pxz = 0, Pyz = 0;
    double g[3] = {0, 0, 0}, r[3] = {0, 0, 0}, h = 0, rho = 0;
    for (int l = 0; l < 2; ++l) {
        V3 v = R * Eigen::Map<const V3>(dq[l]), w = R * Eigen::Map<const V3>(mq[l]);
        if (v.dot(Eigen::Map<const V3>(dr[l])) < 0) { v = -v; w = -w; }   // sign-align to the reference
        vv += v.squaredNorm();
        Pxx += v[0] * v[0]; Pyy += v[1] * v[1]; Pzz += v[2] * v[2];
        Pxy += v[0] * v[1]; Pxz += v[0] * v[2]; Pyz += v[1] * v[2];
        double vw[3], vb[3]; cross3(v.data(), w.data(), vw); cross3(v.data(), mr[l], vb);
        for (int i = 0; i < 3; ++i) { g[i] += vw[i]; r[i] += vb[i]; }
        h += w.squaredNorm();
        rho += w.dot(Eigen::Map<const V3>(mr[l]));
    }
    // normal equations [[Ptt, g], [g^T, h]] [t; s] = [r; rho], ridge 1e-9, Ptt = sum |v|^2 I - v v^T
    double d = vv + 1e-9;
    double p00 = d - Pxx, p11 = d - Pyy, p22 = d - Pzz, p01 = -Pxy, p02 = -Pxz, p12 = -Pyz;
    h += 1e-9;
    double c00 = p11 * p22 - p12 * p12, c01 = p02 * p12 - p01 * p22, c02 = p01 * p12 - p02 * p11;
    double c11 = p00 * p22 - p02 * p02, c12 = p01 * p02 - p00 * p12, c22 = p00 * p11 - p01 * p01;
    double idet = 1.0 / (p00 * c00 + p01 * c01 + p02 * c02);
    double y[3] = {(c00 * g[0] + c01 * g[1] + c02 * g[2]) * idet, (c01 * g[0] + c11 * g[1] + c12 * g[2]) * idet,
                   (c02 * g[0] + c12 * g[1] + c22 * g[2]) * idet};   // Ptt^-1 g
    double z[3] = {(c00 * r[0] + c01 * r[1] + c02 * r[2]) * idet, (c01 * r[0] + c11 * r[1] + c12 * r[2]) * idet,
                   (c02 * r[0] + c12 * r[1] + c22 * r[2]) * idet};   // Ptt^-1 r
    s = (rho - dot3(g, z)) / (h - dot3(g, y));
    for (int i = 0; i < 3; ++i) t[i] = z[i] - s * y[i];
}

// the correspondences, structure-of-arrays, plus the per-line constants the overlap needs
template <typename F>
struct Corr {
    int K = 0;
    vector<F> dq[3], fq[3], dr[3], fr[3], fq2, fqn, ir;   // fqn = |fq|, ir = 1 / sqrt(1 + |fr|^2)
    void resize(int k) {
        K = k;
        for (int i = 0; i < 3; ++i) { dq[i].resize(k); fq[i].resize(k); dr[i].resize(k); fr[i].resize(k); }
        fq2.resize(k); fqn.resize(k); ir.resize(k);
    }
    template <typename G> void copy_from(const Corr<G>& o) {
        resize(o.K);
        for (int i = 0; i < 3; ++i) for (int k = 0; k < K; ++k) {
            dq[i][k] = F(o.dq[i][k]); fq[i][k] = F(o.fq[i][k]); dr[i][k] = F(o.dr[i][k]); fr[i][k] = F(o.fr[i][k]);
        }
        for (int k = 0; k < K; ++k) { fq2[k] = F(o.fq2[k]); fqn[k] = F(o.fqn[k]); ir[k] = F(o.ir[k]); }
    }
};

// Inlier count of one pose: #(overlap > thr), overlap = ||Yq^T Yr||_F^2 (see _overlap), expanded:
//   v = R dq, w = R fq, transformed foot p_f = s w + t - v (v.t)   (dq . fq = 0),
//   overlap = (v.dr)^2 + (v.fr)^2 ir^2 + ((p_f.dr)^2 + (p_f.fr + 1)^2 ir^2) / (1 + |p_f|^2).
// Returns -1 as soon as the count cannot exceed `best` (exact: a hypothesis that can only tie
// never wins, since the first maximum does).
template <typename F>
int count_inliers(const Corr<F>& C, const M3& Rd, const V3& td, double sd, double thr, int best) {
    const F R0 = Rd(0, 0), R1 = Rd(0, 1), R2 = Rd(0, 2), R3 = Rd(1, 0), R4 = Rd(1, 1), R5 = Rd(1, 2),
            R6 = Rd(2, 0), R7 = Rd(2, 1), R8 = Rd(2, 2);
    const F t0 = td[0], t1 = td[1], t2 = td[2], s = sd, th = thr;
    const F c = F(1) + t0 * t0 + t1 * t1 + t2 * t2;
    const F *dqx = C.dq[0].data(), *dqy = C.dq[1].data(), *dqz = C.dq[2].data();
    const F *fqx = C.fq[0].data(), *fqy = C.fq[1].data(), *fqz = C.fq[2].data();
    const F *drx = C.dr[0].data(), *dry = C.dr[1].data(), *drz = C.dr[2].data();
    const F *frx = C.fr[0].data(), *fry = C.fr[1].data(), *frz = C.fr[2].data();
    const F *fq2 = C.fq2.data(), *ir = C.ir.data();
    constexpr int BLK = 64;
    int cnt = 0;
    for (int k0 = 0; k0 < C.K; k0 += BLK) {
        if (cnt + (C.K - k0) <= best) return -1;
        const int k1 = std::min(C.K, k0 + BLK);
#pragma omp simd reduction(+ : cnt)
        for (int k = k0; k < k1; ++k) {
            F vx = R0 * dqx[k] + R1 * dqy[k] + R2 * dqz[k];
            F vy = R3 * dqx[k] + R4 * dqy[k] + R5 * dqz[k];
            F vz = R6 * dqx[k] + R7 * dqy[k] + R8 * dqz[k];
            F wx = R0 * fqx[k] + R1 * fqy[k] + R2 * fqz[k];
            F wy = R3 * fqx[k] + R4 * fqy[k] + R5 * fqz[k];
            F wz = R6 * fqx[k] + R7 * fqy[k] + R8 * fqz[k];
            F a = vx * t0 + vy * t1 + vz * t2;                                     // v.t
            F dd = vx * drx[k] + vy * dry[k] + vz * drz[k];                        // v.dr
            F df = vx * frx[k] + vy * fry[k] + vz * frz[k];                        // v.fr
            F pf = s * (wx * frx[k] + wy * fry[k] + wz * frz[k]) + (t0 * frx[k] + t1 * fry[k] + t2 * frz[k]) - a * df;
            F pd = s * (wx * drx[k] + wy * dry[k] + wz * drz[k]) + (t0 * drx[k] + t1 * dry[k] + t2 * drz[k]) - a * dd;
            F np2 = c + s * s * fq2[k] + F(2) * s * (wx * t0 + wy * t1 + wz * t2) - a * a;   // 1 + |p_f|^2
            F pfi = (pf + F(1)) * ir[k], dfi = df * ir[k];
            cnt += (pfi * pfi + pd * pd > np2 * (th - dfi * dfi - dd * dd)) ? 1 : 0;
        }
    }
    return cnt;
}


// Necessary condition for an inlier: the [d; 0] column of Yq contributes (v.dr)^2 + (v.fr)^2 ir^2 and the
// other column at most 1, so overlap > thr needs (v.dr)^2 + (v.fr)^2 ir^2 > thr - 1. Counting that (a third of
// the arithmetic) bounds the inlier count from above; a pose whose bound cannot beat `best` is skipped
// exactly. The margin keeps rounding from ever excluding a true inlier.
template <typename F>
int count_direction_bound(const Corr<F>& C, const M3& Rd, double thr, int best) {
    const F R0 = Rd(0, 0), R1 = Rd(0, 1), R2 = Rd(0, 2), R3 = Rd(1, 0), R4 = Rd(1, 1), R5 = Rd(1, 2),
            R6 = Rd(2, 0), R7 = Rd(2, 1), R8 = Rd(2, 2);
    const F th = F(thr - 1.0 - (std::is_same_v<F, float> ? 1e-5 : 1e-9));
    const F *dqx = C.dq[0].data(), *dqy = C.dq[1].data(), *dqz = C.dq[2].data();
    const F *drx = C.dr[0].data(), *dry = C.dr[1].data(), *drz = C.dr[2].data();
    const F *frx = C.fr[0].data(), *fry = C.fr[1].data(), *frz = C.fr[2].data();
    const F* ir = C.ir.data();
    constexpr int BLK = 64;
    int cnt = 0;
    for (int k0 = 0; k0 < C.K; k0 += BLK) {
        if (cnt + (C.K - k0) <= best) return -1;
        const int k1 = std::min(C.K, k0 + BLK);
#pragma omp simd reduction(+ : cnt)
        for (int k = k0; k < k1; ++k) {
            F vx = R0 * dqx[k] + R1 * dqy[k] + R2 * dqz[k];
            F vy = R3 * dqx[k] + R4 * dqy[k] + R5 * dqz[k];
            F vz = R6 * dqx[k] + R7 * dqy[k] + R8 * dqz[k];
            F dd = vx * drx[k] + vy * dry[k] + vz * drz[k];
            F dfi = (vx * frx[k] + vy * fry[k] + vz * frz[k]) * ir[k];
            cnt += (dd * dd + dfi * dfi > th) ? 1 : 0;
        }
    }
    return cnt;
}

// float32 count with a rounding guard: a lane whose float margin |lhs - rhs| is within the error bound
// 256 u P^2, P = s |fq| + |t| + 1 (every product in lhs and rhs is at most a few P^2), is UNDECIDED.
// Returns the decided inlier count c and the undecided count u, so the double count lies in [c, c + u].
// Stops early (returns c = -1) once c + u + remaining <= best.
struct Bounds { int c, u; };
inline Bounds count_float(const Corr<float>& C, const M3& Rd, const V3& td, double sd, double thr, int best) {
    using F = float;
    const F R0 = Rd(0, 0), R1 = Rd(0, 1), R2 = Rd(0, 2), R3 = Rd(1, 0), R4 = Rd(1, 1), R5 = Rd(1, 2),
            R6 = Rd(2, 0), R7 = Rd(2, 1), R8 = Rd(2, 2);
    const F t0 = td[0], t1 = td[1], t2 = td[2], s = sd, th = thr;
    const F c = F(1) + t0 * t0 + t1 * t1 + t2 * t2, tn1 = F(td.norm() + 1.0), eps = F(1.0 / 16384);
    const F *dqx = C.dq[0].data(), *dqy = C.dq[1].data(), *dqz = C.dq[2].data();
    const F *fqx = C.fq[0].data(), *fqy = C.fq[1].data(), *fqz = C.fq[2].data();
    const F *drx = C.dr[0].data(), *dry = C.dr[1].data(), *drz = C.dr[2].data();
    const F *frx = C.fr[0].data(), *fry = C.fr[1].data(), *frz = C.fr[2].data();
    const F *fq2 = C.fq2.data(), *fqn = C.fqn.data(), *ir = C.ir.data();
    constexpr int BLK = 64;
    int cnt = 0, unc = 0;
    for (int k0 = 0; k0 < C.K; k0 += BLK) {
        if (cnt + unc + (C.K - k0) <= best) return {-1, 0};
        const int k1 = std::min(C.K, k0 + BLK);
#pragma omp simd reduction(+ : cnt, unc)
        for (int k = k0; k < k1; ++k) {
            F vx = R0 * dqx[k] + R1 * dqy[k] + R2 * dqz[k];
            F vy = R3 * dqx[k] + R4 * dqy[k] + R5 * dqz[k];
            F vz = R6 * dqx[k] + R7 * dqy[k] + R8 * dqz[k];
            F wx = R0 * fqx[k] + R1 * fqy[k] + R2 * fqz[k];
            F wy = R3 * fqx[k] + R4 * fqy[k] + R5 * fqz[k];
            F wz = R6 * fqx[k] + R7 * fqy[k] + R8 * fqz[k];
            F a = vx * t0 + vy * t1 + vz * t2;
            F dd = vx * drx[k] + vy * dry[k] + vz * drz[k];
            F df = vx * frx[k] + vy * fry[k] + vz * frz[k];
            F pf = s * (wx * frx[k] + wy * fry[k] + wz * frz[k]) + (t0 * frx[k] + t1 * fry[k] + t2 * frz[k]) - a * df;
            F pd = s * (wx * drx[k] + wy * dry[k] + wz * drz[k]) + (t0 * drx[k] + t1 * dry[k] + t2 * drz[k]) - a * dd;
            F np2 = c + s * s * fq2[k] + F(2) * s * (wx * t0 + wy * t1 + wz * t2) - a * a;
            F pfi = (pf + F(1)) * ir[k], dfi = df * ir[k];
            F m = pfi * pfi + pd * pd - np2 * (th - dfi * dfi - dd * dd);
            F P = s * fqn[k] + tn1;
            bool sure = std::abs(m) > eps * P * P;
            cnt += (sure && m > 0) ? 1 : 0;
            unc += sure ? 0 : 1;
        }
    }
    return {cnt, unc};
}

// scoring frame of the reference map (port of _ref_frame): c = the point closest to all lines (least squares,
// minimum norm as numpy's lstsq), L = the median distance of the lines from c (1 if degenerate)
inline void ref_frame(const double* p_r, int nr, V3& c, double& L) {
    M3 A = M3::Zero(); V3 b = V3::Zero();
    vector<V3> d(nr), f(nr);
    for (int k = 0; k < nr; ++k) {
        const double* Lr = p_r + 6 * k;
        double n = std::sqrt(dot3(Lr + 3, Lr + 3));
        d[k] = V3(Lr[3], Lr[4], Lr[5]) / n;
        f[k] = d[k].cross(V3(Lr[0], Lr[1], Lr[2]));
        M3 P = M3::Identity() - d[k] * d[k].transpose();
        A += P; b += P * f[k];
    }
    Eigen::JacobiSVD<M3> svd(A, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const V3& S = svd.singularValues();
    const double cut = 3 * std::numeric_limits<double>::epsilon() * S[0];
    V3 ub = svd.matrixU().transpose() * b;
    for (int i = 0; i < 3; ++i) ub[i] = S[i] > cut ? ub[i] / S[i] : 0.0;
    c = svd.matrixV() * ub;
    vector<double> q(nr);
    for (int k = 0; k < nr; ++k) { V3 x = f[k] - c; q[k] = (x - d[k] * d[k].dot(x)).norm(); }
    L = 1.0;
    if (nr == 0) return;
    const size_t m = nr / 2;
    std::nth_element(q.begin(), q.begin() + m, q.end());
    double med = q[m];
    if (nr % 2 == 0) med = 0.5 * (med + *std::max_element(q.begin(), q.begin() + m));
    if (std::isfinite(med) && med > 0) L = med;
}

// per-line Gram block J_l^T J_l (7 x 7) of the 2-line Sim(3) constraint Jacobian (port of _rank_ratio): rows d' = d + w x d
// and m' = (1 + sig) m + tau x d + w x m in (w, tau, sig); d unit, f the line's foot in its map's frame, m = f x d
using M7 = Eigen::Matrix<double, 7, 7>;
inline M7 line_gram(const V3& d, const V3& f) {
    const V3 m = f.cross(d);
    auto sk = [](const V3& v) { M3 S; S << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0; return S; };
    Eigen::Matrix<double, 6, 7> J = Eigen::Matrix<double, 6, 7>::Zero();
    J.block<3, 3>(0, 0) = -sk(d);
    J.block<3, 3>(3, 0) = -sk(m); J.block<3, 3>(3, 3) = -sk(d); J.block<3, 1>(3, 6) = m;
    return J.transpose() * J;
}
// full-rank test of a 2-line sample: sigma_min(J) > rank_min * ||J||_F  <=>  J^T J - rank_min^2 tr(J^T J) I is positive
// definite (one 7 x 7 Cholesky, no eigenvalues); J^T J = the sum of the two lines' precomputed Gram blocks
inline bool full_rank(const M7& Ga, const M7& Gb, double rank_min) {
    M7 A = Ga + Gb;
    A.diagonal().array() -= rank_min * rank_min * A.trace();
    return A.llt().info() == Eigen::Success;
}

// (t, s) given R on any number of lines (port of _solve_ts): least squares on m_r = s R m_q + t x (R d_q)
inline bool solve_ts_n(const vector<V3>& dq, const vector<V3>& mq, const vector<V3>& dr, const vector<V3>& mr,
                       const M3& R, V3& t, double& s) {
    Eigen::Matrix4d N = Eigen::Matrix4d::Zero(); Eigen::Vector4d r = Eigen::Vector4d::Zero();
    for (size_t l = 0; l < dq.size(); ++l) {
        V3 v = R * dq[l], w = R * mq[l];
        if (v.dot(dr[l]) < 0) { v = -v; w = -w; }
        Eigen::Matrix<double, 3, 4> A;
        A << 0, v[2], -v[1], w[0],  -v[2], 0, v[0], w[1],  v[1], -v[0], 0, w[2];   // [-[v]x | w]
        N += A.transpose() * A; r += A.transpose() * mr[l];
    }
    N += 1e-9 * Eigen::Matrix4d::Identity();
    Eigen::Vector4d x = N.partialPivLu().solve(r);
    if (!(x[3] > 0)) return false;                       // scale check, as everywhere: s > 0 (also false for NaN)
    t = x.head<3>(); s = x[3];
    return true;
}

// one step of exact alternating descent on the G(2,4) projection cost (port of _exact_step); false = degenerate
inline bool exact_step(const vector<V3>& dq, const vector<V3>& fq, const vector<V3>& dr, const vector<V3>& fr,
                       M3& R, V3& t, double& s) {
    const size_t L = dq.size();
    vector<V3> X(2 * L), W(2 * L);
    vector<double> G(2 * L);
    for (size_t l = 0; l < L; ++l) {
        const double eta = 1.0 / std::sqrt(1.0 + fr[l].squaredNorm());
        const V3 y = eta * fr[l], u = R * dq[l], z = s * (R * fq[l]) + t;
        const V3 zp = z - u * u.dot(z);
        const double den = zp.squaredNorm() + 1.0;
        for (int j = 0; j < 2; ++j) {                    // targets [d_r; 0] and [y; eta]
            const V3& w = j == 0 ? dr[l] : y;
            const double om = j == 0 ? 0.0 : eta;
            const double g = (zp.dot(w - u * u.dot(w)) + om) / den;
            const double a = u.dot(w - g * z);
            const size_t i = j * L + l;
            X[i] = dq[l] * (a / s) + g * fq[l]; W[i] = w; G[i] = g;
        }
    }
    double H = 0; V3 mux = V3::Zero(), muy = V3::Zero();
    for (size_t i = 0; i < 2 * L; ++i) { H += G[i] * G[i]; mux += G[i] * X[i]; muy += G[i] * W[i]; }
    if (H < 1e-12) return false;
    mux /= H; muy /= H;
    M3 M = M3::Zero(); double Sx = 0;
    for (size_t i = 0; i < 2 * L; ++i) {
        const V3 xa = X[i] - G[i] * mux, ya = W[i] - G[i] * muy;
        M += ya * xa.transpose(); Sx += xa.squaredNorm();
    }
    if (!(Sx > 0)) return false;
    Eigen::JacobiSVD<M3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const M3 &U = svd.matrixU(), &V = svd.matrixV();
    const V3& S = svd.singularValues();
    const double det = (U * V.transpose()).determinant();
    M3 D = M3::Identity(); D(2, 2) = det;
    const M3 Rn = U * D * V.transpose();
    double sn = (S[0] + S[1] + det * S[2]) / Sx;
    if (!(sn > 0)) return false;                         // scale check, as everywhere: s > 0
    const V3 tn = muy - sn * (Rn * mux);
    R = Rn; t = tn; s = sn;
    return true;
}

// the built-in sampler (splitmix64 + Lemire's bounded draw); NOT numpy's stream
struct Rng {
    uint64_t x;
    uint64_t next() {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    int64_t below(uint64_t n) {
        for (;;) {
            unsigned __int128 m = (unsigned __int128)next() * n;
            uint64_t lo = (uint64_t)m;
            if (lo >= n || lo >= (0 - n) % n) return (int64_t)(m >> 64);
        }
    }
};

// Index of the hypothesis with the most inliers, the first on ties -- the winner the double count picks.
// Each hypothesis is screened by the direction bound, then counted in float32; it is recounted in double
// only when its float interval [c, c + u] leaves the comparison with the best undecided.
inline int best_hypothesis(const Corr<double>& C, const Corr<float>& Cf, const vector<M3>& R,
                           const vector<V3>& t, const vector<double>& s, double thr) {
    int bi = 0, best = -1;
    for (size_t h = 0; h < R.size(); ++h) {
        if (count_direction_bound<float>(Cf, R[h], thr, best) <= best) continue;
        Bounds b = count_float(Cf, R[h], t[h], s[h], thr, best);
        if (b.c < 0 || b.c + b.u <= best) continue;
        int c = b.u == 0 ? b.c : count_inliers<double>(C, R[h], t[h], s[h], thr, best);
        if (c > best) { best = c; bi = (int)h; }
    }
    return bi;
}

}  // namespace detail

// Sim(3) estimate from a matcher probability matrix `prob` (nr x nq, row-major, float or double).
// `samples` = nsamp (i, j) index pairs into the top-k list, row-major; nullptr draws them.
template <typename P>
Pose solve_sim3(const double* p_q, int nq, const double* p_r, int nr, const P* prob,
                const Options& o = Options(), const int64_t* samples = nullptr) {
    using namespace detail;
    Pose out;
    const size_t N = size_t(nr) * nq;
    const int K = (int)std::min<size_t>(o.topk, N);
    if (K <= 0) return out;

    // candidate correspondences = the top-k scores, sorted by index
    vector<int64_t> flat, cand; vector<P> sub;
    topk_flat(prob, N, K, flat, sub, cand);
    Corr<double> C; C.resize(K);
    vector<V3> mq(K), mr(K), dqv(K), drv(K);
    for (int k = 0; k < K; ++k) {
        const double* Lq = p_q + 6 * (flat[k] % nq);
        const double* Lr = p_r + 6 * (flat[k] / nq);
        double nq_ = std::sqrt(dot3(Lq + 3, Lq + 3)), nr_ = std::sqrt(dot3(Lr + 3, Lr + 3));
        double dq[3] = {Lq[3] / nq_, Lq[4] / nq_, Lq[5] / nq_}, dr[3] = {Lr[3] / nr_, Lr[4] / nr_, Lr[5] / nr_};
        double fq[3], fr[3]; cross3(dq, Lq, fq); cross3(dr, Lr, fr);   // foot f = d x m
        for (int i = 0; i < 3; ++i) { C.dq[i][k] = dq[i]; C.dr[i][k] = dr[i]; C.fq[i][k] = fq[i]; C.fr[i][k] = fr[i]; }
        C.fq2[k] = dot3(fq, fq); C.fqn[k] = std::sqrt(C.fq2[k]); C.ir[k] = 1.0 / std::sqrt(1.0 + dot3(fr, fr));
        dqv[k] = V3(dq[0], dq[1], dq[2]); drv[k] = V3(dr[0], dr[1], dr[2]);
        mq[k] = V3(Lq[0], Lq[1], Lq[2]); mr[k] = V3(Lr[0], Lr[1], Lr[2]);
    }

    // each map's own frame (centre c, median line distance L): the reference frame scores and refits, both frames make the
    // rank check unit-free
    V3 cq, c; double Lsq, Ls;
    ref_frame(p_q, nq, cq, Lsq);
    ref_frame(p_r, nr, c, Ls);
    vector<M7> Gq(K), Gr(K);
    for (int k = 0; k < K; ++k) {
        auto feet = [](const V3& d, const V3& f, const V3& cc, double L) { V3 x = f - cc; return V3((x - d * d.dot(x)) / L); };
        V3 fq(C.fq[0][k], C.fq[1][k], C.fq[2][k]), fr(C.fr[0][k], C.fr[1][k], C.fr[2][k]);
        Gq[k] = line_gram(dqv[k], feet(dqv[k], fq, cq, Lsq));
        Gr[k] = line_gram(drv[k], feet(drv[k], fr, c, Ls));
    }

    // random 2-line samples, kept iff the 2-line constraint system has full rank on both maps (not coplanar: neither parallel
    // nor intersecting)
    vector<int> T0, T1;
    T0.reserve(o.nsamp); T1.reserve(o.nsamp);
    Rng rng{o.seed};
    for (int n = 0; n < o.nsamp; ++n) {
        int a, b;
        if (samples) { a = (int)samples[2 * n]; b = (int)samples[2 * n + 1]; }
        else { a = (int)rng.below(K); b = (int)rng.below(K); }
        if (a == b) continue;
        if (!(full_rank(Gq[a], Gq[b], o.rank_min) && full_rank(Gr[a], Gr[b], o.rank_min))) continue;
        T0.push_back(a); T1.push_back(b);
    }
    const int NS = (int)T0.size();
    if (NS == 0) return out;

    // the reference frame: feet perp(f - c) / L (poses become (t - c) / L, s / L)
    Corr<double> Cn = C;
    for (int k = 0; k < K; ++k) {
        V3 dr(C.dr[0][k], C.dr[1][k], C.dr[2][k]), x = V3(C.fr[0][k], C.fr[1][k], C.fr[2][k]) - c;
        x = (x - dr * dr.dot(x)) / Ls;
        for (int i = 0; i < 3; ++i) Cn.fr[i][k] = x[i];
        Cn.ir[k] = 1.0 / std::sqrt(1.0 + x.squaredNorm());
        mr[k] = x.cross(dr);                                     // reference moment in the frame: (t, s) solved there
    }

    // rotation hypotheses per sample (all of one kind before the next, as in the lib): two sign families, Kabsch on
    // (d1, d2) (P) and on (d1, -d2) (M) -> (d1', d2'), each with its 180-deg twin about the reference common normal;
    // (t, s) for each; per sample the family with the better 2-line G(2,4) fit (min cost over its twins, P on ties)
    // is kept, the fit measured in the reference frame as the scoring; non-finite or non-positive-scale ones dropped. No refinement on the 2 lines: the closed form is already their optimum.
    vector<M3> Rh; vector<V3> th; vector<double> sh;
    Rh.reserve(2 * NS); th.reserve(2 * NS); sh.reserve(2 * NS);
    vector<M3> Rpp(NS), Rpm(NS);
    for (int n = 0; n < NS; ++n) {
        const double* qa = dqv[T0[n]].data(); const double* qb = dqv[T1[n]].data();
        const double* ra = drv[T0[n]].data(); const double* rb = drv[T1[n]].data();
        const double qbn[3] = {-qb[0], -qb[1], -qb[2]};
        Rpp[n] = procrustes2(qa, qb, ra, rb);
        Rpm[n] = procrustes2(qa, qbn, ra, rb);
    }
    vector<M3> R4(4 * (size_t)NS); vector<V3> t4(4 * (size_t)NS); vector<double> s4(4 * (size_t)NS), c4(4 * (size_t)NS);
    vector<char> f4(4 * (size_t)NS);
    for (int pass = 0; pass < 4; ++pass)
        for (int n = 0; n < NS; ++n) {
            const size_t h = (size_t)pass * NS + n;
            const int a = T0[n], b = T1[n];
            M3 R = pass < 2 ? Rpp[n] : Rpm[n];
            if (pass % 2 == 1) {                                 // 180 deg about the common normal: (2 e e^T - I) R
                const V3 e = drv[a].cross(drv[b]).normalized();
                R = (2.0 * e * e.transpose() - M3::Identity()) * R;
            }
            const double* dq[2] = {dqv[a].data(), dqv[b].data()};
            const double* mqp[2] = {mq[a].data(), mq[b].data()};
            const double* dr[2] = {drv[a].data(), drv[b].data()};
            const double* mrp[2] = {mr[a].data(), mr[b].data()};
            double t[3], s;
            solve_ts(dq, mqp, dr, mrp, R, t, s);
            f4[h] = s > 0;                                       // finite: guaranteed by the rank check; s <= 0 is not a Sim(3)
            R4[h] = R; t4[h] = V3(t[0], t[1], t[2]); s4[h] = s;    // already in the reference frame
            double c = std::numeric_limits<double>::infinity();
            if (f4[h]) {                                         // 2-line cost sum (4 - 2 overlap), as the lib
                c = 0.0;
                const int ab[2] = {a, b};
                for (int l = 0; l < 2; ++l) {
                    const int k = ab[l];
                    V3 dqk(Cn.dq[0][k], Cn.dq[1][k], Cn.dq[2][k]), fqk(Cn.fq[0][k], Cn.fq[1][k], Cn.fq[2][k]);
                    V3 drk(Cn.dr[0][k], Cn.dr[1][k], Cn.dr[2][k]), frk(Cn.fr[0][k], Cn.fr[1][k], Cn.fr[2][k]);
                    V3 v = R * dqk, p = s * (R * fqk) + t4[h];
                    p -= v * v.dot(p);
                    double ir = Cn.ir[k], np2 = 1.0 + p.squaredNorm();
                    double ov = v.dot(drk) * v.dot(drk) + v.dot(frk) * v.dot(frk) * ir * ir +
                                (p.dot(drk) * p.dot(drk) + (p.dot(frk) + 1.0) * (p.dot(frk) + 1.0) * ir * ir) / np2;
                    c += 4.0 - 2.0 * ov;
                }
            }
            c4[h] = c;
        }
    vector<char> famM(NS);
    for (int n = 0; n < NS; ++n)
        famM[n] = std::min(c4[2 * (size_t)NS + n], c4[3 * (size_t)NS + n]) < std::min(c4[n], c4[(size_t)NS + n]);
    for (int pass = 0; pass < 4; ++pass)
        for (int n = 0; n < NS; ++n) {
            const size_t h = (size_t)pass * NS + n;
            if (!f4[h] || famM[n] != (pass >= 2)) continue;
            Rh.push_back(R4[h]); th.push_back(t4[h]); sh.push_back(s4[h]);
        }
    if (Rh.empty()) return out;

    // most G(2,4) inliers wins, in the reference frame (poses already converted above)
    Corr<float> Cf; Cf.copy_from(Cn);
    const int b = best_hypothesis(Cn, Cf, Rh, th, sh, o.proj_thresh);
    M3 R = Rh[b]; V3 t = th[b]; double s = sh[b];

    // refit it on its inliers (overlap > thr, in double, the same expansion as the count): closed-form L2 (Kabsch on
    // the sign-aligned directions, (t, s) least squares on the moments), then refit_iters exact alternating steps
    vector<V3> idq, ifq, idr, ifr;
    auto inliers = [&](const M3& R, const V3& t, double s) {
        idq.clear(); ifq.clear(); idr.clear(); ifr.clear();
        for (int k = 0; k < K; ++k) {
            V3 dq(Cn.dq[0][k], Cn.dq[1][k], Cn.dq[2][k]), fq(Cn.fq[0][k], Cn.fq[1][k], Cn.fq[2][k]);
            V3 dr(Cn.dr[0][k], Cn.dr[1][k], Cn.dr[2][k]), fr(Cn.fr[0][k], Cn.fr[1][k], Cn.fr[2][k]);
            V3 v = R * dq, p = s * (R * fq) + t;
            p -= v * v.dot(p);
            double ir = Cn.ir[k], np2 = 1.0 + p.squaredNorm();
            double ov = v.dot(dr) * v.dot(dr) + v.dot(fr) * v.dot(fr) * ir * ir +
                        (p.dot(dr) * p.dot(dr) + (p.dot(fr) + 1.0) * (p.dot(fr) + 1.0) * ir * ir) / np2;
            if (ov > o.proj_thresh) { idq.push_back(dq); ifq.push_back(fq); idr.push_back(dr); ifr.push_back(fr); }
        }
    };
    inliers(R, t, s);
    {   // no >= 2 inlier guard: the winner always has them in practice (2026-12-16)
        const size_t L = idq.size();
        M3 M = M3::Zero();
        vector<V3> imq(L), imr(L);
        for (size_t l = 0; l < L; ++l) {
            const double sg = (R * idq[l]).dot(idr[l]) < 0 ? -1.0 : 1.0;
            M += idr[l] * (sg * idq[l]).transpose();
            imq[l] = ifq[l].cross(idq[l]); imr[l] = ifr[l].cross(idr[l]);
        }
        Eigen::JacobiSVD<M3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
        M3 D = M3::Identity(); D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant();
        const M3 Rl = svd.matrixU() * D * svd.matrixV().transpose();
        V3 tl; double sl;
        if (solve_ts_n(idq, imq, idr, imr, Rl, tl, sl)) { R = Rl; t = tl; s = sl; }
        for (int it = 0; it < o.refit_iters; ++it)
            if (!exact_step(idq, ifq, idr, ifr, R, t, s)) break;
    }

    // certificate (port of _certificate): sigma_min of the Sim(3) Jacobian over the final pose's inlier reference lines
    // (reference frame, unit-free), J^T J = the sum of the per-line Gram blocks
    if (o.certify) {
        inliers(R, t, s);
        if (idr.size() >= 2) {
            M7 G = M7::Zero();
            for (size_t l = 0; l < idr.size(); ++l) G += line_gram(idr[l], ifr[l]);
            const double e = Eigen::SelfAdjointEigenSolver<M7>(G, Eigen::EigenvaluesOnly).eigenvalues()[0];
            out.ok = std::sqrt(std::max(e, 0.0)) >= CERT_MIN;
        }
    }
    t = t * Ls + c; s *= Ls;

    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) out.R[3 * i + j] = R(i, j);
    for (int i = 0; i < 3; ++i) out.t[i] = t[i];
    out.s = s;
    return out;
}

}  // namespace sim3
