"""
Sim(3) registration of two Plücker line maps from matcher correspondences.

    from lib.sim3_solver import solve_sim3
    R, t, s = solve_sim3(p_q, p_r, prob)                    # p_q (Nq,6), p_r (Nr,6) as [m; d]; prob (Nr, Nq)
    R, t, s, ok = solve_sim3(p_q, p_r, prob, certify=True)  # ok = False -> the pose is not pinned down, reject it

The result maps query lines onto reference lines:  d_r = R d_q,  m_r = s R m_q + t x d_r.

1. candidates = the top-k matcher scores;  2. random skew 2-line samples;  3. two sign families x twin, s > 0 kept (= one family,
2 hypotheses);  4. most G(2,4) inliers wins;  5. refit: closed-form L2 on its inliers, then refit_iters rounds of
(re-collect the inliers under the current pose, one exact G(2,4) step).
Steps 3-5 work in the REFERENCE frame: positions from the reference map's least-squares centre c (the point closest to all
its lines) divided by L = the median distance of its lines from c, so the inlier threshold means the same at every scene
size.  The C++ port (cpp/sim3_solver.hpp) is the same algorithm.
"""
import numpy as np

PAR2 = 1e-18          # a 2-line sample is parallel iff |d1 x d2|^2 <= PAR2 (rotation undefined)
SKEW_H = 1e-9         # ... and intersecting iff its line distance |d1.m2 + d2.m1| / |d1 x d2| <= SKEW_H (map frame units)
SKEW_ROUNDS = 4       # samples are drawn in rounds of nsamp until nsamp skew pairs (at most this many rounds)

CERT_MIN = 2.1   # certificate threshold on sigma_min (2026-12-17; real v156 cells: 2/2905 strict solves flagged, 44% of failures)

def _dir_foot(L):
    """Plücker [m; d] (..., 6) -> unit direction d and foot point f = d x m."""
    d = L[..., 3:] / np.linalg.norm(L[..., 3:], axis=-1, keepdims=True)
    return d, np.cross(d, L[..., :3])


def _dot(a, b):
    return (a * b).sum(-1)


def _outer9(xs, ys):
    """[x_k^T R y_k for each pair (x, y)] = R.reshape(9) @ this: (9, sum of K)."""
    return np.concatenate([(x[:, :, None] * y[:, None, :]).reshape(len(x), 9).T for x, y in zip(xs, ys)], 1)


def _overlap(R, t, s, dq, fq, dr, fr):
    """G(2,4) overlap ||Yq^T Yr||_F^2 of the query lines under x -> s R x + t with the reference lines, Y = orthonormal basis
    of span{[d; 0], [f; 1]}.  2 when the lines coincide; the projection distance is ||Pq - Pr||_F^2 = 4 - 2 overlap.
    R (H, 3, 3), t (H, 3), s (H,); lines (K, 3) shared by all poses or (H, K, 3) per pose -> (H, K).  Expanded as in the
    C++ port: v = R dq, w = R fq, transformed foot p = s w + t - v (v.t)  (dq . fq = 0),
    overlap = (v.dr)^2 + ((v.fr)^2 + (p.fr + 1)^2 / (1 + |p|^2)) ir^2 + (p.dr)^2 / (1 + |p|^2),  ir^2 = 1 / (1 + |fr|^2)."""
    if dq.ndim == 2:     # lines shared by all poses: every term is a bilinear form x^T R y or (R^T t).y -> matrix products
        u = np.einsum('hij,hi->hj', R, t)
        B = R.reshape(len(R), 9) @ _outer9([dr, fr, dr, fr], [dq, dq, fq, fq])
        dd, df, wd, wf = np.split(B, 4, axis=1)
        a, wt = u @ dq.T, u @ fq.T
        td, tf = t @ dr.T, t @ fr.T
        tt = _dot(t, t)[:, None]
    else:                # per-pose lines (H, K, 3)
        Rt = np.swapaxes(R, 1, 2)
        v, w, t = dq @ Rt, fq @ Rt, t[:, None]
        a, wt, dd, df, wd, wf = _dot(v, t), _dot(w, t), _dot(v, dr), _dot(v, fr), _dot(w, dr), _dot(w, fr)
        td, tf, tt = _dot(t, dr), _dot(t, fr), _dot(t, t)
    s = s[:, None]
    pd = s * wd + td - a * dd
    pf = s * wf + tf - a * df
    np2 = 1.0 + tt + s * s * _dot(fq, fq) + 2.0 * s * wt - a * a
    return dd * dd + pd * pd / np2 + (df * df + (pf + 1.0) ** 2 / np2) / (1.0 + _dot(fr, fr))


def _inliers(R, t, s, dq, fq, dr, fr, thr):
    return _overlap(R[None], t[None], np.array([s]), dq, fq, dr, fr)[0] > thr


def _best_hypothesis(R, t, s, dq, fq, dr, fr, thr, chunk=512, block=100):
    """Index of the pose with the most inliers (overlap > thr); the first on ties.  Counted over blocks of lines; a pose
    whose count cannot exceed the best so far is dropped (exact: a later pose that can only tie never wins)."""
    K, best_n, best_i = len(dq), -1, 0
    for lo in range(0, len(R), chunk):
        idx = np.arange(lo, min(lo + chunk, len(R)))
        n = np.zeros(len(idx), int)
        for k in range(0, K, block):
            ks = slice(k, k + block)
            n += (_overlap(R[idx], t[idx], s[idx], dq[ks], fq[ks], dr[ks], fr[ks]) > thr).sum(1)
            alive = n + max(K - k - block, 0) > best_n
            idx, n = idx[alive], n[alive]
            if len(idx) == 0:
                break
        if len(idx) and n.max() > best_n:
            best_n, best_i = n.max(), idx[n.argmax()]
    return int(best_i)


def _skew(v):
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = np.zeros_like(x)
    return np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)


def _jacobian(d, m):
    """Per-line 6 x 7 Jacobian of the Sim(3) line constraints (d' = d + w x d, m' = (1 + sig) m + tau x d + w x m) in
    (w, tau, sig): (..., 3) unit directions and moments -> (..., 6, 7)."""
    z1, z3 = np.zeros(d.shape + (1,)), np.zeros(d.shape + (3,))
    return np.concatenate([np.concatenate([-_skew(d), z3, z1], -1),
                           np.concatenate([-_skew(m), -_skew(d), m[..., None]], -1)], -2)


def _certificate(d, f):
    """sigma_min of the 7-DOF Sim(3) Jacobian over a pose's inlier reference lines (unit d, frame feet f; unit-free).  Small =
    the inliers do not pin the pose down (parallel: slide / spin about d; coplanar or concurrent: scale free; too few).
    Table and study summary: baselines/solver/README.md (parent repo)."""
    if len(d) < 2:
        return 0.0
    J = _jacobian(d, np.cross(f, d)).reshape(-1, 7)
    return float(np.sqrt(max(np.linalg.eigvalsh(J.T @ J)[0], 0.0)))


def _procrustes(Dq, Dr):
    """Rotations best mapping directions Dq onto Dr (Kabsch): (n, L, 3) -> (n, 3, 3)."""
    U, _, Vt = np.linalg.svd(np.einsum('nli,nlj->nij', Dr, Dq))
    D = np.tile(np.eye(3), (len(U), 1, 1))
    D[:, 2, 2] = np.linalg.det(U @ Vt)
    return U @ D @ Vt


def _solve_ts(dq, mq, dr, mr, R):
    """(t, s) given R (n, 3, 3), lines (n, L, 3), by least squares on m_r = s R m_q + t x (R d_q), per-line sign-aligned;
    s is not clamped (s <= 0 = invalid, the caller drops it)."""
    v = np.einsum('nij,nlj->nli', R, dq)
    w = np.einsum('nij,nlj->nli', R, mq)
    sg = np.where(_dot(v, dr)[..., None] < 0, -1.0, 1.0)
    v, w = v * sg, w * sg
    n, L = dq.shape[:2]
    A = np.concatenate([-_skew(v), w[..., None]], -1).reshape(n, 3 * L, 4)   # t x v = -[v]_x t
    At = np.swapaxes(A, 1, 2)
    x = np.linalg.solve(At @ A + 1e-9 * np.eye(4), At @ mr.reshape(n, 3 * L, 1))[..., 0]
    return x[:, :3], x[:, 3]


def _frame_feet(d, f, c, L):
    """Feet of lines (unit d, any foot f) in the frame (c, L): perp(f - c) / L."""
    x = f - c
    return (x - d * _dot(x, d)[:, None]) / L


def _frame(d, f):
    """Frame of a map (unit directions d, feet f): c = the point closest to all its lines (least squares), L = the median
    distance of its lines from c (1 if degenerate)."""
    P = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    c = np.linalg.lstsq(P.sum(0), np.einsum('nij,nj->i', P, f), rcond=None)[0]
    L = float(np.median(np.linalg.norm(_frame_feet(d, f, c, 1.0), axis=-1)))
    return c, (L if np.isfinite(L) and L > 0 else 1.0)


def _exact_step(dq, fq, dr, fr, R, t, s):
    """One step of exact alternating descent on the G(2,4) projection cost sum_l (4 - 2 overlap_l) -> (R, t, s), or None if
    degenerate.  Block 1: for each reference basis vector w ([d_r; 0] and the spatial part y of [f_r; 1] / n) its closest
    point a [u; 0] + g [z; 1] on the transformed query line's span (u = R d_q, z = s R f_q + t), in closed form; block 2:
    the g-weighted similarity Procrustes of those points.  Monotone on the exact cost; the true pose is a fixed point."""
    eta = 1.0 / np.sqrt(1.0 + _dot(fr, fr))
    u = dq @ R.T
    z = s * (fq @ R.T) + t
    perp = lambda a: a - u * _dot(u, a)[:, None]
    zp = perp(z)
    den = _dot(zp, zp) + 1.0
    X, W, G = [], [], []
    for w, om in ((dr, 0.0), (eta[:, None] * fr, eta)):
        g = (_dot(zp, perp(w)) + om) / den
        a = _dot(u, w - g[:, None] * z)
        X.append(dq * (a / s)[:, None] + g[:, None] * fq); W.append(w); G.append(g)
    X, W, G = np.concatenate(X), np.concatenate(W), np.concatenate(G)
    H = _dot(G, G)
    if H < 1e-12:
        return None
    mux, muy = G @ X / H, G @ W / H
    xa, ya = X - G[:, None] * mux, W - G[:, None] * muy
    U, S, Vt = np.linalg.svd(ya.T @ xa)
    D = np.array([1.0, 1.0, np.linalg.det(U @ Vt)])
    Sx = (xa * xa).sum()
    if Sx <= 0:
        return None
    Rn = (U * D) @ Vt
    sn = float(S @ D / Sx)
    if not sn > 0:                               # scale check, as everywhere: s > 0
        return None
    return Rn, muy - sn * Rn @ mux, sn


def _refit(dq, fq, dr, fr, R, t, s, iters):
    """Re-solve a pose on its inliers (lines given already restricted to them): closed-form L2 (Kabsch on the sign-aligned
    directions, then (t, s) least squares on the moments), then `iters` exact alternating steps on G(2,4)."""
    sg = np.where(_dot(dq @ R.T, dr) < 0, -1.0, 1.0)[:, None]
    Rl = _procrustes((dq * sg)[None], dr[None])
    tl, sl = _solve_ts(dq[None], np.cross(fq, dq)[None], dr[None], np.cross(fr, dr)[None], Rl)
    if sl[0] > 0:                                # scale check, as everywhere: s > 0 (also False for NaN)
        R, t, s = Rl[0], tl[0], float(sl[0])
    for _ in range(iters):
        step = _exact_step(dq, fq, dr, fr, R, t, s)
        if step is None:
            break
        R, t, s = step
    return R, t, float(s)


def _is_skew(d, f, T):
    """2-line samples T (n, 2) of one map that are SKEW: not parallel and not intersecting (d unit, f feet in the map's frame)."""
    a, b = T[:, 0], T[:, 1]
    c2 = _dot(*(2 * [np.cross(d[a], d[b])]))
    w = np.abs(_dot(d[a], np.cross(f[b], d[b])) + _dot(d[b], np.cross(f[a], d[a])))      # reciprocal product d1.m2 + d2.m1
    return (a != b) & (c2 > PAR2) & (w > SKEW_H * np.sqrt(np.maximum(c2, PAR2)))


def _samples(dq, fq, dr, fr, k, nsamp, seed):
    """nsamp skew 2-line samples: numpy default_rng(seed) draws rounds of (nsamp, 2) candidate indices, the skew pairs (on
    both maps) are kept in draw order, until nsamp (at most SKEW_ROUNDS rounds; registration.py hands the C++ port the same
    SKEW_ROUNDS * nsamp draws, which it filters identically)."""
    rng, out, n = np.random.default_rng(seed), [], 0
    for _ in range(SKEW_ROUNDS):
        T = rng.integers(0, k, (nsamp, 2))
        T = T[_is_skew(dq, fq, T) & _is_skew(dr, fr, T)]
        out.append(T); n += len(T)
        if n >= nsamp:
            break
    return np.concatenate(out)[:nsamp]


def solve_sim3(p_q, p_r, prob, topk=600, nsamp=3000, proj_thresh=1.97, seed=0, refit_iters=2, certify=False):
    """Sim(3) estimate (R, t, s) from a matcher probability matrix, in the caller's frame.  certify=True returns
    (R, t, s, ok) instead: ok = sigma_min of the Sim(3) Jacobian over the pose's inliers >= CERT_MIN (the pose is unchanged;
    ok False = the inliers do not determine it, reject)."""
    fail = (np.eye(3), np.zeros(3), 1.0) + ((False,) if certify else ())

    # 1. candidate correspondences = the top-k scores, sorted by index
    k = min(topk, prob.size)
    ir, iq = np.divmod(np.sort(np.argpartition(prob.ravel(), -k)[-k:]), prob.shape[1])
    Lq = p_q[iq].astype(float)
    dq, fq = _dir_foot(Lq)
    dr, fr = _dir_foot(p_r[ir].astype(float))
    cq, Lsq = _frame(*_dir_foot(np.asarray(p_q, float)))
    c, Ls = _frame(*_dir_foot(np.asarray(p_r, float)))
    fr = _frame_feet(dr, fr, c, Ls)                               # reference lines in the reference frame from here on

    # 2. nsamp random SKEW 2-line samples (each map in its own frame): parallel pairs have no rotation, intersecting ones no scale.
    #    Drawn until there are nsamp, so degenerate pairs cost no budget.
    T = _samples(dq, _frame_feet(dq, fq, cq, Lsq), dr, fr, k, nsamp, seed)
    if len(T) == 0:
        return fail

    # 3. hypotheses: two sign families, Kabsch on (d1, d2) (P) and on (d1, -d2) (M), each with its 180-deg twin about the
    #    reference lines' common normal (it maps each line onto itself, reversed), then (t, s); only s > 0 is kept.  That
    #    alone picks the family: for skew lines the reciprocal product w = d1.m2 + d2.m1 scales by s under a similarity, and
    #    flipping one line negates it, so the wrong family needs s < 0 (2026-12-17: one family left on every one of 266k
    #    samples, oracle and real).
    D = dq[T]
    Rp = _procrustes(D, dr[T])
    Rm = _procrustes(D * np.array([1.0, -1.0])[None, :, None], dr[T])
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    F = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    R = np.concatenate([Rp, F @ Rp, Rm, F @ Rm])
    TT = np.tile(T, (4, 1))
    t, s = _solve_ts(dq[TT], Lq[TT, :3], dr[TT], np.cross(fr, dr)[TT], R)    # finite: the (t, s) solve has a 1e-9 ridge
    ok = s > 0
    R, t, s = R[ok], t[ok], s[ok]
    if len(R) == 0:
        return fail

    # 4. most inliers wins;  5. refit on its inliers
    b = _best_hypothesis(R, t, s, dq, fq, dr, fr, proj_thresh)
    inl = _inliers(R[b], t[b], s[b], dq, fq, dr, fr, proj_thresh)
    R, t, s = _refit(dq[inl], fq[inl], dr[inl], fr[inl], R[b], t[b], float(s[b]), 0)       # closed-form L2 on the winner's inliers
    for _ in range(refit_iters):            # rounds: re-collect the inliers under the current pose, one exact step on them
        inl = _inliers(R, t, s, dq, fq, dr, fr, proj_thresh)
        step = _exact_step(dq[inl], fq[inl], dr[inl], fr[inl], R, t, s) if inl.sum() >= 2 else None
        if step is None:
            break
        R, t, s = step
    out = (R, t * Ls + c, s * Ls)
    if certify:
        inl = _inliers(R, t, s, dq, fq, dr, fr, proj_thresh)
        out += (_certificate(dr[inl], fr[inl]) >= CERT_MIN,)
    return out
