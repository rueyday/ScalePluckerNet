"""synthetic_gen.py -- the synthetic training-pair generators (fsp5, fsp8, fsp9, fsp10) in one file (2026-11-06).

    python synthetic_gen.py fsp8  --name synthetic_fsp8  --n_train 300000 --n_valid 3000 --workers 20
    python synthetic_gen.py fsp10 --smoke 300              # factor table + timing, nothing written (fsp8/9/10)

Merged from fullrange_sp5_gen.py, fsp8_gen.py, fsp9_gen.py and fsp10_gen.py (originals in the parent repo's
attic/generators_2026-11-06/).  Every generator draws the same random numbers in the same order as its original, so a
seed gives the same pairs (parity-checked on merge).  Output of every generator: plucker1 = REFERENCE,
plucker2 = QUERY, matches = [ref_idx; qry_idx], Plucker [m; d], pose identity (the encoder is exactly Sim(3)-invariant).

  fsp5   (2026-10-21, v102's data) two domains, 70% indoor / 30% space (+ opt-in outdoor), every axis log-uniform
         over a box bracketing that domain's real p10-p90 (810 ScanNet++ + 184 space pairs).  REFERENCE = creases of
         a scene (+ spurious on-face lines): indoor = room shell + boxes/prisms; space = the primitives real spacecraft
         are made of (CAD-labelled inventory: thin sheets 32%, boxes+prisms 27%, faceted cylinders + dishes 23%,
         booms + trusses 5%, detail 6%) with REPETITION (mirror pairs, arrays of 2-6) as a placement rule.
         QUERY = noisy duplicates of a visible subset of the creases (EDGE-VISIBILITY odds fitted on real pairs, VIS)
         sharing a correlated error plus jitter + on-surface texture + off-surface junk.  Knobs = FSP_* environment
         variables below (defaults reproduce fsp5).  Writes pickles (<name>_<split>/{matches,plucker1,...}.pkl).
         Lineage fsp1 -> fsp2 (relations) -> fsp4 (edge visibility) -> fsp5; older generators live in the parent
         repo's attic/generators_2026-10-23/.
  fsp8   (2026-10-30, the final method's data) ONE nuisance distribution for every scene type.  Ruey: a static split
         capped at 4000 lines covering indoor, space and outdoor, all features from one shared distribution "so the
         network doesn't categorize stuff", ranges WIDER than anything real, the centre moving freely.  Semantic3D is
         not modelled (a generalisation test).
           STRUCTURE  no scene types ("just randomly pick geometric primitives"): a random composition of primitives
                      drawn with replacement -- boxes, n-gon prisms, faceted cylinders, dishes/cones, seamed sheets,
                      trusses, booms, facade detail and cell grids on faces -- each mounted on a face of something
                      already placed or free, axis-aligned with a per-scene probability, sometimes repeated (array /
                      mirror); optionally an enclosing shell and/or a ground plane.
           NUISANCE   every factor of FSP8_FACTORS drawn independently per pair from one range: reference/query size,
                      shared-region centre (anywhere) and radius, observed fraction, length preference, duplicate
                      copies per edge in either map, direction and offset noise, cover, outlier shares and placement,
                      reference outlier type, drift.
           LABELS     identity UNION the benchmark rule (< 10 deg, both endpoints within perp, overlap > 0.3),
                      many-to-many.  Pairs with fewer than 30 labels are redrawn (the one deliberate coupling).
           CAP        uniform subsample of each cloud to the size grid, top value 4000; labels of dropped lines removed.
  fsp9   (2026-11-03, rejected with v115) fsp8 + the eight directions of the v114 failure analysis (memory
         project_next_synthetic_dataset; renders in evaluation/v114_failure_inspect/), all approved by Ruey:
           1 FEW LABELS      label floor drawn per pair, k_min ~ L(5, 30); MIN_LABELS 5.
           2 SMALL QUERIES   query budget q_budget ~ L(40, 14000) before outliers; the size grid gains 32 / 48 / 80.
           3 SLIVERS         region L(0.03, 2), observed U(0.03, 1), r_out up to 0.97 (labelled reference share ~1%).
           4 SYMMETRY        P_SYM of scenes a symmetric core (180 deg about the vertical or a horizontal axis, a mirror
                             plane, or a 3/4/6-fold rotation) plus a small asymmetric remainder -- the 180 deg flips.
           5 STRUCTURED      a share q_struct of the query outliers is a primitive composition the reference lacks,
             OUTLIERS        next to the shared region (fsp8's off-reference lines were isotropic junk).
           6 FRAGMENTS       each observed edge splits into ~frag ~ L(1, 6) pieces; cover_lo down to 0.05.
           7 FLAT            P_FLAT of scenes squashed along the vertical (optional shell); P_FACE of pairs observe a
                             single face with texture on it; junk share halved.
           8 OFF-CENTRE      region-centre odds ~ (distance from the scene centre)^(2 ctr_out).
  fsp10  (2026-11-05, v116's data, for fine-tuning v114) P_BASE = 40% plain fsp8 pairs + fsp9's generator with symmetry
         and single-face views off and every direction at reduced strength (FSP10).  Why (evaluation/fsp10_calib/,
         research/fullrange_sp/factor_diag.py): v115 barely learned fsp9 (train loss 35.3 -> 32.0 vs v113 31.7 -> 23.0)
         and lost general skill (fsp8 val 40.7 -> 25.9); structured outliers, off-centre regions and fragments were
         learnable, symmetric cores (9-10%), single-face views (7-8%) and < 30 labels (2%) were not.  fsp8 vs the
         current cells (calib_synth, p50): labels 334 vs 132 / 14 / 10 (ScanNet++ / space / Spires), query 1536 vs
         853 / 102 / 1032, query flatness 0.60 vs 0.36 / 0.38 / 0.19, query/ref length 1.45 vs 0.36 / 1.34 / 2.29.
  fsp11  (2026-11-06, v117's data) fsp8's factors + built-environment scenes; fsp12 (2026-11-07) fsp9's builder, full
         range, grid 3200 -- see their sections.
  fsp13  (2026-11-09) fsp11 + NEAR-TWIN scenes against the 180-deg flips (half of the scenes: one side + its 180-deg
         rotation about a vertical / horizontal / random axis, broken by dropped lines and unique clusters; full-range
         factors) -- see its section.
fsp8-13 write <out_dir>/<name>_{train,valid}/packed_v1 (what lib/dataloader.PairData reads; resumable shards, small
RAM) + factors.npz (every pair's drawn factors, for coverage checks).
"""
import argparse
import glob
import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent


# ══ fsp5 knobs (environment, read at import; defaults reproduce fsp5) ══════════════════════════════
_MIN_INLIERS = 20                         # pairs with fewer labelled matches are redrawn
_SIZE_GRID = np.array([64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 4608, 5120, 6144, 7168, 8000,
                       9216, 10000, 10240, 12288, 14336, 16384])
# QUERY size limit (2026-10-24, Ruey: train with up to 8000 query lines).  6000 = fsp5 as v101 saw it (query clouds
# then snapped to <= 4096); above 6000 the query snaps to a finer grid up to 8000 (4608 ... 8000).  The REFERENCE is always <= 4096
# (8000 x 8000 does not fit a 32 GB training step; synthetic references never exceed ~2000 lines).
QMAX = int(os.environ.get("FSP_QMAX", 6000))
_GMAX_Q, _GMAX_R = (16384 if QMAX > 8000 else 8000 if QMAX > 6000 else 4096), 4096
# LARGE SCENES (2026-10-27, Ruey: "bigger map").  Real Spires maps reach 17k query / 13k reference lines after merging
# (median 4.3k / 6.6k), while synthetic references never exceed ~2000 lines.  With probability FSP_BIG a pair draws its
# reference size from FSP_BIG_NR (log-uniform) and the scene builders scale up with it; FSP_RMAX caps the reference
# (default 4096 = unchanged).  A training step at 16384 x 16384 needs 15 GB once attention runs on the memory-efficient
# kernel (lib/model.py).  FSP_BIG=0 (default) reproduces the generator exactly.
BIG = float(os.environ.get("FSP_BIG", 0.0))
BIG_NR = tuple(float(x) for x in os.environ.get("FSP_BIG_NR", "4000,13000").split(","))
_GMAX_R = int(os.environ.get("FSP_RMAX", _GMAX_R))
# MERGED-PROTOCOL knobs (2026-10-25, Ruey: make synthetic space as large as real).  The benchmark merges near-duplicate
# lines before the matcher (parent repo data_prep/common/line_prep.py, merge first at the time), and measured AFTER merging real space is far bigger and
# denser than fsp5 (research/fullrange_sp/merged_prior.py: query 2300 vs 377 lines, ref 621 vs 378, 3.3 vs 1.4 query
# lines per matched ref edge).  Defaults reproduce fsp5 exactly.
#   FSP_MERGE=1           merge both maps (same settings as the benchmark), labels carried through the merge
#   FSP_SPACE_KEXP        exponent of the space part-count multiplier (fsp5 0.5); FSP_SPACE_CLIP scales its ceilings
#   FSP_SPACE_FR          space shared-edge fraction range "lo,hi" (fsp5 0.015,0.10)
#   FSP_SPACE_JIT         space duplicate jitter relative to the shared noise (fsp5 0.2: copies nearly identical)
MERGE = os.environ.get("FSP_MERGE", "0") == "1"
# FSP_SPARSE=1 (2026-10-29, Ruey: generate sparsely instead of merging -- conceptually the same): one observation per
# edge, i.e. no repeated copies of a shared crease (lam) and no space texture bundles, which is what the benchmark's
# merge collapses them into.  The query keeps the dense recipe's size (texture/junk budget), so only copies go.
# Use with FSP_MERGE=0: the merge was ~45% of a pair's generation time.
SPARSE = os.environ.get("FSP_SPARSE", "0") == "1"
SPACE_KEXP = float(os.environ.get("FSP_SPACE_KEXP", 0.5))
SPACE_CLIP = float(os.environ.get("FSP_SPACE_CLIP", 1.0))
SPACE_JIT = float(os.environ.get("FSP_SPACE_JIT", 0.2))
_FR = os.environ.get("FSP_SPACE_FR", "")
_FQ = os.environ.get("FSP_SPACE_FQ", "")              # space query inlier-fraction range (fsp5 0.08,0.50)
_NR = os.environ.get("FSP_SPACE_NR", "")              # space reference size range (fsp5 200,2000)
_rng = lambda s_, d: tuple(float(x) for x in s_.split(",")) if s_ else d
MIX = {"indoor": 0.7, "space": 0.3}
# OUTDOOR (2026-10-28, opt-in; 0 = fsp5 unchanged, bit-identical): share of pairs drawn from the outdoor domain, a
# college-quad site (Oxford Spires-like) whose facades carry irregular window grids, recessed double frames (the
# TLS "parallel doubles"), string courses and pilasters -- the parallel-line structure behind the measured Spires
# aliasing.  Ranges from the per-domain census (notes/primitive_dataset.md section 3, outdoor column).
OUTDOOR = float(os.environ.get("FSP_OUTDOOR", 0.0))
# FSP_OD=2 (2026-10-28, after v105 = noise on Spires): the v1 site was LESS learnable than real Spires (far-bin context
# AUC 0.524 vs real 0.645).  Measured on the MERGED reference (what the matcher sees): real keeps 32-45% of its lines
# through the benchmark merge, 62-71% of them singletons, 35-56% OBLIQUE; v1 keeps 2-10%, 4-13% oblique -- perfectly
# regular Manhattan facades collapse into a few hundred infinite lines.  v2: irregular facades (per-window jitter,
# varied sizes, sills/cornices, arched window heads, fewer pilasters), reference-only oblique clutter (trees, carved
# detail), less query junk, and outdoor pairs MERGED in the generator (training input = test input for this domain).
OD = int(os.environ.get("FSP_OD", 1))
# FSP_OD_POOL=<dir>: outdoor pairs are READ from a pre-generated pool (research/fullrange_sp/make_od_pool.py) instead of
# generated live -- a v2 pair takes ~1.4 s (merge of ~10k lines) vs ~0.1 s indoor/space, which made a 30%-outdoor
# epoch data-bound (~42 min vs ~15 GPU).  Indoor/space stay live; return_info calls still generate.
OD_POOL = os.environ.get("FSP_OD_POOL", "")
# FRAME MISMATCH (2026-10-29, Ruey: the centre/sigma jitter belongs in the data, not the model).  The encoder is exactly
# Sim(3)-invariant, so its frame (least-squares centre, sigma = median offset) only moves if a cloud's CONTENT differs.
# With probability FSP_FRAME an indoor/space pair becomes a LOCAL WALK, as every outdoor pair already is: shared creases
# in a ball of radius ~ FSP_FRAME_R (log-uniform, reference extent units) around a visibility-weighted centre, the
# query's texture and junk within 1.5 x that radius.  Measured centre gap |dc| / sigma_query (median [p10, p90]) and
# log(sigma_q / sigma_r): fsp5 indoor 0.11 [0.04, 0.28] / -0.09, real ScanNet++ 0.45 [0.19, 2.16] / -0.22 (RMS 0.47),
# real Spires submaps 2.0 / -0.92.  FSP_FRAME=0 (default) reproduces the generator exactly.
# FSP_FRAME_SPACE / FSP_FRAME_R_SPACE override the two for space (default: the same).
FRAME = float(os.environ.get("FSP_FRAME", 0.0))
FRAME_R = tuple(float(x) for x in os.environ.get("FSP_FRAME_R", "0.2,0.8").split(","))
FRAME_DOM = {"indoor": (FRAME, FRAME_R),
             "space": (float(os.environ.get("FSP_FRAME_SPACE", FRAME)),
                       tuple(float(x) for x in os.environ.get("FSP_FRAME_R_SPACE", ",".join(map(str, FRAME_R))).split(",")))}
_POOL_FILES, _POOL_DRAWS = [], [0]
P = {
    "indoor": dict(n_r=(150, 1500), f_q=(0.10, 0.60), f_r=(0.08, 0.60), lam=(1.5, 3.2), cap=8, cover=(0.1, 0.5),
                   sdir=(3.0, 12.0), soff=(0.3, 1.0), thr_E=(0.025, 0.08), junk=(0.0, 0.05), spur=(0.15, 0.45),
                   alpha=(0.15, 0.7), qext=(0.75, 1.2), p_drift=0.2),
    "space": dict(n_r=_rng(_NR, (200, 2000)), f_q=_rng(_FQ, (0.08, 0.50)), f_r=_rng(_FR, (0.015, 0.10)), lam=(4.0, 14.0), cap=30, cover=(0.85, 1.0),
                  sdir=(1.5, 6.0), soff=(0.4, 1.0), thr_E=(0.03, 0.06), junk=(0.05, 0.20), spur=(0.0, 0.12),
                  alpha=(0.2, 0.7), qext=(1.0, 2.5), p_drift=0.2),
    # outdoor: partner fractions f_q .011-.080 / f_r .007-.043 measured (sampled ranges set ~0.6x lower: the rule
    # labels add partners, generated f_q/f_r came out 1.6x/2.4x the draw at the census ranges), fragments 1.2-2.0, direction error median 4.3 deg,
    # offset/spacing .48-2.7, reference clutter .04, query shared-region locality .12-.59 (census p10-p90)
    "outdoor": dict(n_r=(1500, 10000), f_q=(0.007, 0.05), f_r=(0.004, 0.025), lam=(1.2, 2.0), cap=8, cover=(0.4, 0.9),
                    sdir=(1.5, 8.0), soff=(0.5, 1.5), thr_E=(0.004, 0.012), junk=(0.15, 0.45), spur=(0.02, 0.10),
                    alpha=(0.6, 0.95), qext=(1.0, 1.0), p_drift=0.3, local=(0.12, 0.59)),
}
REF_SDIR, REF_SOFF = (0.3, 2.0), (0.02, 0.15)
# edge-visibility logistic coefficients [log len/E, rad/E, hull/E, log1p dens(0.1E)], measured 2026-10-21
VIS = {"space": (1.068, 0.043, -0.942, -0.739), "indoor": (0.574, -0.769, 2.44, -0.329)}
VIS["outdoor"] = VIS["indoor"]      # NOT fitted on outdoor pairs; locality (P["outdoor"]["local"]) does most of the work
# SHARPENING exponent: rule-added matches (texture on/near edges) and sampling without replacement dilute the
# selection, so the odds are raised to VIS_POW so the MEASURED quintile curves match real (calibrated 2026-10-21)
VIS_POW = float(os.environ.get("FSP_VIS_POW", 2.0))
KEYS = ("matches", "plucker1", "plucker2", "R_gt", "t_gt", "s_gt")


# ══ shared primitives and geometry helpers ═══════════════════════════════════════════════════════
def _logu(lo, hi):
    return float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))


def _rand_rot():
    q = np.random.randn(4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _yaw(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _box(center, half, R):
    """12 edge segments (12,2,3) and 6 faces [(centre, u*hu, v*hv)] of a box."""
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half
    c = c @ R.T + center
    e = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    segs = np.stack([np.stack([c[a], c[b]]) for a, b in e])
    faces = []
    for ax in range(3):
        for sgn in (-1, 1):
            n = R[:, ax] * sgn; u, v = R[:, (ax + 1) % 3], R[:, (ax + 2) % 3]
            faces.append((center + n * half[ax], u * half[(ax + 1) % 3], v * half[(ax + 2) % 3]))
    return segs, faces


def _quantize_cloud(pl, matches, row, gmax=4096):
    """Uniformly subsample a cloud to the largest _SIZE_GRID value <= min(n, gmax) (so same-shape pairs batch).
    Uniform, not inlier-preserving, so the inlier fraction stays honest; dropped matches are removed."""
    n = len(pl)
    grid = _SIZE_GRID[_SIZE_GRID <= gmax]
    g = min(int(grid[grid <= max(n, grid[0])].max()), n)
    if n == g:
        return pl, matches
    sel = np.sort(np.random.choice(n, g, replace=False))
    remap = -np.ones(n, np.int64); remap[sel] = np.arange(g)
    mi = matches.copy()
    if mi.shape[1] > 0:
        mi[row] = remap[mi[row]]
        mi = mi[:, mi[row] >= 0]
    return pl[sel], mi


# ── scenes: segments (n,2,3) + faces [(centre, u*hu, v*hv)] ─────────────────────────────────────
def _scene_indoor(alpha, n_boxes):
    segs, faces = [], []
    grow = max(1.0, n_boxes / 15.0) ** (1 / 3)
    ext = np.array([_logu(3, 10) * grow, _logu(3, 10) * grow, np.random.uniform(2.3, 4.0) * min(grow, 2.0)])
    if np.random.random() < 0.85:
        s, f = _box(np.zeros(3), ext / 2, np.eye(3)); segs.append(s); faces += f
    for _ in range(n_boxes):
        half = np.minimum(np.array([_logu(0.12, 1.5), _logu(0.12, 1.5), _logu(0.12, 1.5)]), ext / 2 * 0.9)
        c = np.random.uniform(-ext / 2 + half, ext / 2 - half)
        R = np.eye(3) if np.random.random() < alpha else (_yaw(np.random.uniform(0, 2 * np.pi)) if np.random.random() < 0.8 else _rand_rot())
        s, f = _part(c, half, R, p_prism=0.6, sides=(3, 4, 5, 6, 8)); segs.append(s); faces += f
    return np.concatenate(segs), faces


def _facade(c, u, v, nrm, v2):
    """Facade detail on a vertical wall (centre c, half-vectors u horizontal / v vertical, outward normal nrm), metres:
    storeys x bays of windows with jittered (irregular) spacing and dropouts, a recessed second frame per window (TLS
    sees both reveal edges ~0.1-0.35 m apart), mullions/transoms, string courses (some doubled), pilasters, one door."""
    W, H = 2 * np.linalg.norm(u), 2 * np.linalg.norm(v); eu, ev = _unit(u), _unit(v)
    if W < 3 or H < 3:
        return []
    out = []
    seg = lambda p, q: out.append(np.stack([p, q]))
    rect = lambda ctr, a, b: [seg(ctr + s1 * a * eu + s2 * b * ev, ctr + t1 * a * eu + t2 * b * ev)
                              for (s1, s2, t1, t2) in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1))]
    fh = _logu(3.0, 4.8); nrow = max(1, int(H / fh)); fh = H / nrow
    bay = _logu(2.2, 6.0); ncol = max(1, int(W / bay)); bay = W / ncol
    ww, wh = bay * np.random.uniform(0.25, 0.6) / 2, fh * np.random.uniform(0.35, 0.7) / 2
    recess = np.random.uniform(0.1, 0.35) if np.random.random() < 0.7 else 0.0
    p_mull, p_tran, p_drop = np.random.uniform(0, 0.3 if v2 else 0.6), np.random.uniform(0, 0.5), np.random.uniform(0.0, 0.25)
    xj = np.random.uniform(-0.15, 0.15, ncol) * bay                      # per-column offsets: irregular gaps
    if v2:                                                                 # per-column window size, per-row height
        cw = ww * np.random.uniform(0.7, 1.3, ncol); rh = wh * np.random.uniform(0.75, 1.25, nrow)
        p_sill = np.random.uniform(0.3, 0.9)
        arch, pointed = np.random.random() < 0.55, np.random.random() < 0.6
    door = np.random.randint(ncol) if np.random.random() < 0.6 else -1
    for r in range(nrow):
        zr = -H / 2 + (r + 0.5) * fh + np.random.uniform(-0.05, 0.05) * fh
        for k in range(ncol):
            x = -W / 2 + (k + 0.5) * bay + xj[k]
            if r == 0 and k == door:                                       # unique element: a taller, wider door
                ctr = c + x * eu + (-H / 2 + fh * 0.45) * ev; rect(ctr, ww * 1.4, fh * 0.42); continue
            if np.random.random() < p_drop:
                continue
            if v2:                                                         # old facades: nothing exactly collinear
                ww, wh = cw[k], rh[r]
                ctr = c + (x + np.random.uniform(-0.04, 0.04) * bay) * eu + (zr + np.random.uniform(-0.06, 0.06) * fh) * ev \
                    + nrm * np.random.uniform(-0.08, 0.08)
            else:
                ctr = c + x * eu + zr * ev
            rect(ctr, ww, wh)
            if v2 and arch:                                                # pointed / round arch head: oblique chords
                kk = np.random.randint(2, 5); rise = ww * np.random.uniform(0.6, 1.4)
                ph = np.linspace(0, np.pi, 2 * kk + 1)
                pts = [ctr + ww * np.cos(t) * eu + (wh + rise * np.sin(t) ** (0.6 if pointed else 1.0)) * ev for t in ph]
                for j in range(len(pts) - 1):
                    seg(pts[j], pts[j + 1])
            if recess > 0:
                sh = np.random.uniform(0.02, 0.08); rect(ctr - nrm * recess, max(ww - sh, 0.1), max(wh - sh, 0.1))
            if v2 and np.random.random() < p_sill:                       # projecting sill: two horizontals
                o = nrm * np.random.uniform(0.05, 0.15); z0 = -wh - np.random.uniform(0.05, 0.15)
                seg(ctr - 1.15 * ww * eu + z0 * ev + o, ctr + 1.15 * ww * eu + z0 * ev + o)
                seg(ctr - 1.15 * ww * eu + (z0 - 0.08) * ev + o, ctr + 1.15 * ww * eu + (z0 - 0.08) * ev + o)
            if np.random.random() < p_mull:
                seg(ctr - wh * ev, ctr + wh * ev)
            if np.random.random() < p_tran:
                z0 = np.random.uniform(-0.3, 0.5) * wh; seg(ctr - ww * eu + z0 * ev, ctr + ww * eu + z0 * ev)
    for r in range(1, nrow):                                               # string courses at storey lines
        if np.random.random() < 0.5:
            z = -H / 2 + r * fh; seg(c - W / 2 * eu + z * ev, c + W / 2 * eu + z * ev)
            if np.random.random() < 0.5:
                o = nrm * np.random.uniform(0.08, 0.3); seg(c - W / 2 * eu + z * ev + o, c + W / 2 * eu + z * ev + o)
    if v2:                                                                 # cornice: 2-3 stacked horizontals at the top
        for j in range(np.random.randint(1, 4)):
            z = H / 2 - j * np.random.uniform(0.1, 0.3); o = nrm * np.random.uniform(0.05, 0.4)
            seg(c - W / 2 * eu + z * ev + o, c + W / 2 * eu + z * ev + o)
    if np.random.random() < (0.12 if v2 else 0.35):                        # pilasters / buttresses between bays
        wp = np.random.uniform(0.15, 0.4)
        for k in range(1, ncol):
            x = -W / 2 + k * bay
            for dx in (-wp, wp):
                seg(c + (x + dx) * eu - H / 2 * ev + nrm * 0.25, c + (x + dx) * eu + H / 2 * ev + nrm * 0.25)
    return out


def _scene_outdoor(alpha, n_target):
    """A college quad: buildings (boxes, facades with _facade detail, some gables / towers with spires) around a
    courtyard, mostly aligned to the site axes, plus kerb lines on the ground; buildings are added until the site
    has >= n_target lines (at most 48).  Metres; normalised by the caller."""
    segs, faces = [], []
    site = np.array([_logu(30, 90), _logu(30, 90)])
    Rs = _yaw(np.random.uniform(0, 2 * np.pi))
    for i in range(48):
        if sum(len(x) for x in segs) >= n_target:
            break
        side = np.random.randint(4); ax = side % 2; sg = 1 if side < 2 else -1
        L = _logu(10, 45); D = _logu(7, 16); Hh = _logu(7, 22)
        half = np.array([L / 2, D / 2, Hh / 2]) if ax == 1 else np.array([D / 2, L / 2, Hh / 2])
        pos = np.zeros(3); pos[ax] = sg * (site[ax] / 2 + half[ax]); pos[1 - ax] = np.random.uniform(-0.5, 0.5) * site[1 - ax]
        pos[2] = Hh / 2
        R = Rs if np.random.random() < alpha else Rs @ _yaw(np.random.uniform(-0.6, 0.6))
        c = R @ pos
        s, f = _box(c, half, R); segs.append(s); faces += f
        for fc, fu, fv in f:                                               # vertical faces get facade detail
            zu, zv = abs(_unit(fu)[2]), abs(_unit(fv)[2])
            if max(zu, zv) < 0.9:
                continue
            hu, vv = (fv, fu) if zu > zv else (fu, fv)
            nrm = _unit(fc - c); d = _facade(fc, hu, vv, nrm, v2=OD >= 2)
            if d:
                segs.append(np.stack(d))
        top = c + R[:, 2] * Hh / 2
        if np.random.random() < 0.4:                                       # gable roof: ridge + 4 rafters
            rise = np.random.uniform(0.2, 0.6) * min(half[0], half[1]); la = 0 if half[0] > half[1] else 1
            e = R[:, la] * half[la]; o = R[:, 1 - la] * half[1 - la]; rr = top + R[:, 2] * rise
            segs.append(np.stack([np.stack([rr - e, rr + e])] +
                                 [np.stack([rr + sx * e, top + sx * e + so * o]) for sx in (-1, 1) for so in (-1, 1)]))
        if np.random.random() < 0.25:                                      # tower + spire
            tw = np.random.uniform(2.5, 5.0); th = np.random.uniform(5, 18)
            tc = top + R[:, 0] * np.random.uniform(-0.6, 0.6) * half[0] + R[:, 1] * np.random.uniform(-0.6, 0.6) * half[1] + R[:, 2] * th / 2
            s2, f2 = _box(tc, np.array([tw / 2, tw / 2, th / 2]), R); segs.append(s2); faces += f2
            tt = tc + R[:, 2] * th / 2; apex = tt + R[:, 2] * np.random.uniform(6, 25)
            segs.append(np.stack([np.stack([tt + R @ np.array([sx * tw / 2, sy * tw / 2, 0]), apex]) for sx in (-1, 1) for sy in (-1, 1)]))
    for _ in range(np.random.randint(2, 9)):                               # kerbs / path edges on the ground
        ax = np.random.randint(2); off = np.random.uniform(-0.5, 0.5) * site[1 - ax]; ln = np.random.uniform(0.3, 1.0) * site[ax]
        a = np.zeros(3); b = np.zeros(3); a[ax], b[ax] = -ln / 2, ln / 2; a[1 - ax] = b[1 - ax] = off
        segs.append(np.stack([np.stack([Rs @ a, Rs @ b])]))
    faces.append((np.zeros(3), Rs[:, 0] * site[0] / 2, Rs[:, 1] * site[1] / 2))   # the courtyard ground plane
    return np.concatenate(segs), faces


def _prism(center, radius, half_h, nside, R):
    """n-gon prism: 2 rings of n edges + n vertical edges; faces = n side quads + 2 caps (as quads)."""
    th = np.arange(nside) * 2 * np.pi / nside + np.random.uniform(0, 2 * np.pi)
    ring = np.stack([np.cos(th), np.sin(th), np.zeros(nside)], 1) * radius
    top, bot = ring + [0, 0, half_h], ring - [0, 0, half_h]
    nx = np.roll(np.arange(nside), -1)
    segs = np.concatenate([np.stack([top, top[nx]], 1), np.stack([bot, bot[nx]], 1), np.stack([top, bot], 1)])
    segs = segs @ R.T + center
    faces = []
    for i in range(nside):
        m = (ring[i] + ring[nx[i]]) / 2; t = (ring[nx[i]] - ring[i]) / 2
        faces.append((R @ m + center, R @ t, R @ np.array([0, 0, half_h])))
    for z in (half_h, -half_h):
        faces.append((R @ np.array([0, 0, z]) + center, R @ np.array([radius * 0.7, 0, 0]), R @ np.array([0, radius * 0.7, 0])))
    return segs, faces


def _part(center, size, R, p_prism, sides=(3, 5, 6, 8, 12, 16)):
    """A box, or with probability p_prism an n-gon prism of comparable size (oblique ring edges)."""
    if np.random.random() < p_prism:
        return _prism(center, float(np.mean(size[:2])), float(size[2]), int(np.random.choice(sides)), R)
    return _box(center, size, R)


def _grid_on_face(c, u, v, alpha):
    """Irregular cell grid on a panel face (solar arrays): gaps exponential-like (CV ~0.8)."""
    out = []
    for a, b in ((u, v), (v, u)):
        n = np.random.randint(3, 12)
        g = np.cumsum(np.random.exponential(1.0, n + 1)); g = g[:-1] / g[-1] * 2 - 1
        for t in g:
            p = c + a * t
            out.append(np.stack([p - b, p + b]))
    return out


def _cyl(center, axis, radius, half_len, n, keep_long=0.15):
    """Faceted cylinder: two n-gon rings + a fraction of the longitudinal facet edges; faces = the n facets."""
    axis = axis / np.linalg.norm(axis)
    u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u); v = np.cross(axis, u)
    th = np.arange(n) * 2 * np.pi / n + np.random.uniform(0, 2 * np.pi)
    ring = (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v) * radius
    top, bot = center + ring + axis * half_len, center + ring - axis * half_len
    nx = np.roll(np.arange(n), -1)
    segs = [np.stack([top, top[nx]], 1), np.stack([bot, bot[nx]], 1)]
    kl = np.random.random(n) < keep_long
    if kl.any():
        segs.append(np.stack([top[kl], bot[kl]], 1))
    faces = [(center + (ring[i] + ring[nx[i]]) / 2, (ring[nx[i]] - ring[i]) / 2, axis * half_len) for i in range(n)]
    lab = ["cylinder"] * (2 * n + int(kl.sum()))
    return np.concatenate(segs), faces, lab


def _dish(center, axis, radius, depth_ratio, n, n_rings, n_spokes):
    """Dish / cone: concentric polygonal rings (radius r_k at depth along the axis) + radial spokes."""
    axis = axis / np.linalg.norm(axis)
    u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u); v = np.cross(axis, u)
    th = np.arange(n) * 2 * np.pi / n; nx = np.roll(np.arange(n), -1)
    segs, rings = [], []
    for k in range(n_rings):
        f = 1.0 - k / n_rings
        rk = radius * f; zk = depth_ratio * 2 * radius * (1 - f * f)
        P = center + (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v) * rk + axis * zk
        rings.append(P); segs.append(np.stack([P, P[nx]], 1))
    apex = center + axis * depth_ratio * 2 * radius
    for j in np.linspace(0, n, n_spokes, endpoint=False).astype(int):
        segs.append(np.stack([rings[0][j], apex])[None])
    faces = [(center, u * radius * 0.7, v * radius * 0.7)]
    S = np.concatenate(segs)
    return S, faces, ["dish"] * len(S)


def _sheet(center, R, a, b, pitch, both):
    """Thin flat sheet (panel / radiator / blanket) as a single face: 4 rim edges + coplanar seam tiles."""
    ex, ey = R[:, 0], R[:, 1]
    C = [center + sx * a * ex + sy * b * ey for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    segs = [np.stack([C[i], C[(i + 1) % 4]]) for i in range(4)]
    lab = ["sheet_rim"] * 4
    for t in np.arange(-a + pitch, a - pitch * 0.5, pitch)[:14]:
        segs.append(np.stack([center + t * ex - b * ey, center + t * ex + b * ey])); lab.append("sheet_seam")
    if both:
        for t in np.arange(-b + pitch, b - pitch * 0.5, pitch)[:14]:
            segs.append(np.stack([center - a * ex + t * ey, center + a * ex + t * ey])); lab.append("sheet_seam")
    return np.stack(segs), [(center, ex * a, ey * b)], lab


def _truss(p0, direction, length, width, n_bays):
    """Truss: two parallel longerons + oblique zig-zag diagonals between them."""
    d = direction / np.linalg.norm(direction)
    w = np.cross(d, np.random.randn(3)); w /= np.linalg.norm(w)
    a0, b0 = p0, p0 + w * width
    segs = [np.stack([a0, a0 + d * length]), np.stack([b0, b0 + d * length])]
    for k in range(n_bays):
        t0, t1 = k * length / n_bays, (k + 1) * length / n_bays
        segs.append(np.stack([a0 + d * t0, b0 + d * t1]) if k % 2 == 0 else np.stack([b0 + d * t0, a0 + d * t1]))
    return np.stack(segs), [], ["truss"] * len(segs)


def _repeat(builder, count, mode, step):
    """REPETITION as a placement rule: `count` copies of builder(offset) as a linear ARRAY along `step`, or a MIRROR
    pair (offset and its reflection through the body centre plane given by `step`)."""
    out_s, out_f, out_l = [], [], []
    if mode == "mirror":
        n = step / np.linalg.norm(step)
        for sgn in (1, -1):
            s_, f_, l_ = builder(sgn)
            if sgn < 0:                                     # reflect through the plane x.n = 0
                Rf = np.eye(3) - 2 * np.outer(n, n)
                s_ = s_ @ Rf.T; f_ = [(c @ Rf.T, u @ Rf.T, v @ Rf.T) for c, u, v in f_]
            out_s.append(s_); out_f += f_; out_l += l_
    else:
        for k in range(count):
            s_, f_, l_ = builder(0)
            off = step * k
            out_s.append(s_ + off); out_f += [(c + off, u, v) for c, u, v in f_]; out_l += l_
    return np.concatenate(out_s), out_f, out_l


_LAST_LABELS = []


def _scene_space(alpha, n_app):
    """Spacecraft composed of the measured real primitives (see module docstring).  `n_app` scales part counts."""
    global _LAST_LABELS
    segs, faces, labs = [], [], []
    def add(s_, f_, l_):
        segs.append(s_); faces.extend(f_); labs.extend(l_)
    body = np.array([_logu(0.6, 2.0), _logu(0.6, 2.0), _logu(0.6, 2.5)]); B = body.max()
    s_, f_ = _part(np.zeros(3), body, np.eye(3), p_prism=0.6, sides=(6, 8)); add(s_, f_, ["body"] * len(s_))
    k = max(1.0, n_app / 25.0)                                          # part-count multiplier with reference size
    def mount_point():
        ax = np.random.randint(0, 3); sg = np.random.choice([-1, 1])
        c = np.random.uniform(-0.8, 0.8, 3) * body; c[ax] = sg * body[ax]
        nrm = np.zeros(3); nrm[ax] = sg
        return c, nrm
    def orient():
        return np.eye(3) if np.random.random() < alpha * 0.5 else _rand_rot()
    # 1. SHEETS: 2-4 groups of identical tiled oblique sheets (4-12 sheets total), mirror pairs or arrays
    for _ in range(int(np.clip(np.random.randint(3, 7) * k ** SPACE_KEXP, 3, 12 * SPACE_CLIP))):
        a, b = _logu(0.3, 1.6) * B, _logu(0.15, 0.8) * B
        pitch = min(a, b) * _logu(0.2, 0.6); both = np.random.random() < 0.5; R_ = orient()
        c0, nrm = mount_point(); c0 = c0 + nrm * (a + 0.1 * B)
        cnt = np.random.randint(1, 5); mode = "mirror" if np.random.random() < 0.5 else "array"
        step = nrm if mode == "mirror" else R_[:, 0] * 2.1 * a
        s_, f_, l_ = _repeat(lambda sg: _sheet(c0 * (1 if sg >= 0 else 1), R_, a, b, pitch, both), cnt, mode, step); add(s_, f_, l_)
    # 2. CYLINDERS (tanks, thrusters): groups of 1-4 identical faceted cylinders, mounted along the body normal
    for _ in range(int(np.clip(np.random.randint(1, 3) * k ** SPACE_KEXP, 1, 4 * SPACE_CLIP))):
        r = _logu(0.05, 0.4) * B; hl = r * _logu(0.5, 2.0); n = np.random.randint(12, 21)
        c0, nrm = mount_point(); axis = nrm if np.random.random() < 0.6 else _unit(np.random.randn(1, 3))[0]
        c0 = c0 + nrm * hl; cnt = np.random.randint(1, 4); mode = "mirror" if np.random.random() < 0.4 else "array"
        tang = _unit(np.cross(nrm, np.random.randn(3))[None])[0]
        step = nrm if mode == "mirror" else tang * 2.4 * r
        s_, f_, l_ = _repeat(lambda sg: _cyl(c0, axis, r, hl, n), cnt, mode, step); add(s_, f_, l_)
    # 3. DISHES / cones (antennas): 0-2
    for _ in range(np.random.randint(0, 3)):
        r = _logu(0.1, 0.8) * B; c0, nrm = mount_point()
        s_, f_, l_ = _dish(c0 + nrm * 0.2 * B, nrm if np.random.random() < 0.5 else _unit(np.random.randn(1, 3))[0], r,
                           np.random.uniform(0.15, 0.35), np.random.randint(12, 21), np.random.randint(2, 4), np.random.randint(4, 13))
        add(s_, f_, l_)
    # 4. TRUSSES + BOOMS: 0-2 trusses, 0-3 booms
    for _ in range(np.random.randint(1, 4)):
        c0, nrm = mount_point(); L = _logu(1.0, 3.0) * B
        s_, f_, l_ = _truss(c0, nrm + 0.4 * np.random.randn(3), L, _logu(0.08, 0.25) * B, np.random.randint(4, 13)); add(s_, f_, l_)
    nb = np.random.randint(1, 5)
    if nb:
        a0 = np.stack([mount_point()[0] for _ in range(nb)]); b0 = a0 + _unit(np.random.randn(nb, 3)) * _logu(1.0, 3.0) * B
        add(np.stack([a0, b0], 1), [], ["boom"] * nb)
    # 5. a FEW boxes / prisms (fsp4 had 39% of lines here; real 27% incl. the body) and a LITTLE detail
    for _ in range(int(np.clip(np.random.randint(4, 11) * k ** SPACE_KEXP, 4, 18 * SPACE_CLIP))):
        half = np.array([_logu(0.1, 0.6), _logu(0.1, 0.6), _logu(0.1, 0.6)]) * B
        c0, nrm = mount_point(); c0 = c0 + nrm * half.max() * 0.8
        s_, f_ = _part(c0, half, orient(), p_prism=0.4, sides=(5, 6, 8)); add(s_, f_, ["box"] * len(s_))
    for _ in range(np.random.randint(0, 2)):
        anchor, _n = mount_point(); rad = B * _logu(0.08, 0.25)
        for _ in range(np.random.randint(3, 7)):
            half = np.array([_logu(0.02, 0.1), _logu(0.02, 0.1), _logu(0.02, 0.1)]) * B
            s_, f_ = _part(anchor + np.random.uniform(-1, 1, 3) * rad, half, orient(), p_prism=0.5, sides=(5, 6, 8))
            add(s_, f_, ["detail"] * len(s_))
    _LAST_LABELS = labs
    return np.concatenate(segs), faces


# ── segment helpers ─────────────────────────────────────────────────────────────────────────────
def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _perp_dir(d):
    a = np.where(np.abs(d[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    p = _unit(np.cross(d, a)); q = np.cross(d, p)
    th = np.random.uniform(0, 2 * np.pi, (len(d), 1))
    return p * np.cos(th) + q * np.sin(th)


def _noise(S, sdir_deg, soff):
    """Rayleigh direction tilt about the midpoint + Rayleigh perpendicular offset (cap 25 deg)."""
    if len(S) == 0:
        return S
    m = S.mean(1); d = S[:, 1] - S[:, 0]; L = np.linalg.norm(d, axis=1, keepdims=True); d = d / (L + 1e-12)
    th = np.minimum(np.random.rayleigh(np.radians(sdir_deg), len(S)), np.radians(25))[:, None]
    d = _unit(d * np.cos(th) + _perp_dir(d) * np.sin(th))
    m = m + _perp_dir(d) * np.random.rayleigh(soff, (len(S), 1))
    return np.stack([m - d * L / 2, m + d * L / 2], 1)


def _cut(S, cover, overshoot=0.0):
    """A sub-segment covering a fraction ~U(cover) of each segment, at a random position."""
    a, b = S[:, 0], S[:, 1]; f = np.random.uniform(*cover, (len(S), 1))
    t0 = np.random.uniform(0, 1, (len(S), 1)) * (1 - f)
    t0 = t0 - overshoot * np.random.uniform(0, 1, (len(S), 1)); t1 = t0 + f + overshoot * np.random.uniform(0, 1, (len(S), 1))
    return np.stack([a + (b - a) * t0, a + (b - a) * t1], 1)


def _on_faces(faces, n, alpha, length):
    if n <= 0 or not faces:
        return np.zeros((0, 2, 3))
    area = np.array([np.linalg.norm(f[1]) * np.linalg.norm(f[2]) for f in faces]) + 1e-12
    fi = np.random.choice(len(faces), n, p=area / area.sum())          # texture lives on large surfaces
    C = np.stack([faces[i][0] for i in fi]); U = np.stack([faces[i][1] for i in fi]); V = np.stack([faces[i][2] for i in fi])
    p = C + U * np.random.uniform(-0.85, 0.85, (n, 1)) + V * np.random.uniform(-0.85, 0.85, (n, 1))   # off the face borders
    ang = np.where(np.random.random(n) < alpha, np.random.randint(0, 2, n) * np.pi / 2, np.random.uniform(0, np.pi, n))
    d = _unit(U) * np.cos(ang)[:, None] + _unit(V) * np.sin(ang)[:, None]
    L = np.array([length() for _ in range(n)])[:, None]
    L = np.minimum(L, 2.2 * np.maximum(np.linalg.norm(U, axis=1), np.linalg.norm(V, axis=1))[:, None])
    return np.stack([p - d * L / 2, p + d * L / 2], 1)


def _motifs(faces, n, alpha, len_q):
    """Indoor photometric texture as LOCAL motifs: small frames (4 joined edges, corners) and clusters
    of 2-8 short lines around a point on a face (real mono lines are local and joined)."""
    out, k = [], 0
    area = np.array([np.linalg.norm(f[1]) * np.linalg.norm(f[2]) for f in faces]) + 1e-12
    pw = area ** 0.25; pw /= pw.sum()          # bias toward furniture-sized faces (real mono lines cluster on objects)
    while k < n:
        c, u, v = faces[np.random.choice(len(faces), p=pw)]
        un, vn = _unit(u), _unit(v)
        hu, hv = np.linalg.norm(u), np.linalg.norm(v)
        ctr = c + u * np.random.uniform(-0.8, 0.8) + v * np.random.uniform(-0.8, 0.8)
        if np.random.random() < 0.4:                                   # frame: 4 joined edges
            a = min(hu, len_q * _logu(0.5, 2.0)); b = min(hv, len_q * _logu(0.5, 2.0))
            ang = 0.0 if np.random.random() < alpha else np.random.uniform(0, np.pi)
            e1 = un * np.cos(ang) + vn * np.sin(ang); e2 = -un * np.sin(ang) + vn * np.cos(ang)
            P4 = [ctr + e1 * a + e2 * b, ctr - e1 * a + e2 * b, ctr - e1 * a - e2 * b, ctr + e1 * a - e2 * b]
            out += [np.stack([P4[i], P4[(i + 1) % 4]]) for i in range(4)]; k += 4
        else:                                                          # cluster of short lines
            m = np.random.randint(2, 9); rad = len_q * _logu(0.3, 1.2)
            for _ in range(m):
                p0 = ctr + un * np.random.uniform(-rad, rad) + vn * np.random.uniform(-rad, rad)
                ang = np.random.randint(0, 2) * np.pi / 2 if np.random.random() < alpha else np.random.uniform(0, np.pi)
                d = un * np.cos(ang) + vn * np.sin(ang); L = len_q * _logu(0.4, 2.0)
                out.append(np.stack([p0 - d * L / 2, p0 + d * L / 2]))
            k += m
    return np.stack(out)[:n] if out else np.zeros((0, 2, 3))


def _junk(n, centre, r_in, r_out, length):
    if n <= 0:
        return np.zeros((0, 2, 3))
    u = _unit(np.random.randn(n, 3)); r = np.random.uniform(r_in, r_out, (n, 1))
    p = centre + u * r; d = _unit(np.random.randn(n, 3)); L = np.array([length() for _ in range(n)])[:, None]
    return np.stack([p - d * L / 2, p + d * L / 2], 1)


def _radius(S, c=None):
    m = S.mean(1); c = np.median(m, 0) if c is None else c
    return float(np.percentile(np.linalg.norm(m - c, axis=1), 90)) + 1e-9, c


def _par_spacing(S):
    m = S.mean(1); d = _unit(S[:, 1] - S[:, 0])
    if len(S) > 1200:
        i = np.random.choice(len(S), 1200, replace=False); m, d, S = m[i], d[i], S[i]
    par = np.abs(d @ d.T) > np.cos(np.radians(10)); np.fill_diagonal(par, False)
    dist = np.linalg.norm(np.cross(m[:, None] - S[None, :, 0], d[None]), axis=2)
    dist = np.where(par, dist, np.inf).min(1)
    return float(np.median(dist[np.isfinite(dist)])) if np.isfinite(dist).any() else 1.0


def rule_pairs(Q, L, perp, ang=10.0, ov=0.3, block=1000):
    """The benchmark rule (space_common.gt_corr) WITHOUT the argmax: all valid (q, r).  Evaluated in blocks of query
    lines (identical output, same order): on real-size space maps (12k x 3k, many near-parallel lines) the candidate
    arrays of one call ran to several GB per worker (2026-10-25)."""
    if len(Q) > block:
        parts = [rule_pairs(Q[i:i + block], L, perp, ang, ov, block) for i in range(0, len(Q), block)]
        return (np.concatenate([q + i for (q, _), i in zip(parts, range(0, len(Q), block))]),
                np.concatenate([r for _, r in parts]))
    a, b = Q[:, 0], Q[:, 1]
    dm = _unit(b - a); c = L[:, 0]; dl = L[:, 1] - c; ll = np.linalg.norm(dl, axis=1); dq = dl / (ll[:, None] + 1e-12)
    ok = np.abs(dm @ dq.T) > np.cos(np.radians(ang))
    qi, ri = np.nonzero(ok)
    if len(qi) == 0:
        return qi, ri
    da = np.linalg.norm(np.cross(a[qi] - c[ri], dq[ri]), axis=1); db = np.linalg.norm(np.cross(b[qi] - c[ri], dq[ri]), axis=1)
    keep = np.maximum(da, db) < perp
    qi, ri = qi[keep], ri[keep]
    ta = ((a[qi] - c[ri]) * dq[ri]).sum(1); tb = ((b[qi] - c[ri]) * dq[ri]).sum(1)
    lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
    keep = (np.minimum(hi, ll[ri]) - np.maximum(lo, 0)) > ov * np.minimum(hi - lo, ll[ri])
    return qi[keep], ri[keep]


def _drift(S, amp):
    """Smooth low-frequency displacement field (trajectory drift), amplitude `amp`."""
    k = np.random.randn(3, 3) * 0.3; ph = np.random.uniform(0, 2 * np.pi, 3)
    f = lambda X: X + amp * np.sin(X @ k + ph)
    return np.stack([f(S[:, 0]), f(S[:, 1])], 1)


def _vis_weights(S, domain):
    """Observation odds of each segment under the measured edge-visibility model (see VIS)."""
    from scipy.spatial import ConvexHull, cKDTree
    a, b = S[:, 0], S[:, 1]; m = (a + b) / 2
    c = np.median(m, 0); E = np.percentile(np.linalg.norm(m - c, axis=1), 90) + 1e-9
    try:
        eq = ConvexHull(np.vstack([a, b])).equations
        hull = np.min(np.abs(m @ eq[:, :3].T + eq[:, 3]), 1) / E
    except Exception:
        hull = np.zeros(len(S))
    dens = np.array([len(x) - 1 for x in cKDTree(m).query_ball_point(m, 0.1 * E)], float)
    x = np.c_[np.log(np.linalg.norm(b - a, axis=1) / E + 1e-4), np.linalg.norm(m - c, axis=1) / E, hull, np.log1p(dens)]
    z = VIS_POW * (x @ np.array(VIS[domain]))
    return np.exp(z - z.max())


def _plucker(S):
    a, b = S[:, 0], S[:, 1]; d = _unit(b - a)
    return np.concatenate([np.cross((a + b) / 2, d), d], 1).astype(np.float32)


# ══ fsp5 pair ════════════════════════════════════════════════════════════════════════════════════
def generate_pair_fsp(domain=None, return_info=False):
    if domain is None and OUTDOOR > 0 and np.random.random() < OUTDOOR:
        domain = "outdoor"
    domain = domain or ("indoor" if np.random.random() < MIX["indoor"] else "space")
    if domain == "outdoor" and OD_POOL and not return_info:
        if not _POOL_FILES or _POOL_DRAWS[0] % 500 == 0:          # re-scan: the pool may still be growing
            _POOL_FILES[:] = sorted(f_ for f_ in glob.glob(os.path.join(OD_POOL, "*.npz")) if not f_.endswith(".tmp.npz"))
        _POOL_DRAWS[0] += 1
        z = np.load(_POOL_FILES[np.random.randint(len(_POOL_FILES))])
        return {k: z[k] for k in KEYS}
    p = P[domain]
    alpha = np.random.uniform(*p["alpha"])
    big = BIG > 0 and np.random.random() < BIG
    n_r = int(_logu(*(BIG_NR if big else p["n_r"])))
    if domain == "indoor":
        creases, faces = _scene_indoor(alpha, int(np.clip(n_r / 14 * np.random.uniform(0.7, 1.3), 1, 1200 if big else 400)))
    elif domain == "outdoor":
        creases, faces = _scene_outdoor(alpha, int(n_r * 1.1))
    else:
        creases, faces = _scene_space(alpha, int(np.clip(n_r / 20 * np.random.uniform(0.7, 1.3), 2, 800 if big else 120)))
    # normalise: reference extent E = 1 about the crease median
    E0, c0 = _radius(creases); creases = (creases - c0) / E0
    faces = [((fc - c0) / E0, u / E0, v / E0) for fc, u, v in faces]
    # reference = creases (subsampled to n_r if larger) + spurious lines on faces
    n_cre = min(len(creases), n_r)
    _perm = np.random.permutation(len(creases))[:n_cre]
    ref_c = creases[_perm]
    _piece = (np.array(_LAST_LABELS, object)[_perm] if (domain == 'space' and len(_LAST_LABELS) == len(creases))
              else np.array(['crease'] * n_cre, object))
    sp = _par_spacing(ref_c)
    perp = float(np.clip(sp / np.random.uniform(0.9, 3.0), p["thr_E"][0], p["thr_E"][1]))
    ref_c = _noise(ref_c, _logu(*REF_SDIR), _logu(*REF_SOFF) * perp)
    len_r = np.median(np.linalg.norm(ref_c[:, 1] - ref_c[:, 0], axis=1))
    n_spur = int(np.random.uniform(*p["spur"]) * n_cre)
    # space: on-surface lines rarely align with the panel axes, else they coincide with the grid creases
    # lying in the same face plane (measured: they took ~70% of all rule matches and flattened the degree)
    a_tex = 0.4 if domain == "space" else alpha
    spur = _on_faces(faces, n_spur, 0.3, lambda: len_r * _logu(0.3, 1.5))
    if domain == "outdoor" and OD >= 2:
        # reference-only oblique population (trees, carved detail, crease-extractor noise on stone): real merged TLS
        # references are ~45% oblique singletons; the query never sees these lines
        n_cl = int(np.random.uniform(0.4, 1.0) * n_cre)
        n_tree = int(n_cl * np.random.uniform(0.3, 0.7)); cl = []
        if n_tree:
            nt = np.random.randint(3, 15); tc = ref_c.reshape(-1, 3)[np.random.choice(2 * n_cre, nt)]
            tc[:, 2] = np.random.uniform(-0.3, 0.1, nt)
            cl.append(np.concatenate([_junk(n_tree // nt + 1, c_, 0.0, np.random.uniform(0.03, 0.08), lambda: len_r * _logu(0.1, 0.6)) for c_ in tc])[:n_tree])
        cl.append(_on_faces(faces, n_cl - n_tree, 0.0, lambda: len_r * _logu(0.1, 0.8)))
        spur = np.concatenate([spur] + cl) if len(spur) else np.concatenate(cl)
    ref = np.concatenate([ref_c, spur]) if len(spur) else ref_c
    # shared creases and their query duplicates (identity labels)
    k = int(np.clip(_logu(*p["f_r"]) * n_cre, _MIN_INLIERS // 2, n_cre))
    w = _vis_weights(ref, domain)[:n_cre]                    # features on the full reference, creases are its first rows
    fr_p, fr_r = FRAME_DOM.get(domain, (0.0, None))
    local = domain == "outdoor" or (fr_p > 0 and np.random.random() < fr_p)
    if local:
        # a walk quarter sees one part of the site: shared creases lie in a ball (radius = measured locality, in E)
        mid = ref_c.mean(1); ctr = mid[np.random.choice(n_cre, p=w / w.sum())]
        r_loc = np.random.uniform(*p["local"]) if domain == "outdoor" else _logu(*fr_r)
        dist = np.linalg.norm(mid - ctr, axis=1)
        while (dist < r_loc).sum() < max(k, _MIN_INLIERS):
            r_loc *= 1.25
        w = np.where(dist < r_loc, w, 0.0)
    shared = np.random.choice(n_cre, k, replace=False, p=w / w.sum()) if (w > 0).sum() >= k else np.random.choice(n_cre, k, replace=False)
    lam = _logu(*p["lam"])
    ndup_dense = np.clip(1 + np.random.poisson(lam - 1.0, k), 1, p["cap"])
    ndup = np.ones(k, np.int64) if SPARSE else ndup_dense     # sparse: one observation per shared edge
    src = np.repeat(shared, ndup)
    over = 0.08 if domain == "space" else 0.0
    sdir, soff = _logu(*p["sdir"]), _logu(*p["soff"]) * perp
    # CORRELATED noise: repeated observations of one edge share its error (the local map distortion),
    # plus a small independent jitter -- with independent noise the duplicates scatter onto
    # neighbouring parallel creases and the per-ref degree collapses (measured 1.8 vs real 4.3 space)
    common = _noise(ref_c[shared], sdir, soff)
    jit = SPACE_JIT if domain == "space" else 0.35    # space: bundles of near-identical copies
    inl = _noise(_cut(common[np.repeat(np.arange(k), ndup)], p["cover"], over), jit * sdir, jit * soff)
    # the rest of the query: on-surface texture (+ grid) lines and off-surface junk
    f_q = _logu(*((0.003, 0.02) if domain == "outdoor" and OD >= 2 else p["f_q"]))   # v2: real merged queries 2.6-9.3k lines
    n_q = int(np.clip(ndup_dense.sum() / f_q, len(inl) + 10, QMAX))     # sized as the dense query, so sparse only drops copies
    n_rest = n_q - len(inl)
    n_junk = int(np.random.uniform(*((0.03, 0.2) if domain == "outdoor" and OD >= 2 else p["junk"])) * n_rest)
    len_q = np.median(np.linalg.norm(inl[:, 1] - inl[:, 0], axis=1))
    tex_len = (lambda: _logu(0.25, 1.2)) if domain == "space" else (lambda: len_q * _logu(0.4, 2.0))   # real space query lines are long (0.53 E)
    n_tex = n_rest - n_junk
    if domain == "space":
        # SfM bundles: each on-surface edge observed several times (copies with tight jitter)
        mt = 1.0 if SPARSE else _logu(2.0, 8.0); n_base = max(1, int(n_tex / mt))
        if local:                                          # frame mismatch: bases where the walk was
            base = _on_faces(faces, 4 * n_base + 8, a_tex, tex_len)
            base = base[np.linalg.norm(base.mean(1) - ctr, axis=1) < 1.5 * r_loc][:n_base]
            n_base = len(base)
        else:
            base = _on_faces(faces, n_base, a_tex, tex_len)
        base = _noise(base, sdir, soff) if len(base) else np.zeros((0, 2, 3))
        rep_ = np.ones(n_base, np.int64) if SPARSE else np.clip(1 + np.random.poisson(mt - 1, n_base), 1, 30)
        tex = (_noise(_cut(base[np.repeat(np.arange(n_base), rep_)], (0.85, 1.0), 0.08), 0.2 * sdir, 0.2 * soff)[:n_tex]
               if len(base) else np.zeros((0, 2, 3)))
        if local:
            n_junk = n_rest - len(tex)
    elif domain == "outdoor":
        # texture and clutter (trees, far facades, signage) live where the walk was: within ~1.5 r_loc of its centre
        near = [f_ for f_ in faces if np.linalg.norm(f_[0] - ctr) < 1.5 * r_loc + max(np.linalg.norm(f_[1]), np.linalg.norm(f_[2]))]
        # v2: real merged query lines are directionally messy (11-19% Manhattan-horizontal vs 38-75% in v1)
        tex = _motifs(near or faces, 3 * n_tex + 8, np.random.uniform(0.05, 0.3) if OD >= 2 else alpha, len_q)
        tex = tex[np.linalg.norm(tex.mean(1) - ctr, axis=1) < 1.5 * r_loc][:n_tex]
        if OD >= 2:
            # near-misses: the camera also sees local reference structure it does not reproduce within the label gate
            # (real: 29% of query lines within ~1 m of a TLS line vs 15% in v1) -- shared context, no labels
            loc = np.where(np.linalg.norm(ref_c.mean(1) - ctr, axis=1) < 1.5 * r_loc)[0]
            n_nm = min(int(np.random.uniform(0.15, 0.4) * len(tex)), 3 * len(loc))
            if n_nm and len(loc):
                nm = _cut(ref_c[np.random.choice(loc, n_nm)], p["cover"])
                nm = _noise(nm, sdir, 0.0); off = _perp_dir(_unit(nm[:, 1] - nm[:, 0])) * (perp * np.random.uniform(1.5, 4.0, (n_nm, 1)))
                tex = np.concatenate([nm + off[:, None], tex[:len(tex) - n_nm]])
        n_junk = n_rest - len(tex)
    elif local:                                            # indoor frame mismatch: texture where the walk was
        near = [f_ for f_ in faces if np.linalg.norm(f_[0] - ctr) < 1.5 * r_loc + max(np.linalg.norm(f_[1]), np.linalg.norm(f_[2]))]
        tex = _motifs(near or faces, 3 * n_tex + 8, alpha, len_q)
        tex = tex[np.linalg.norm(tex.mean(1) - ctr, axis=1) < 1.5 * r_loc][:n_tex]
        n_junk = n_rest - len(tex)
    else:
        tex = _motifs(faces, n_tex, alpha, len_q)
    q_out = p["qext"][1] if domain == "space" else 1.0
    junk = _junk(n_junk, np.zeros(3), 1.0 if domain == "space" else 0.0, max(1.05, _logu(*p["qext"]) * q_out / p["qext"][1] * 2.5)
                 if domain == "space" else 1.0, lambda: len_q * _logu(0.5, 2.0))
    if local:
        junk = _junk(n_junk, ctr, 0.0, 1.5 * r_loc, lambda: len_q * _logu(0.3, 1.5))
    rest = _noise(np.concatenate([tex, junk]) if len(tex) + len(junk) else np.zeros((0, 2, 3)), sdir, soff)
    qry = np.concatenate([inl, rest])
    if np.random.random() < p["p_drift"]:
        qry = _drift(qry, np.random.uniform(0.1, 0.5) * perp)
    # labels: identity U rule (many-to-many)
    ident = set(zip(np.arange(len(inl)).tolist(), src.tolist()))
    rq, rr = rule_pairs(qry, ref, perp, block=400 if domain == "outdoor" else 1000)
    pairs = np.array(sorted(ident | set(zip(rq.tolist(), rr.tolist()))), np.int64).reshape(-1, 2)
    # shuffle, Plucker, size grid
    i_q, i_r = np.random.permutation(len(qry)), np.random.permutation(len(ref))
    inv_q, inv_r = np.argsort(i_q), np.argsort(i_r)
    matches = np.stack([inv_r[pairs[:, 1]], inv_q[pairs[:, 0]]], 0).astype(np.int64)
    ref_p, qry_p = _plucker(ref[i_r]), _plucker(qry[i_q])
    if MERGE or (domain == "outdoor" and OD >= 2):  # what the matcher sees at test time (merge first)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'data_prep' / 'common'))   # parent repo: map preparation
        from line_prep import merge_lines
        ref_p, lr = merge_lines(ref_p.astype(np.float64))
        qry_p, lq = merge_lines(qry_p.astype(np.float64))
        ref_p, qry_p = ref_p.astype(np.float32), qry_p.astype(np.float32)
        matches = np.unique(np.stack([lr[matches[0]], lq[matches[1]]], 0), axis=1).astype(np.int64)
    ref_p, matches = _quantize_cloud(ref_p, matches, 0, _GMAX_R)
    qry_p, matches = _quantize_cloud(qry_p, matches, 1, _GMAX_Q)
    out = dict(plucker1=ref_p, plucker2=qry_p, matches=matches.astype(np.int32), R_gt=np.eye(3, dtype=np.float32),
               t_gt=np.zeros((3, 1), np.float32), s_gt=np.float32(1.0))
    if return_info:
        out["info"] = dict(domain=domain, perp=perp, spacing=sp, n_ident=len(ident), n_rule=len(rq),
                           n_rule_only=len(pairs) - len(ident), qry_seg=qry[i_q], ref_seg=ref[i_r],
                           qry_is_dup=i_q < len(inl), ref_is_crease=i_r < len(ref_c), faces=faces,
                           ref_piece=np.r_[_piece, np.array(['spur'] * (len(ref) - n_cre), object)][i_r])
    return out


# ══ fsp8 ═══════════════════════════════════════════════════════════════════════════════════════════
CAP = 4000
FSP8_GRID = np.array([64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, CAP])
FSP8_MIN_LABELS = 30
# one range per factor, shared by every scene type (log-uniform 'L' or uniform 'U'); wider than the real cells
FSP8_FACTORS = dict(
    n_ref=("L", 60, 12000),        # reference lines before the cap
    q_inlier=("L", 0.01, 0.8),     # share of the query that observes shared edges (rest = query outliers)
    r_out=("U", 0.0, 0.9),         # share of the reference that is outliers (on-surface + clutter)
    region=("L", 0.05, 2.0),       # shared-region radius / scene extent (2 = everything)
    observed=("U", 0.1, 1.0),      # fraction of the region's edges the query observes
    len_pref=("U", -0.5, 1.5),     # observation odds ~ length^len_pref
    dup_q=("L", 1.0, 10.0),        # mean copies per observed edge, query
    dup_r=("L", 1.0, 4.0),         # mean copies per edge, reference (fragments)
    sdir=("L", 0.5, 15.0),         # query direction noise, deg (Rayleigh scale)
    soff=("L", 0.1, 2.0),          # query offset noise, x perp
    jit=("U", 0.1, 0.6),           # independent jitter of copies, x the shared noise
    ref_sdir=("L", 0.2, 4.0), ref_soff=("L", 0.01, 0.5),
    cover_lo=("U", 0.1, 0.9),      # observed sub-segment fraction ~ U(cover_lo, cover_hi)
    out_near=("U", 0.0, 1.0),      # share of the query outliers placed around the shared region (rest anywhere)
    out_spread=("L", 1.0, 4.0),    # "around" = within out_spread x region radius
    junk=("U", 0.0, 0.6),          # share of the query outliers that are off-surface junk (rest on-surface texture)
    alpha=("U", 0.0, 0.95),        # axis alignment of texture
    perp_ratio=("U", 0.9, 3.0),    # parallel spacing / perp (the label gate)
)
P_DRIFT = 0.3                      # per map
PRIMS = ("box", "prism", "cylinder", "dish", "sheet", "truss", "boom", "facade", "grid")


def _draw(spec):
    k, lo, hi = spec
    return _logu(lo, hi) if k == "L" else float(np.random.uniform(lo, hi))


def _norm(creases, faces, c=None, E=None):
    if E is None:
        E, c = _radius(creases)
    return (creases - c) / E, [((fc - c) / E, u / E, v / E) for fc, u, v in faces]


def _orient(p_align, p_yaw=0.5):
    u = np.random.random()
    return np.eye(3) if u < p_align else (_yaw(np.random.uniform(0, 2 * np.pi)) if u < p_align + (1 - p_align) * p_yaw
                                          else _rand_rot())


def _scene8(n_target, alpha):
    """Random primitive composition with >= n_target crease lines (or 400 primitives), normalised to extent 1."""
    segs, faces = [], []
    w = np.random.dirichlet(np.ones(len(PRIMS)) * 0.7)             # per-scene primitive mix (no fixed recipe)
    p_attach, p_rep = np.random.uniform(0.2, 0.9), np.random.uniform(0.0, 0.5)
    if np.random.random() < 0.4:                                    # enclosing shell
        e = np.array([_logu(0.6, 1.0), _logu(0.6, 1.0), _logu(0.3, 1.0)])
        s_, f_ = _box(np.zeros(3), e, _orient(alpha)); segs.append(s_); faces += f_
    if np.random.random() < 0.3:                                    # ground plane (+ kerb-like lines)
        Rg = _orient(alpha); faces.append((np.array([0, 0, -0.5]), Rg[:, 0], Rg[:, 1]))
        for _ in range(np.random.randint(0, 8)):
            o = np.random.uniform(-1, 1, 3); o[2] = -0.5; d = Rg[:, np.random.randint(2)]
            segs.append(np.stack([o - d * _logu(0.1, 1.0), o + d * _logu(0.1, 1.0)])[None])

    def anchor(size):
        if faces and np.random.random() < p_attach:               # mount on a face of something already placed
            c, u, v = faces[np.random.randint(len(faces))]
            nrm = _unit(np.cross(u, v)[None])[0] * np.random.choice([-1, 1])
            return c + u * np.random.uniform(-0.8, 0.8) + v * np.random.uniform(-0.8, 0.8) + nrm * size, nrm
        return np.random.uniform(-0.8, 0.8, 3), _unit(np.random.randn(1, 3))[0]

    def one(kind, size, c, nrm, R):
        if kind in ("box", "prism"):
            half = size * np.array([_logu(0.15, 1.0) for _ in range(3)])
            s_, f_ = (_prism(c, float(half[:2].mean()), float(half[2]), int(np.random.choice((3, 5, 6, 8, 12, 16))), R)
                      if kind == "prism" else _box(c, half, R))
            return s_, f_
        if kind == "cylinder":
            s_, f_, _ = _cyl(c, R[:, 2], size * _logu(0.1, 0.6), size * _logu(0.3, 1.0), np.random.randint(6, 21),
                             keep_long=np.random.uniform(0, 0.5)); return s_, f_
        if kind == "dish":
            s_, f_, _ = _dish(c, R[:, 2], size, np.random.uniform(0.05, 0.4), np.random.randint(8, 21),
                              np.random.randint(1, 5), np.random.randint(0, 13)); return s_, f_
        if kind == "sheet":
            a, b = size, size * _logu(0.1, 1.0)
            s_, f_, _ = _sheet(c, R, a, b, min(a, b) * _logu(0.1, 1.0), np.random.random() < 0.5); return s_, f_
        if kind == "truss":
            s_, f_, _ = _truss(c, R[:, 0], 2 * size, size * _logu(0.05, 0.3), np.random.randint(2, 15)); return s_, f_
        if kind == "boom":
            return np.stack([c, c + R[:, 0] * 2 * size])[None], []
        if faces:                                                   # facade / grid: detail on an existing face
            fc, u, v = faces[np.random.randint(len(faces))]
            if kind == "grid":
                d = _grid_on_face(fc, u, v, alpha)
                return (np.stack(d), []) if d else (np.zeros((0, 2, 3)), [])
            k = _logu(4, 40) / max(2 * np.linalg.norm(u), 2 * np.linalg.norm(v), 1e-9)      # facade builder works in metres
            nrm = _unit(np.cross(u, v)[None])[0]
            d = _facade(np.zeros(3), u * k, v * k, nrm, v2=True)
            return (np.stack(d) / k + fc, []) if d else (np.zeros((0, 2, 3)), [])
        return np.zeros((0, 2, 3)), []

    n, guard = sum(len(x) for x in segs), 0
    while n < n_target and guard < 400:
        guard += 1
        kind = PRIMS[np.random.choice(len(PRIMS), p=w)]
        size = _logu(0.02, 1.0)
        c, nrm = anchor(size)
        R = _orient(alpha)
        if np.random.random() < p_rep and kind not in ("facade", "grid"):
            cnt = np.random.randint(2, 7); mode = "mirror" if np.random.random() < 0.4 else "array"
            step = nrm if mode == "mirror" else R[:, np.random.randint(3)] * size * _logu(1.5, 4.0)
            s_, f_, _ = _repeat(lambda sg: (*one(kind, size, c, nrm, R), []), cnt, mode, step)
        else:
            s_, f_ = one(kind, size, c, nrm, R)
        if len(s_):
            segs.append(s_); faces += f_; n += len(s_)
    S = np.concatenate(segs)
    S = S[np.linalg.norm(S[:, 1] - S[:, 0], axis=1) > 1e-6]
    return _norm(S, faces)


def _copies(S, mean, cap=30):
    k = np.clip(1 + np.random.poisson(max(mean - 1.0, 0.0), len(S)), 1, cap)
    return np.repeat(np.arange(len(S)), k)


def _snap(pl, matches, row, grid):
    """Uniform subsample to the largest grid size <= n (top = CAP; clouds below the grid stay whole); labels of
    dropped lines removed."""
    n = len(pl)
    if n < grid[0]:
        return pl, matches
    g = int(grid[grid <= n].max())
    if g == n:
        return pl, matches
    sel = np.sort(np.random.choice(n, g, replace=False))
    remap = -np.ones(n, np.int64); remap[sel] = np.arange(g)
    m = matches.copy(); m[row] = remap[m[row]]
    return pl[sel], m[:, m[row] >= 0]


def _labels(qry, ref, src, rsrc, perp, grid, rule_only=False):
    """identity (query copy -> every reference copy of its edge) U benchmark rule; shuffle, Plucker, size grid.
    rule_only (fsp16): the benchmark rule alone = how the real cells' GT is defined (a too-noisy copy stays unlabelled)."""
    rcopies = {}
    for j, e in enumerate(rsrc):
        rcopies.setdefault(int(e), []).append(j)
    ident = set() if rule_only else {(i, j) for i, e in enumerate(src.tolist()) for j in rcopies[e]}
    rq, rr = rule_pairs(qry, ref, perp, block=400)
    pairs = np.array(sorted(ident | set(zip(rq.tolist(), rr.tolist()))), np.int64).reshape(-1, 2)
    i_q, i_r = np.random.permutation(len(qry)), np.random.permutation(len(ref))
    inv_q, inv_r = np.argsort(i_q), np.argsort(i_r)
    matches = np.stack([inv_r[pairs[:, 1]], inv_q[pairs[:, 0]]], 0).astype(np.int64)
    ref_p, matches = _snap(_plucker(ref[i_r]), matches, 0, grid)
    qry_p, matches = _snap(_plucker(qry[i_q]), matches, 1, grid)
    return ref_p, qry_p, matches


def fsp8_pair(scene=None, factors=None, grid=None):
    """scene(n_target, alpha) -> (creases, faces) normalised; None = _scene8 (fsp11 passes its own, 2026-11-06).
    factors / grid: None = FSP8_FACTORS / FSP8_GRID (fsp12 passes its own ranges and the 3200 grid, 2026-11-07)."""
    f = {k: _draw(v) for k, v in (factors or FSP8_FACTORS).items()}
    f["cover_hi"] = float(np.random.uniform(f["cover_lo"], 1.0))
    creases, faces = (scene or _scene8)(f["n_ref"], f["alpha"])
    # reference: creases (subsampled), fragments, noise, outliers
    n_cre = int(min(len(creases), max(f["n_ref"] * (1 - f["r_out"]), 30)))
    ref_c = creases[np.random.permutation(len(creases))[:n_cre]]
    sp = _par_spacing(ref_c)
    perp = float(np.clip(sp / f["perp_ratio"], 0.003, 0.12))
    rsrc = _copies(ref_c, f["dup_r"], cap=8)
    ref_obs = _noise(_cut(ref_c[rsrc], (0.5, 1.0)) if f["dup_r"] > 1.05 else ref_c[rsrc], f["ref_sdir"], f["ref_soff"] * perp)
    len_r = float(np.median(np.linalg.norm(ref_c[:, 1] - ref_c[:, 0], axis=1)))
    n_rout = int(len(ref_obs) * f["r_out"] / max(1 - f["r_out"], 0.05))
    n_rjunk = int(n_rout * np.random.uniform(0, 0.5))
    rout = [_on_faces(faces, n_rout - n_rjunk, f["alpha"], lambda: len_r * _logu(0.1, 1.5)),
            _junk(n_rjunk, np.zeros(3), 0.0, _logu(0.5, 2.0), lambda: len_r * _logu(0.1, 1.0))]
    ref = np.concatenate([ref_obs] + [x for x in rout if len(x)])
    # shared region: a ball anywhere in the scene (centre = a random crease point or a random point of the box)
    mid = ref_c.mean(1)
    ctr = (mid[np.random.randint(n_cre)] if np.random.random() < 0.7
           else np.random.uniform(mid.min(0), mid.max(0)))
    r = f["region"]; dist = np.linalg.norm(mid - ctr, axis=1)
    while (dist < r).sum() < FSP8_MIN_LABELS:
        r *= 1.25
    inside = np.nonzero(dist < r)[0]
    L = np.linalg.norm(ref_c[inside, 1] - ref_c[inside, 0], axis=1)
    w = (L / L.mean()) ** f["len_pref"]
    k = int(np.clip(round(f["observed"] * len(inside)), FSP8_MIN_LABELS, len(inside)))
    shared = inside[np.random.choice(len(inside), k, replace=False, p=w / w.sum())]
    # query: copies of the shared edges with a correlated error + jitter, cut, then outliers
    src_i = _copies(shared, f["dup_q"])
    common = _noise(ref_c[shared], f["sdir"], f["soff"] * perp)
    inl = _noise(_cut(common[src_i], (f["cover_lo"], f["cover_hi"])), f["jit"] * f["sdir"], f["jit"] * f["soff"] * perp)
    src = shared[src_i]
    n_q = int(min(len(inl) / f["q_inlier"], 14000))
    n_out = max(n_q - len(inl), 0)
    len_q = float(np.median(np.linalg.norm(inl[:, 1] - inl[:, 0], axis=1)))
    n_junk = int(n_out * f["junk"]); n_tex = n_out - n_junk
    n_near = int(n_tex * f["out_near"])
    R_out = f["out_spread"] * r
    near_faces = [fc for fc in faces if np.linalg.norm(fc[0] - ctr) < R_out + max(np.linalg.norm(fc[1]), np.linalg.norm(fc[2]))] or faces
    tex_near = _motifs(near_faces, 3 * n_near + 8, f["alpha"], len_q) if n_near else np.zeros((0, 2, 3))
    if len(tex_near):
        tex_near = tex_near[np.linalg.norm(tex_near.mean(1) - ctr, axis=1) < R_out][:n_near]
    tex_far = _motifs(faces, n_tex - len(tex_near), f["alpha"], len_q) if n_tex - len(tex_near) > 0 else np.zeros((0, 2, 3))
    jn = int(n_junk * f["out_near"])
    junk = np.concatenate([_junk(jn, ctr, 0.0, R_out, lambda: len_q * _logu(0.3, 2.0)),
                           _junk(n_junk - jn, np.zeros(3), 0.0, _logu(0.8, 3.0), lambda: len_q * _logu(0.3, 2.0))])
    rest = [x for x in (tex_near, tex_far, junk) if len(x)]
    rest = _noise(np.concatenate(rest), f["sdir"], f["soff"] * perp) if rest else np.zeros((0, 2, 3))
    qry = np.concatenate([inl, rest])
    drift_q, drift_r = np.random.random() < P_DRIFT, np.random.random() < P_DRIFT
    if drift_q:
        qry = _drift(qry, np.random.uniform(0.1, 1.0) * perp)
    if drift_r:
        ref = _drift(ref, np.random.uniform(0.1, 1.0) * perp)
    ref_p, qry_p, matches = _labels(qry, ref, src, rsrc, perp, FSP8_GRID if grid is None else grid)
    info = dict(f, n_crease=len(creases), n_ref_raw=len(ref), n_qry_raw=len(qry), n_ref=len(ref_p),
                n_qry=len(qry_p), labels=matches.shape[1], perp=perp, region_eff=r, drift_q=float(drift_q),
                drift_r=float(drift_r))
    return dict(matches=matches.astype(np.int32), plucker1=ref_p, plucker2=qry_p), info


# ══ fsp9 (and fsp10's modified pairs): fsp8 + the eight directions, set by a config ════════════════
FSP9_GRID = np.array([32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, CAP])
MIN_QUERY = 24
FSP9 = dict(
    factors=dict(
        FSP8_FACTORS,
        r_out=("U", 0.0, 0.97),       # 3: was 0.9
        region=("L", 0.03, 2.0),      # 3: was 0.05
        observed=("U", 0.03, 1.0),    # 3: was 0.1
        cover_lo=("U", 0.05, 0.9),    # 6: was 0.1
        k_min=("L", 5.0, 30.0),       # 1: label floor of this pair (fsp8: 30)
        q_budget=("L", 40.0, 14000.0),  # 2: query lines before outliers are added
        frag=("L", 1.0, 6.0),         # 6: mean pieces per observed edge
        junk=("U", 0.0, 0.3),         # 5/7: was 0.6 -- real off-reference lines are structured, and isotropic junk
                                      #      is what kept the queries 3-D (calibration 2026-11-03)
        q_struct=("U", 0.0, 0.6),     # 5: share of the query outliers that are structured
        ctr_out=("U", 0.0, 1.0),      # 8: region centre odds ~ radius^(2 ctr_out)
    ),
    p_sym=0.35, p_flat=0.5, p_shell=0.5, p_face=0.35,
    min_labels=5,
)


def _xf(S, faces, M, o=0.0):
    """Apply x -> M x + o (M orthogonal or diagonal) to segments and faces."""
    return S @ M.T + o, [(M @ c + o, M @ u, M @ v) for c, u, v in faces]


def _scene9(n_target, alpha, cfg):
    """fsp8's composition, optionally made symmetric (4) and/or squashed to room proportions (7).  Extent 1."""
    sym = "none"
    if np.random.random() < cfg["p_sym"]:
        core, cf = _scene8(n_target * np.random.uniform(0.3, 0.5), alpha)
        sym = str(np.random.choice(["c2_vert", "c2_horz", "mirror", "kfold"], p=[0.35, 0.25, 0.25, 0.15]))
        if sym == "kfold":
            k = int(np.random.choice([3, 4, 6]))
            core, cf = _xf(core, cf, np.eye(3), np.array([np.random.uniform(0.5, 1.0), 0, 0]))
            ops = [_yaw(2 * np.pi * i / k) for i in range(1, k)]
        else:
            ax = 2 if sym == "c2_horz" else 0                # shift the core off the axis / plane
            sh = np.zeros(3); sh[ax] = np.random.uniform(0.3, 0.8)
            core, cf = _xf(core, cf, np.eye(3), sh)
            ops = [np.diag([-1.0, -1.0, 1.0]) if sym == "c2_vert" else np.diag([1.0, -1.0, -1.0]) if sym == "c2_horz"
                   else np.diag([-1.0, 1.0, 1.0])]
        segs, faces = [core], list(cf)
        for M in ops:
            s_, f_ = _xf(core, cf, M); segs.append(s_); faces += f_
        if np.random.random() < 0.8:                         # an asymmetric remainder breaks the exact symmetry
            ex, ef = _scene8(n_target * np.random.uniform(0.05, 0.3), alpha)
            sc = np.random.uniform(0.1, 0.5)
            ex, ef = _xf(ex, ef, sc * np.eye(3), np.random.uniform(-1.0, 1.0, 3))
            segs.append(ex); faces += ef
        S, faces = _norm(np.concatenate(segs), faces)
    else:
        S, faces = cfg.get("scene", _scene8)(n_target, alpha)        # fsp12 passes fsp11's scene mix
    flat = np.random.random() < cfg["p_flat"]
    if flat:                                                 # room / walk proportions: height 0.15-0.6 of the width
        S, faces = _xf(S, faces, np.diag([1.0, 1.0, np.random.uniform(0.15, 0.6)]))
        if np.random.random() < cfg["p_shell"]:
            mid = S.reshape(-1, 3)
            lo, hi = mid.min(0), mid.max(0)
            s_, f_ = _box((lo + hi) / 2, (hi - lo) / 2 * 1.05, np.eye(3))
            S = np.concatenate([S, s_]); faces = faces + f_
        S, faces = _norm(S, faces)
    return S, faces, sym, flat


def _split(S, kmean, cap=8):
    """Each segment -> k ~ 1 + Poisson(kmean - 1) consecutive pieces with gaps; returns (pieces, owner)."""
    k = np.clip(1 + np.random.poisson(max(kmean - 1.0, 0.0), len(S)), 1, cap)
    own = np.repeat(np.arange(len(S)), k)
    j = np.arange(len(own)) - np.repeat(np.cumsum(k) - k, k)
    kk = k[own].astype(float)
    lo = (j + np.random.uniform(0, 0.25, len(own))) / kk
    hi = (j + 1 - np.random.uniform(0, 0.25, len(own))) / kk
    a, d = S[own, 0], S[own, 1] - S[own, 0]
    return np.stack([a + d * lo[:, None], a + d * hi[:, None]], 1), own


def _structured(n, ctr, r, alpha, len_q):
    """5: n query-only lines from a primitive composition next to the shared region, in the scene frame."""
    if n <= 0:
        return np.zeros((0, 2, 3))
    ex, _ = _scene8(max(n, 30), alpha)
    size = r * _logu(0.5, 2.0)
    d = _unit(np.random.randn(1, 3))[0]
    ex = ex @ _yaw(np.pi / 2 * np.random.randint(4)).T * size + ctr + d * r * np.random.uniform(0.3, 1.5)
    ex = ex[np.random.permutation(len(ex))[:n]]
    L = np.linalg.norm(ex[:, 1] - ex[:, 0], axis=1)
    long_ = L > 4 * len_q                                    # observed like everything else: long edges are cut
    if long_.any():
        ex[long_] = _cut(ex[long_], (0.2, 0.7))
    return ex


def fsp9_pair(cfg=FSP9):
    f = {k: _draw(v) for k, v in cfg["factors"].items()}
    f["cover_hi"] = float(np.random.uniform(f["cover_lo"], 1.0))
    k_min = int(round(f["k_min"]))
    creases, faces, sym, flat = _scene9(f["n_ref"], f["alpha"], cfg)
    # reference: as fsp8
    n_cre = int(min(len(creases), max(f["n_ref"] * (1 - f["r_out"]), 30)))
    ref_c = creases[np.random.permutation(len(creases))[:n_cre]]
    sp = _par_spacing(ref_c)
    perp = float(np.clip(sp / f["perp_ratio"], 0.003, 0.12))
    rsrc = _copies(ref_c, f["dup_r"], cap=8)
    ref_obs = _noise(_cut(ref_c[rsrc], (0.5, 1.0)) if f["dup_r"] > 1.05 else ref_c[rsrc], f["ref_sdir"], f["ref_soff"] * perp)
    len_r = float(np.median(np.linalg.norm(ref_c[:, 1] - ref_c[:, 0], axis=1)))
    n_rout = int(len(ref_obs) * f["r_out"] / max(1 - f["r_out"], 0.03))
    n_rjunk = int(n_rout * np.random.uniform(0, 0.5))
    rout = [_on_faces(faces, n_rout - n_rjunk, f["alpha"], lambda: len_r * _logu(0.1, 1.5)),
            _junk(n_rjunk, np.zeros(3), 0.0, _logu(0.5, 2.0), lambda: len_r * _logu(0.1, 1.0))]
    ref = np.concatenate([ref_obs] + [x for x in rout if len(x)])
    # shared region (8: off-centre odds; 7: optionally one face only)
    mid = ref_c.mean(1)
    rad = np.linalg.norm(mid - np.median(mid, 0), axis=1)
    w = (rad / max(rad.max(), 1e-9) + 1e-3) ** (2 * f["ctr_out"])
    face = None
    if faces and np.random.random() < cfg["p_face"]:
        fc, u, v = faces[np.random.randint(len(faces))]
        nrm = _unit(np.cross(u, v)[None])[0]
        on = np.abs((mid - fc) @ nrm) < 0.02 + 0.5 * perp
        if on.sum() >= k_min:
            face = (fc, u, v)
            idx = np.nonzero(on)[0]
            ctr = mid[idx[np.random.choice(len(idx), p=w[idx] / w[idx].sum())]]
    if face is None:
        on = np.ones(len(mid), bool)
        ctr = (mid[np.random.choice(n_cre, p=w / w.sum())] if np.random.random() < 0.7
               else np.random.uniform(mid.min(0), mid.max(0)))
    r = f["region"]; dist = np.where(on, np.linalg.norm(mid - ctr, axis=1), np.inf)
    while (dist < r).sum() < k_min:
        r *= 1.25
    inside = np.nonzero(dist < r)[0]
    L = np.linalg.norm(ref_c[inside, 1] - ref_c[inside, 0], axis=1)
    wl = (L / L.mean()) ** f["len_pref"]
    k = int(np.clip(round(f["observed"] * len(inside)), k_min, len(inside)))
    shared = inside[np.random.choice(len(inside), k, replace=False, p=wl / wl.sum())]
    # query: copies of the shared edges, correlated error, cut, fragments (6), jitter
    src_i = _copies(shared, f["dup_q"])
    common = _noise(ref_c[shared], f["sdir"], f["soff"] * perp)
    obs = _cut(common[src_i], (f["cover_lo"], f["cover_hi"]))
    obs, own = _split(obs, f["frag"])
    src_i = src_i[own]
    inl = _noise(obs, f["jit"] * f["sdir"], f["jit"] * f["soff"] * perp)
    # 2: query budget -- the inlier share q_inlier is kept, both parts shrink
    n_q = int(min(len(inl) / f["q_inlier"], 14000, f["q_budget"]))
    n_inl = int(np.clip(round(n_q * f["q_inlier"]), min(k_min, len(inl)), len(inl)))
    if n_inl < len(inl):
        keep = np.sort(np.random.choice(len(inl), n_inl, replace=False))
        inl, src_i = inl[keep], src_i[keep]
    n_q = max(n_q, n_inl)
    src = shared[src_i]
    n_out = max(n_q - len(inl), 0)
    len_q = float(np.median(np.linalg.norm(inl[:, 1] - inl[:, 0], axis=1)))
    damp = 0.3 if face is not None else 1.0                  # 7: a single-face view keeps its outliers on the face
    n_struct = int(n_out * f["q_struct"] * damp)
    n_junk = int((n_out - n_struct) * f["junk"] * damp); n_tex = n_out - n_struct - n_junk
    out_near = max(f["out_near"], 0.7) if face is not None else f["out_near"]
    n_near = int(n_tex * out_near)
    R_out = f["out_spread"] * r
    near_faces = ([face] if face is not None else
                  [fc for fc in faces if np.linalg.norm(fc[0] - ctr) < R_out + max(np.linalg.norm(fc[1]), np.linalg.norm(fc[2]))]
                  or faces)
    tex_near = _motifs(near_faces, 3 * n_near + 8, f["alpha"], len_q) if n_near else np.zeros((0, 2, 3))
    if len(tex_near):
        tex_near = tex_near[np.linalg.norm(tex_near.mean(1) - ctr, axis=1) < R_out][:n_near]
    tex_far = _motifs(faces, n_tex - len(tex_near), f["alpha"], len_q) if n_tex - len(tex_near) > 0 else np.zeros((0, 2, 3))
    jn = int(n_junk * out_near)
    junk = np.concatenate([_junk(jn, ctr, 0.0, R_out, lambda: len_q * _logu(0.3, 2.0)),
                           _junk(n_junk - jn, np.zeros(3), 0.0, _logu(0.8, 3.0), lambda: len_q * _logu(0.3, 2.0))])
    struct = _structured(n_struct, ctr, r, f["alpha"], len_q)
    rest = [x for x in (tex_near, tex_far, junk, struct) if len(x)]
    rest = _noise(np.concatenate(rest), f["sdir"], f["soff"] * perp) if rest else np.zeros((0, 2, 3))
    qry = np.concatenate([inl, rest])
    drift_q, drift_r = np.random.random() < P_DRIFT, np.random.random() < P_DRIFT
    if drift_q:
        qry = _drift(qry, np.random.uniform(0.1, 1.0) * perp)
    if drift_r:
        ref = _drift(ref, np.random.uniform(0.1, 1.0) * perp)
    ref_p, qry_p, matches = _labels(qry, ref, src, rsrc, perp, cfg.get("grid", FSP9_GRID), cfg.get("rule_only", False))
    info = dict(f, n_crease=len(creases), n_ref_raw=len(ref), n_qry_raw=len(qry), n_ref=len(ref_p),
                n_qry=len(qry_p), labels=matches.shape[1], perp=perp, region_eff=r, drift_q=float(drift_q),
                drift_r=float(drift_r), sym=["none", "c2_vert", "c2_horz", "mirror", "kfold"].index(sym),
                flat=float(flat), face=float(face is not None), n_struct=n_struct)
    return dict(matches=matches.astype(np.int32), plucker1=ref_p, plucker2=qry_p), info


# ══ fsp10: P_BASE plain fsp8 pairs + fsp9's generator with the directions toned down ═══════════════
P_BASE = 0.4
FSP10 = dict(
    factors=dict(
        FSP8_FACTORS,                  # region / observed / r_out / cover_lo = fsp8's (fsp9's slivers were unlearnable)
        k_min=("L", 15.0, 30.0),       # fsp8 30, fsp9 L(5, 30)
        q_budget=("L", 80.0, 14000.0),  # fsp9 L(40, 14000) -> more 100-800-line queries
        frag=("L", 1.0, 3.0),          # fsp9 L(1, 6): length ratio toward ScanNet++ without fsp9's overshoot
        junk=("U", 0.0, 0.45),
        q_struct=("U", 0.0, 0.5),      # fsp9 U(0, 0.6)
        ctr_out=("U", 0.0, 0.6),       # fsp9 U(0, 1)
    ),
    p_sym=0.0, p_face=0.0, p_flat=0.35, p_shell=0.3,   # fsp9 0.35, 0.35, 0.5, 0.5
    min_labels=15,
)
FSP10_COLS = sorted(set(FSP10["factors"]) | {"cover_hi", "n_crease", "n_ref_raw", "n_qry_raw", "n_ref", "n_qry", "labels",
                                             "perp", "region_eff", "drift_q", "drift_r", "sym", "flat", "face",
                                             "n_struct", "base"})


def fsp10_pair():
    if np.random.random() < P_BASE:
        pr, info = fsp8_pair()
        if pr["matches"].shape[1] < FSP8_MIN_LABELS:            # fsp8's own redraw rule
            raise ValueError("fsp8 pair below its label floor")
        info = dict(info, base=1.0)
    else:
        pr, info = fsp9_pair(FSP10)
        info = dict(info, base=0.0)
    return pr, {c: float(info.get(c, np.nan)) for c in FSP10_COLS}


# ══ fsp11: fsp8's nuisance factors and labels on a scene mix with BUILT-ENVIRONMENT structure ═══════
# Why (2026-11-06, research/fullrange_sp/struct_stats.py, evaluation/struct_stats.pkl; infinite-line, Sim(3)-invariant
# statistics per cloud): fsp8/fsp10 scenes are far less Manhattan than real man-made maps (share of lines within 10 deg of
# the 3 dominant directions, median: fsp8 0.38 vs ScanNet++ reference 0.65, Semantic3D 0.76, Spires reference 0.45), have
# a weaker dominant (vertical) direction (0.16 vs 0.25-0.40), almost no parallel repetition (near-parallel neighbours
# within 5% of the extent, median: 1 vs Semantic3D 7, p90 6 vs 21: window grids, frames, railings) and are more volumetric
# (foot-point spread min/max sv 0.56 vs 0.33-0.46). fsp9/fsp10's label-regime directions did not move the real cells
# (v116 = v114), and v102's fsp5 (which HAD indoor rooms) still leads ScanNet++ strict, so fsp11 keeps fsp8's factors
# and labels and changes only the SCENES: P_PRIM of them stay fsp8's random primitive compositions (general skill),
# the rest are gravity-aligned built environments -- streets / quads of buildings with v2 facade detail (window grids
# with recessed second frames, sills, string courses, cornices, doors), poles and railings, and rooms (doors and
# windows with frames, skirting, shelving, ceiling panels, furniture), Manhattan up to a per-scene yaw jitter.
P_PRIM = 0.4
P_ROOM = 0.35                      # of the built-environment scenes; the rest are outdoor (street / quad / block)
_LAST_SCENE = [0.0]


def _railing(p0, p1, h, n, up):
    """Top + bottom rail and n balusters / posts between p0 and p1 (repeated parallel verticals)."""
    out = [np.stack([p0 + up * h, p1 + up * h])]
    if np.random.random() < 0.5:
        out.append(np.stack([p0 + up * 0.1 * h, p1 + up * 0.1 * h]))
    for t in np.linspace(0, 1, n):
        p = p0 + t * (p1 - p0); out.append(np.stack([p, p + up * h]))
    return out


def _building(c, half, R, segs, faces):
    s, f = _box(c, half, R); segs.append(s); faces += f
    for fc, fu, fv in f:                                           # vertical faces get v2 facade detail
        zu, zv = abs(_unit(fu[None])[0][2]), abs(_unit(fv[None])[0][2])
        if max(zu, zv) < 0.9 or np.random.random() < 0.15:
            continue
        hu, vv = (fv, fu) if zu > zv else (fu, fv)
        d = _facade(fc, hu, vv, _unit((fc - c)[None])[0], v2=True)
        if d:
            segs.append(np.stack(d))
    top = c + R[:, 2] * half[2]
    u = np.random.random()
    if u < 0.35:                                                   # gable: ridge + 4 rafters
        rise = np.random.uniform(0.2, 0.6) * min(half[0], half[1]); la = 0 if half[0] > half[1] else 1
        e = R[:, la] * half[la]; o = R[:, 1 - la] * half[1 - la]; rr = top + R[:, 2] * rise
        segs.append(np.stack([np.stack([rr - e, rr + e])] + [np.stack([rr + sx * e, top + sx * e + so * o])
                                                             for sx in (-1, 1) for so in (-1, 1)]))
    elif u < 0.7:                                                  # flat roof with a parapet (offset rectangle)
        hp = np.random.uniform(0.3, 1.2); ins = np.random.uniform(0.0, 0.4)
        s2, _ = _box(top + R[:, 2] * hp / 2, np.array([half[0] - ins, half[1] - ins, hp / 2]), R); segs.append(s2)
    if np.random.random() < 0.15:                                  # tower (+ spire)
        tw = np.random.uniform(2.5, 5.0); th = np.random.uniform(5, 18)
        tc = top + R[:, 0] * np.random.uniform(-0.6, 0.6) * half[0] + R[:, 1] * np.random.uniform(-0.6, 0.6) * half[1] + R[:, 2] * th / 2
        _building(tc, np.array([tw / 2, tw / 2, th / 2]), R, segs, faces)
        if np.random.random() < 0.5:
            tt = tc + R[:, 2] * th / 2; apex = tt + R[:, 2] * np.random.uniform(6, 25)
            segs.append(np.stack([np.stack([tt + R @ np.array([sx * tw / 2, sy * tw / 2, 0]), apex])
                                  for sx in (-1, 1) for sy in (-1, 1)]))


def _scene_city(n_target, alpha):
    """Street (two facing rows), quad (around a court) or block; buildings until >= n_target lines (<= 40). Metres,
    z up; buildings aligned to the site axes with probability max(alpha, 0.6), else a small yaw."""
    segs, faces = [], []
    Rs = _yaw(np.random.uniform(0, 2 * np.pi)); up = Rs[:, 2]
    layout = np.random.choice(["street", "quad", "block"], p=[0.45, 0.35, 0.2])
    p_al = max(alpha, 0.6)
    site = np.array([_logu(25, 120), _logu(12, 40) if layout == "street" else _logu(25, 90)])
    for i in range(40):
        if sum(len(x) for x in segs) >= n_target and i:
            break
        L = _logu(8, 40); D = _logu(6, 18); Hh = _logu(4, 25)
        if layout == "block":
            pos = np.r_[np.random.uniform(-0.5, 0.5, 2) * site, Hh / 2]; ax = np.random.randint(2)
        else:
            if layout == "street":
                ax, sg = 1, np.random.choice([-1, 1])
            else:
                side = np.random.randint(4); ax, sg = side % 2, (1 if side < 2 else -1)
            pos = np.zeros(3); pos[1 - ax] = np.random.uniform(-0.55, 0.55) * site[1 - ax]
            pos[ax] = sg * (site[ax] / 2 + D / 2); pos[2] = Hh / 2
        half = np.array([L / 2, D / 2, Hh / 2]) if ax == 1 else np.array([D / 2, L / 2, Hh / 2])
        R = Rs if np.random.random() < p_al else Rs @ _yaw(np.random.uniform(-0.5, 0.5))
        _building(R @ pos if R is Rs else Rs @ pos, half, R, segs, faces)
    for _ in range(np.random.randint(2, 10)):                       # kerbs / path edges
        ax = np.random.randint(2); off = np.random.uniform(-0.5, 0.5) * site[1 - ax]; ln = np.random.uniform(0.3, 1.0) * site[ax]
        a = np.zeros(3); b = np.zeros(3); a[ax], b[ax] = -ln / 2, ln / 2; a[1 - ax] = b[1 - ax] = off
        segs.append(np.stack([np.stack([Rs @ a, Rs @ b])]))
        if np.random.random() < 0.5:                                # double kerb (step)
            segs.append(np.stack([np.stack([Rs @ a + up * 0.15, Rs @ b + up * 0.15])]))
    if np.random.random() < 0.6:                                    # poles in a row (lamp posts / bollards)
        ax = np.random.randint(2); n = np.random.randint(3, 15); off = np.random.uniform(-0.5, 0.5) * site[1 - ax]
        hp = _logu(0.8, 8.0)
        for t in np.linspace(-0.45, 0.45, n):
            p = np.zeros(3); p[ax] = t * site[ax]; p[1 - ax] = off; p = Rs @ p
            segs.append(np.stack([np.stack([p, p + up * hp])]))
    if np.random.random() < 0.4:                                    # railing / fence along a site edge
        ax = np.random.randint(2); off = np.random.choice([-0.5, 0.5]) * site[1 - ax]
        p0 = np.zeros(3); p1 = np.zeros(3); p0[ax], p1[ax] = -0.45 * site[ax], 0.45 * site[ax]; p0[1 - ax] = p1[1 - ax] = off
        segs.append(np.stack(_railing(Rs @ p0, Rs @ p1, np.random.uniform(0.8, 2.0), np.random.randint(5, 60), up)))
    for _ in range(np.random.randint(0, 12)):                       # vehicles / kiosks: small boxes on the ground
        h = np.array([_logu(0.8, 3.0), _logu(0.6, 1.5), _logu(0.5, 1.5)])
        p = np.r_[np.random.uniform(-0.5, 0.5, 2) * site, h[2]]
        s_, f_ = _box(Rs @ p, h, Rs @ _yaw(np.random.choice([0, np.pi / 2]) + np.random.normal(0, 0.1))); segs.append(s_); faces += f_
    faces.append((np.zeros(3), Rs[:, 0] * site[0] / 2, Rs[:, 1] * site[1] / 2))   # ground plane
    return np.concatenate(segs), faces


def _frame(c, eu, ev, nrm, w, h, depth, segs):
    """Door / window opening: outer rectangle + a recessed inner rectangle (the reveal), optional head / sill."""
    for ctr, a, b in ((c, w, h), (c - nrm * depth, max(w - 0.05, 0.05), max(h - 0.05, 0.05))):
        P4 = [ctr + s1 * a * eu + s2 * b * ev for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        segs.append(np.stack([np.stack([P4[i], P4[(i + 1) % 4]]) for i in range(4)]))


def _scene_room(n_target, alpha):
    """1-4 adjacent rooms (z up): shell, door / window frames with reveals, skirting, shelving (repeated boards),
    ceiling panels, furniture boxes; until >= n_target lines (<= 60 furniture items). Metres."""
    segs, faces = [], []
    Rs = _yaw(np.random.uniform(0, 2 * np.pi)); up = Rs[:, 2]
    H = np.random.uniform(2.4, 3.6); x0 = 0.0
    rooms = []
    for _ in range(np.random.randint(1, 5)):
        W, D = _logu(2.5, 12), _logu(2.5, 10)
        rooms.append((np.array([x0 + W / 2, 0.0, H / 2]), np.array([W / 2, D / 2, H / 2]))); x0 += W
    for c, half in rooms:
        s, f = _box(Rs @ c, half, Rs); segs.append(s); faces += f
        for fc, fu, fv in f:
            zu, zv = abs(_unit(fu[None])[0][2]), abs(_unit(fv[None])[0][2])
            if max(zu, zv) < 0.9:
                if np.random.random() < 0.4 and fc @ up > (Rs @ c) @ up:          # ceiling panels / light grid
                    segs.append(np.stack(_grid_on_face(fc, fu, fv, alpha)))
                continue
            hu, vv = (fv, fu) if zu > zv else (fu, fv)
            eu, ev = _unit(hu[None])[0], _unit(vv[None])[0]; Wf = 2 * np.linalg.norm(hu)
            nrm = _unit((fc - Rs @ c)[None])[0]
            base = fc - vv
            if np.random.random() < 0.7:                               # skirting board: two horizontals
                for z in (0.0, np.random.uniform(0.06, 0.15)):
                    segs.append(np.stack([np.stack([base - hu + up * z - nrm * 0.01, base + hu + up * z - nrm * 0.01])]))
            for _ in range(np.random.randint(0, 3)):                   # doors
                w = np.random.uniform(0.4, 0.75); h = np.random.uniform(0.95, 1.1)
                x = np.random.uniform(-1, 1) * max(Wf / 2 - w, 0)
                _frame(base + eu * x + up * h, eu, ev, nrm, w, h, np.random.uniform(0.03, 0.12), segs)
            for _ in range(np.random.randint(0, 4)):                   # windows (+ mullion / transom)
                w = np.random.uniform(0.3, 1.2); h = np.random.uniform(0.4, 0.9)
                x = np.random.uniform(-1, 1) * max(Wf / 2 - w, 0); z = np.random.uniform(0.9, 1.6) + h / 2 * 0.5
                cc = base + eu * x + up * z; _frame(cc, eu, ev, nrm, w, h, np.random.uniform(0.05, 0.25), segs)
                if np.random.random() < 0.5:
                    segs.append(np.stack([np.stack([cc - ev * h, cc + ev * h])]))
    n, guard = sum(len(x) for x in segs), 0
    lo = np.array([0.0, -rooms[0][1][1], 0.0]); hi = np.array([x0, rooms[0][1][1], H])
    while n < n_target and guard < 60:                                  # furniture until the line budget is met
        guard += 1
        p = np.random.uniform(lo, hi); kind = np.random.random()
        Rf = Rs if np.random.random() < max(alpha, 0.7) else Rs @ _yaw(np.random.uniform(0, 2 * np.pi))
        if kind < 0.3:                                                  # shelving: boards = repeated horizontals
            h = np.array([_logu(0.3, 1.2), _logu(0.15, 0.4), _logu(0.6, 1.2)]); p[2] = h[2]
            s_, f_ = _box(Rs @ p, h, Rf); segs.append(s_); faces += f_
            for z in np.linspace(-h[2], h[2], np.random.randint(3, 8))[1:-1]:
                q = Rs @ p + Rf[:, 2] * z
                segs.append(np.stack([np.stack([q - Rf[:, 0] * h[0] + Rf[:, 1] * h[1], q + Rf[:, 0] * h[0] + Rf[:, 1] * h[1]])]))
        elif kind < 0.6:                                                # table / desk: top box + 4 legs
            h = np.array([_logu(0.3, 1.2), _logu(0.3, 0.8), 0.02]); zt = np.random.uniform(0.4, 1.0); p[2] = zt
            s_, f_ = _box(Rs @ p, h, Rf); segs.append(s_); faces += f_
            for sx in (-1, 1):
                for sy in (-1, 1):
                    q = Rs @ p + Rf @ np.array([sx * h[0] * 0.9, sy * h[1] * 0.9, 0])
                    segs.append(np.stack([np.stack([q, q - up * zt])]))
        else:                                                           # cabinet / bed / sofa / appliance
            h = np.array([_logu(0.2, 1.2), _logu(0.2, 1.0), _logu(0.2, 1.0)]); p[2] = h[2]
            s_, f_ = _box(Rs @ p, h, Rf); segs.append(s_); faces += f_
        n = sum(len(x) for x in segs)
    return np.concatenate(segs), faces


def _scene11(n_target, alpha, p_prim=None):
    u = np.random.random()
    if u < (P_PRIM if p_prim is None else p_prim):
        _LAST_SCENE[0] = 0.0
        return _scene8(n_target, alpha)
    room = np.random.random() < P_ROOM
    _LAST_SCENE[0] = 2.0 if room else 1.0
    S, faces = (_scene_room if room else _scene_city)(n_target, alpha)
    S = S[np.linalg.norm(S[:, 1] - S[:, 0], axis=1) > 1e-6]
    if np.random.random() < 0.3:                                        # a few fsp8 primitives as clutter, same frame
        Sp, fp = _scene8(max(20, int(0.1 * len(S))), alpha)
        E, c = _radius(S); k = _logu(0.05, 0.3)
        S = np.concatenate([S, Sp * E * k + c + np.random.uniform(-0.5, 0.5, 3) * E])
    return _norm(S, faces)


def fsp11_pair():
    pr, info = fsp8_pair(scene=_scene11)
    return pr, dict(info, scene=_LAST_SCENE[0])


# ══ fsp12: fsp11's built-environment scenes + the learnable fsp9/fsp10 directions, capped at 3200 ═════
# Ruey 2026-11-07: "regenerate the dataset according to the past findings and the new dataset with Semantic3D", "train it
# from scratch".  The new evaluation cells (q3200: every query <= 3200 lines -- long ScanNet++ / Spires sequences split
# by time; Spires reference = a 15 m corridor around the walk) against fsp11 (research/fullrange_sp/calib_synth.py with
# CALIB_Q3200=1, evaluation/fsp12_calib/), medians real vs fsp11: query centre offset 0.29-0.54 vs 0.20 (time pieces see an
# off-centre part of the reference), query flatness 0.19-0.38 vs 0.53 (flat: 29-87% of real pairs vs 11%), off-reference
# query lines on the reference axes 0.26-0.29 vs 0.07 and locally coherent 0.09-0.12 vs 0 (structured clutter), query
# 100-1000 lines vs 1536, reference 380-2300 vs 1024, fragmented (length ratio < 0.5) 77% of ScanNet++ vs 7%.  Past
# findings: fsp11's scenes gave the best totals (v117); of fsp9's directions only structured outliers were learnable, while
# symmetric cores, single-face views and < 30 labels stayed at the floor (v115) -> fsp12 = fsp9's pair builder with
# fsp11's scene mix (built environments 70%, closer to Semantic3D's Manhattan share), FULL-RANGE factors (fsp8's ranges +
# fsp9's learnable directions at full extent: off-centre regions, structured outliers, fragments, small queries), flat
# scenes at fsp9's rate, symmetry and single faces OFF, label floor 30 (fsp8), and a size grid topping at 3200 (the new cap).
CAP12 = 3200
FSP12_GRID = np.array([32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560, CAP12])
P12_PRIM = 0.3
FSP12 = dict(
    factors=dict(                      # FULL RANGE (Ruey 2026-11-07, "make this dataset full range"): every factor at the
        FSP8_FACTORS,                  # widest range that was learnable -- fsp8's ranges (incl. n_ref up to 12000 and its
                                       # region / observed / r_out / cover_lo: fsp9's slivers were not learnable) widened
                                       # by fsp9's learnable directions at fsp9's full extent
        k_min=("U", 30.0, 30.0),       # fsp8's floor (fewer labels were unlearnable in fsp9)
        q_budget=("L", 40.0, 14000.0),  # fsp9: queries down to 40 lines
        frag=("L", 1.0, 6.0),          # fsp9: up to 6 pieces per observed edge
        junk=("U", 0.0, 0.6),          # fsp8's range
        q_struct=("U", 0.0, 0.6),      # fsp9: structured query-only outliers (the learnable fsp9 direction)
        ctr_out=("U", 0.0, 1.0),       # fsp9: off-centre shared regions (time pieces)
    ),
    p_sym=0.0, p_face=0.0, p_flat=0.5, p_shell=0.3,
    min_labels=30,
    scene=lambda n, a: _scene11(n, a, P12_PRIM),
    grid=FSP12_GRID,
)
FSP12_COLS = sorted(set(FSP12["factors"]) | {"cover_hi", "n_crease", "n_ref_raw", "n_qry_raw", "n_ref", "n_qry", "labels",
                                             "perp", "region_eff", "drift_q", "drift_r", "sym", "flat", "face", "n_struct",
                                             "scene"})


def fsp12_pair():
    pr, info = fsp9_pair(FSP12)
    return pr, {c: float(dict(info, scene=_LAST_SCENE[0]).get(c, np.nan)) for c in FSP12_COLS}


# ══ fsp13: fsp11 + near-twin scenes against the 180 deg flips ═══════════════════════════════════════
# Ruey 2026-11-08/09: "the flip is the major problem and let's tackle that in our next dataset", "generate it".  Evidence
# (evaluation/solver_tune_v117/{why,confidence}.pkl, v117 on the q3200 cells): flips (rotation error > 150 deg, median 178)
# are the largest failure class (ScanNet++ 26%, space 34-46%, Spires 44% of failures); on flipped pairs the top-300
# correspondences agree in DIRECTION (27%) but not in POSITION (5%) -- each query line is matched to a parallel line at the
# 180-deg-rotated place, and on Spires flips carry more inliers than successes (confident false consensus).  The flip axis
# (2026-11-09, axis of R_est R_gt^T in the gravity-aligned reference frame) is horizontal (|z| < 0.3) for 48-70% of flips
# and vertical (|z| > 0.9) for 25-33%: upside-down rooms/walks, whose shell maps onto itself.  The matcher is O(3)-invariant
# (every feature is built from dot products), so it has no notion of up or of handedness: a 180-deg twin is just geometry,
# whatever the axis.  fsp9's symmetric cores (exact copies, 20% with no remainder, incl. mirror planes -- which an
# O(3)-invariant net can never separate) were unlearnable (v115).  fsp13 = fsp11 (v117's data: fsp8 factors, labels and
# grid, fsp11's scene mix) where P_TWIN of the scenes are NEAR-TWINS: the scene is cut in two by a plane near its
# centre and one side is completed by its 180-deg rotation about an axis in that plane (a Manhattan axis of the scene:
# vertical, horizontal or random, 1/3 each) -- proper rotations only, no mirrors -- and the symmetry is broken by CUES the
# matcher can learn to use: each side loses a share p_break of its lines independently (distributed asymmetry, so cues lie
# inside most shared regions) and n_cue small unique primitive clusters are added.  FULL RANGE, not calibrated to the cells
# (Ruey 2026-11-09: "don't rely on calibrating against the dataset, use full range"): axis 1/3 each, axis offset from the
# centre U(-0.3, 0.3) (scene radius 1), p_break U(0.02, 0.9) (near-exact twin -> barely symmetric; never exact: an exact
# twin has no answer), n_cue 0-8, cue size L(0.02, 0.5).  Labels are fsp8's
# (identity U the geometric rule), so a line's twin is never a label: the plan loss penalises exactly the flip matches.
P_TWIN = 0.5
TWIN_AXIS = (1 / 3, 1 / 3, 1 / 3)  # vertical / horizontal Manhattan axis / random (full range)
_TWIN_DEBUG = [None]
_TWIN_NONE = dict(twin=0.0, twin_axis=np.nan, twin_off=np.nan, p_break=np.nan, n_cue=np.nan, twin_share=np.nan)
_LAST_TWIN = [dict(_TWIN_NONE)]


def _manhattan_h(S):
    """Dominant horizontal direction of a segment set (length-weighted mode of the azimuth modulo 90 deg)."""
    d = S[:, 1] - S[:, 0]; L = np.linalg.norm(d[:, :2], axis=1)
    if L.sum() < 1e-9:
        return np.array([1.0, 0.0, 0.0])
    th = np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi / 2)
    h, e = np.histogram(th, bins=36, range=(0, np.pi / 2), weights=L)
    a = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2
    near = np.abs(np.angle(np.exp(4j * (th - a)))) < np.radians(40)        # within 10 deg of the mode (4x angles)
    a = np.angle((L[near] * np.exp(4j * th[near])).sum()) / 4                # refine: length-weighted circular mean
    return np.array([np.cos(a), np.sin(a), 0.0])


def _twin(S, faces, alpha):
    """Near-twin of a normalised scene: one side + its 180-deg rotation about an axis near the centre, then cues.
    Returns None (caller keeps the plain scene) when too little of the scene lies on the kept side."""
    S_in = S
    pts = S.reshape(-1, 3); o = (pts.min(0) + pts.max(0)) / 2
    h1 = _manhattan_h(S); h2 = np.cross([0.0, 0.0, 1.0], h1); z = np.array([0.0, 0.0, 1.0])
    u = np.random.random()
    if u < TWIN_AXIS[0]:
        kind, a = 0, z; n = (h1, h2)[np.random.randint(2)]
    elif u < TWIN_AXIS[0] + TWIN_AXIS[1]:
        kind = 1; a = (h1, h2)[np.random.randint(2)]; n = (z, np.cross(a, z))[np.random.randint(2)]
    else:
        kind, a = 2, _unit(np.random.randn(1, 3))[0]; n = _perp_dir(a[None])[0]
    n = _unit((n - (n @ a) * a)[None])[0]
    off = float(np.random.uniform(-0.3, 0.3)); o = o + off * n          # the axis need not pass through the centre
    # clip every segment to the half-space n.(x - o) >= 0
    s0, s1 = (S[:, 0] - o) @ n, (S[:, 1] - o) @ n
    keep = (s0 >= 0) | (s1 >= 0)
    S, s0, s1 = S[keep].copy(), s0[keep], s1[keep]
    t = np.clip(s0 / np.where(np.abs(s0 - s1) > 1e-12, s0 - s1, 1e-12), 0, 1)[:, None]
    cut = S[:, 0] + t * (S[:, 1] - S[:, 0])
    S[s0 < 0, 0] = cut[s0 < 0]; S[s1 < 0, 1] = cut[s1 < 0]
    S = S[np.linalg.norm(S[:, 1] - S[:, 0], axis=1) > 1e-6]
    C = 2 * np.outer(a, a) - np.eye(3)                                  # 180-deg rotation about a (det +1)
    Sc = (S - o) @ C.T + o
    fh = [f for f in faces if (f[0] - o) @ n >= 0]
    faces = fh + [(C @ (c - o) + o, C @ fu, C @ fv) for c, fu, fv in fh]
    pb = float(np.random.uniform(0.02, 0.9))
    k0, k1 = np.random.random(len(S)) > pb / 2, np.random.random(len(Sc)) > pb / 2
    share = float((k0 & k1).sum() * 2 / max(k0.sum() + k1.sum(), 1))  # share of kept lines whose twin is kept too
    if k0.sum() + k1.sum() < max(20, 0.1 * len(S_in)):
        return None
    segs = [S[k0], Sc[k1]]
    n_cue = int(np.random.randint(0, 9))
    mids = np.concatenate(segs).mean(1)
    for _ in range(n_cue):                                              # unique small clusters next to the structure
        Sp, fp = _scene8(int(np.random.randint(8, 60)), alpha)          # (the input scene has radius 1)
        k = _logu(0.02, 0.5); c = mids[np.random.randint(len(mids))] + np.random.uniform(-0.1, 0.1, 3)
        segs.append(Sp * k + c); faces = faces + [(fc * k + c, fu * k, fv * k) for fc, fu, fv in fp]
    _LAST_TWIN[0] = dict(twin=1.0, twin_axis=float(kind), twin_off=off, p_break=pb, n_cue=float(n_cue), twin_share=share)
    S = np.concatenate(segs); E, c = _radius(S)                         # = _norm's own normalisation
    _TWIN_DEBUG[0] = (a, (o - c) / E)                                   # axis + a point on it, normalised (tests only)
    return _norm(S, faces, c, E)


def _scene13(n_target, alpha):
    S, faces = _scene11(n_target, alpha)
    _LAST_TWIN[0] = dict(_TWIN_NONE)
    if np.random.random() < P_TWIN:
        tw = _twin(S, faces, alpha)
        # < FSP8_MIN_LABELS lines would hang fsp8_pair's region growth (`while (dist < r).sum() < FSP8_MIN_LABELS`) forever
        # (2026-11-10: shards 1 and 12 of the train split hung); no draw is consumed here, so every other pair is unchanged.
        if tw is not None and len(tw[0]) >= FSP8_MIN_LABELS:
            return tw
        _LAST_TWIN[0] = dict(_TWIN_NONE)
    return S, faces


def fsp13_pair():
    pr, info = fsp8_pair(scene=_scene13)
    return pr, dict(info, scene=_LAST_SCENE[0], **_LAST_TWIN[0])


# ══ fsp14: CELL-MIMICKING factors (an empirical factor bank fitted to the three evaluation cells) ══════
# Ruey 2026-11-23: "just to sanity check the model, generate a synthetic dataset that mimics the distribution of our three
# cells, then launch a training of the current architecture on it".  (Overrides, for this dataset only, the 2026-11-09
# "use full range" rule.)  Calibration by matching, not by hand (research/fullrange_sp/calib_bank.py):
#   1. POOL: fsp12's builder at full range (+ label floor 10, 40% primitive scenes) records every pair's factors, scene kind
#      and flat flag (generator 'fsp14pool');
#   2. the structural statistics of calib_synth.py (sizes, labels, inlier shares, length ratio, flatness, off-centre query,
#      off-reference clutter share / axis alignment / coherence) of every REAL pair of the current cells (q3200, per-query-map
#      gate 0.3) and of every pool pair, standardised; each real pair takes its K nearest pool pairs;
#   3. the BANK = those pool pairs' factor vectors, weighted so the cell groups get ScanNet++ 0.5 / space 0.35 / Spires 0.15;
#   4. fsp14 draws a bank entry, jitters its factors (log-normal 0.075 / 2.5% of the range, FSP14_JIT), forces its scene kind and flat flag
#      and builds a NEW scene with them -- the joint factor distribution of cell-like pairs, not single marginals.
P14_PRIM = 0.4
_FORCE14 = [None]                  # (scene kind 0 prim / 1 city / 2 room, flat 0/1) for the pair being built
FSP14_POOL = dict(FSP12, factors=dict(FSP12["factors"], k_min=("L", 10.0, 30.0)), min_labels=10,
                  scene=lambda n, a: _scene14(n, a))
FSP14_COLS = sorted(set(FSP14_POOL["factors"]) | {"cover_hi", "n_crease", "n_ref_raw", "n_qry_raw", "n_ref", "n_qry",
                                                  "labels", "perp", "region_eff", "drift_q", "drift_r", "flat", "n_struct",
                                                  "scene", "bank"})
FSP14_BANK = os.environ.get("FSP14_BANK", str(_ROOT.parent.parent / "evaluation/fsp14_calib/bank_final.npz"))
_BANK14 = [None]
JIT14 = float(os.environ.get("FSP14_JIT", 0.025))   # factor jitter: log-normal 3*JIT14 / JIT14 of the range


def _scene14(n_target, alpha):
    kind = None if _FORCE14[0] is None else _FORCE14[0][0]
    if kind is None:
        return _scene11(n_target, alpha, P14_PRIM)
    _LAST_SCENE[0] = float(kind)
    if kind == 0:
        return _scene8(n_target, alpha)
    S, faces = (_scene_room if kind == 2 else _scene_city)(n_target, alpha)      # = _scene11 with the kind fixed
    S = S[np.linalg.norm(S[:, 1] - S[:, 0], axis=1) > 1e-6]
    if np.random.random() < 0.3:
        Sp, fp = _scene8(max(20, int(0.1 * len(S))), alpha)
        E, c = _radius(S); k = _logu(0.05, 0.3)
        S = np.concatenate([S, Sp * E * k + c + np.random.uniform(-0.5, 0.5, 3) * E])
    return _norm(S, faces)


def fsp14pool_pair():
    _FORCE14[0] = None
    pr, info = fsp9_pair(FSP14_POOL)
    return pr, {c: float(dict(info, scene=_LAST_SCENE[0], bank=-1).get(c, np.nan)) for c in FSP14_COLS}


def fsp14_pair():
    return _bank_pair(FSP14_BANK, _BANK14)


# ══ fsp15: fsp14's method refitted to the SETTLED evaluation set (Ruey 2026-11-27: "make a new synthetic dataset with distribution
# according to this dataset") = crease ScanNet++ q3200, Spires pr6k32 at gate 0.05, space segmentation-masked queries + ICP flash refs
# at gate 0.3; bank = evaluation/fsp15_calib/bank_final.npz (calib_bank.py, pool = fsp14's pool + its two calibration samples).
FSP15_BANK = os.environ.get("FSP15_BANK", str(_ROOT.parent.parent / "evaluation/fsp15_calib/bank_final.npz"))
_BANK15 = [None]


def fsp15_pair():
    return _bank_pair(FSP15_BANK, _BANK15)


# ══ fsp16: fsp15 with ONE BANK PER CELL GROUP + per-group noise multipliers fitted by a real-vs-synthetic classifier ═════
# Ruey 2026-11-28: fsp15 lost to v124 ("the goal is to have one that work ... performing well although cheated with
# distribution"); diagnosis (research/studies/fsp15_diag/): real maps are separable from fsp15 at the encoder input (map AUC .98-1.0),
# angular exactness and label looseness differ, and in OPPOSITE directions per cell (Spires more Manhattan, ScanNet++/space less).
# So: a bank per group (calib_bank.py --group; evaluation/fsp16_calib/bank_<group>.npz), a group drawn per pair (FSP16_W), and
# per-group multipliers on the noise factors (FSP16_KNOBS json: {group: {factor: x}}, applied after the bank jitter, NOT clipped
# to fsp8's ranges), fitted by research/studies/fsp16_calib/knob_search.py to minimise the classifier AUC.
FSP16_GROUPS = ("ScanNet++", "space", "spires")
FSP16_W = [float(x) for x in os.environ.get("FSP16_W", "0.5,0.35,0.15").split(",")]
FSP16_DIR = os.environ.get("FSP16_DIR", str(_ROOT.parent.parent / "evaluation/fsp16_calib"))
_BANK16 = {g: [None] for g in FSP16_GROUPS}
_KNOBS16 = [None]
FSP16_RULE_ONLY = os.environ.get("FSP16_RULE_ONLY", "1") == "1"   # labels = the real GT rule only


def fsp16_pair():
    if _KNOBS16[0] is None:
        k = os.environ.get("FSP16_KNOBS", f"{FSP16_DIR}/knobs.json")
        _KNOBS16[0] = json.loads(k) if k.strip().startswith("{") else (json.load(open(k)) if os.path.exists(k) else {})
    g = FSP16_GROUPS[int(np.random.choice(3, p=np.array(FSP16_W) / sum(FSP16_W)))]
    pr, info = _bank_pair(f"{FSP16_DIR}/bank_{g}.npz", _BANK16[g], scale=_KNOBS16[0].get(g), rule_only=FSP16_RULE_ONLY)
    info["group"] = float(FSP16_GROUPS.index(g))
    return pr, info


def _bank_pair(path, cache, scale=None, rule_only=False):
    if cache[0] is None:
        b = np.load(path)
        cache[0] = (b["F"], list(b["cols"]), b["kind"], b["flat"], b["w"] / b["w"].sum())
    F, cols, kind, flat, w = cache[0]
    i = int(np.random.choice(len(w), p=w))
    fac = {}
    for j, c in enumerate(cols):
        typ, lo, hi = FSP14_POOL["factors"][c]
        v = (F[i, j] * np.exp(np.random.normal(0, 3 * JIT14)) if typ == "L"
             else F[i, j] + np.random.normal(0, JIT14 * (hi - lo)))
        v = float(np.clip(v, lo, hi))
        if scale and c in scale:                               # noise factors unclipped; structural ones kept in range
            v *= float(scale[c])
            if c not in ("sdir", "soff", "ref_sdir", "ref_soff", "jit"):
                v = float(np.clip(v, lo, hi))
        fac[c] = ("U", v, v)
    _FORCE14[0] = (int(kind[i]), int(flat[i]))
    cfg = dict(FSP14_POOL, factors=fac, p_flat=float(flat[i]), rule_only=rule_only)
    try:
        pr, info = fsp9_pair(cfg)
    finally:
        _FORCE14[0] = None
    return pr, {c: float(dict(info, scene=float(kind[i]), bank=i).get(c, np.nan)) for c in FSP14_COLS}


# ══ packed writer (fsp8 / fsp9 / fsp10 / fsp11 / fsp12) ═════════════════════════════════════════════
def _ok9(cfg):
    return lambda pr: pr["matches"].shape[1] >= cfg["min_labels"] and len(pr["plucker2"]) >= MIN_QUERY


GENERATORS = {   # pair() -> (pair, info); ok(pair) = accept; CLI defaults
    "fsp8": dict(pair=fsp8_pair, ok=lambda pr: pr["matches"].shape[1] >= FSP8_MIN_LABELS, n_train=300_000, seed=31),
    "fsp9": dict(pair=fsp9_pair, ok=_ok9(FSP9), n_train=300_000, seed=41),
    "fsp10": dict(pair=fsp10_pair, ok=_ok9(FSP10), n_train=200_000, seed=51),
    "fsp11": dict(pair=fsp11_pair, ok=lambda pr: pr["matches"].shape[1] >= FSP8_MIN_LABELS, n_train=300_000, seed=61),
    "fsp12": dict(pair=fsp12_pair, ok=_ok9(FSP12), n_train=300_000, seed=71),
    "fsp13": dict(pair=fsp13_pair, ok=lambda pr: pr["matches"].shape[1] >= FSP8_MIN_LABELS, n_train=300_000, seed=81),
    "fsp14pool": dict(pair=fsp14pool_pair, ok=_ok9(FSP14_POOL), n_train=8_000, seed=91),
    "fsp14": dict(pair=fsp14_pair, ok=_ok9(FSP14_POOL), n_train=300_000, seed=101),
    "fsp15": dict(pair=fsp15_pair, ok=_ok9(FSP14_POOL), n_train=300_000, seed=111),
    "fsp16": dict(pair=fsp16_pair, ok=_ok9(FSP14_POOL), n_train=300_000, seed=121),
}


def _worker(args):
    gen, n, seed, path = args
    pair, ok = GENERATORS[gen]["pair"], GENERATORS[gen]["ok"]
    np.random.seed(seed)
    out, infos = {k: [] for k in ("matches", "plucker1", "plucker2")}, []
    while len(infos) < n:
        try:
            pr, info = pair()
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
        if not ok(pr):
            continue
        for k in out:
            out[k].append(pr[k])
        infos.append(info)
    np.savez(path, **{f"{k}_off": np.r_[0, np.cumsum([x.shape[1 if k == "matches" else 0] for x in v])] for k, v in out.items()},
             **{k: np.concatenate(v, 1 if k == "matches" else 0) for k, v in out.items()},
             info=np.array([[i[c] for c in sorted(infos[0])] for i in infos], np.float64), info_cols=np.array(sorted(infos[0])))
    return path


def write_split(gen, out_dir, n_pairs, workers, chunk, seed):
    shard = out_dir + ".shards"
    os.makedirs(shard, exist_ok=True)
    tasks = [(gen, min(chunk, n_pairs - i), seed + 7919 * (i // chunk), os.path.join(shard, f"{i // chunk:05d}.npz"))
             for i in range(0, n_pairs, chunk)]
    todo = [t for t in tasks if not os.path.exists(t[3])]               # resumable
    t0, done = time.time(), len(tasks) - len(todo)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_worker, todo):
            done += 1
            print(f"  {os.path.basename(out_dir)}: shard {done}/{len(tasks)} "
                  f"({(done - len(tasks) + len(todo)) * chunk / (time.time() - t0):.1f} pairs/s)", flush=True)
    # concatenate shards into packed_v1, one variable at a time (memory-mapped)
    pk, tmp = os.path.join(out_dir, "packed_v1"), os.path.join(out_dir, "packed_v1.tmp")
    os.makedirs(tmp, exist_ok=True)
    files = [t[3] for t in tasks]
    for var, ax in (("matches", 1), ("plucker1", 0), ("plucker2", 0)):
        lens, total, dt = [], 0, None
        for p in files:
            z = np.load(p); o = z[f"{var}_off"]; lens.append(np.diff(o)); total += int(o[-1]); dt = z[var].dtype
        shape = (2, total) if ax == 1 else (total, 6)
        arr = np.lib.format.open_memmap(os.path.join(tmp, f"{var}.npy"), "w+", dt, shape)
        pos = 0
        for p in files:
            a = np.load(p)[var]; n = a.shape[ax]
            if ax == 1:
                arr[:, pos:pos + n] = a
            else:
                arr[pos:pos + n] = a
            pos += n
        arr.flush(); del arr
        np.save(os.path.join(tmp, f"{var}_off.npy"), np.r_[0, np.cumsum(np.concatenate(lens))].astype(np.int64))
    os.replace(tmp, pk)
    info = np.concatenate([np.load(p)["info"] for p in files]); cols = np.load(files[0])["info_cols"]
    np.savez(os.path.join(out_dir, "factors.npz"), info=info, cols=cols)
    shutil.rmtree(shard)


def smoke(gen, n):
    pair, ok = GENERATORS[gen]["pair"], GENERATORS[gen]["ok"]
    np.random.seed(1)
    rows, t0 = [], time.time()
    while len(rows) < n:
        try:
            pr, info = pair()
        except (ValueError, IndexError, np.linalg.LinAlgError) as e:
            print("skip:", type(e).__name__, e); continue
        if ok(pr):
            rows.append(info)
    dt = (time.time() - t0) / n
    cols = ["n_ref", "n_qry", "labels", "n_crease", "n_ref_raw", "n_qry_raw", "region_eff", "q_inlier", "dup_q", "n_struct"]
    print(f"{gen}: {n} pairs, {dt:.2f} s/pair (1 process)")
    for c in cols:
        if c in rows[0]:
            v = [r[c] for r in rows]
            print(f"  {c:11s} median {np.nanmedian(v):9.3g}  p10 {np.nanpercentile(v, 10):9.3g}  p90 {np.nanpercentile(v, 90):9.3g}")


# ══ fsp5 writer (pickles, as v102's split) ═════════════════════════════════════════════════════════
def _worker_fsp5(args):
    n, seed = args
    np.random.seed(seed)
    chunk = {k: [] for k in KEYS}
    while len(chunk["matches"]) < n:
        pr = generate_pair_fsp()
        if pr["matches"].shape[1] < _MIN_INLIERS:
            continue
        for k in KEYS:
            chunk[k].append(pr[k])
    return chunk


def write_split_fsp5(out_dir, n_pairs, workers, chunk_size, seed):
    tasks = [(min(chunk_size, n_pairs - i), seed + 7919 * (i // chunk_size)) for i in range(0, n_pairs, chunk_size)]
    data = {k: [] for k in KEYS}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(_worker_fsp5, tasks):
            for k in KEYS:
                data[k].extend(chunk[k])
            n = len(data["matches"])
            print(f"  {os.path.basename(out_dir)}: {n}/{n_pairs} ({n / (time.time() - t0):.0f} pairs/s)", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    for k in KEYS:
        with open(os.path.join(out_dir, f"{k}.pkl"), "wb") as f:
            pickle.dump(data[k], f, protocol=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gen", choices=["fsp5", *GENERATORS])
    ap.add_argument("--name", help="dataset name (default synthetic_<gen>)")
    ap.add_argument("--n_train", type=int, help="default 300000 (fsp10: 200000)")
    ap.add_argument("--n_valid", type=int, default=3_000)
    ap.add_argument("--out_dir", default=str(_ROOT / "dataset"))
    ap.add_argument("--chunk_size", type=int, help="pairs per shard (default 500; fsp5 1000)")
    ap.add_argument("--workers", type=int, help="default 20 (fsp5 8)")
    ap.add_argument("--seed", type=int, help="default fsp5 17, fsp8 31, fsp9 41, fsp10 51")
    ap.add_argument("--smoke", type=int, default=0, help="fsp8/9/10: generate N pairs, print a factor table, write nothing")
    a = ap.parse_args()
    d = GENERATORS.get(a.gen, dict(n_train=300_000, seed=17))
    fsp5 = a.gen == "fsp5"
    name = a.name or f"synthetic_{a.gen}"
    n_train = d["n_train"] if a.n_train is None else a.n_train
    seed = d["seed"] if a.seed is None else a.seed
    chunk = a.chunk_size or (1000 if fsp5 else 500)
    workers = a.workers or (8 if fsp5 else 20)
    if a.smoke:
        assert not fsp5, "--smoke is fsp8/9/10 only"
        return smoke(a.gen, a.smoke)
    for split, n, s in (("valid", a.n_valid, seed + 1), ("train", n_train, seed)):
        if n > 0:
            out = os.path.join(a.out_dir, f"{name}_{split}")
            if fsp5:
                print(f"[{time.strftime('%T')}] {split}: {n} pairs -> {out}", flush=True)
                write_split_fsp5(out, n, workers, chunk, s)
                continue
            if os.path.isdir(os.path.join(out, "packed_v1")):
                print(f"{out} exists, skipped", flush=True); continue
            print(f"[{time.strftime('%T')}] {split}: {n} pairs -> {out}", flush=True)
            write_split(a.gen, out, n, workers, chunk, s)


if __name__ == "__main__":
    main()
