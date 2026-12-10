"""
Register a query line map onto a reference line map: Sim(3) (R, t, s) from line geometry alone.

    python registration.py query.npy reference.npy --ckpt output/<dataset>/<run>/best_val_checkpoint.pth

Each map is an (N, 6) Plücker line cloud [m; d] (moment first; .npy, .npz with the array first, or whitespace
text).  The result maps query onto reference:  x_ref = s R x_query + t,  i.e. d_r = R d_q, m_r = s R m_q + t x d_r.

Pipeline: uniform sample of 4000 lines per map -> matcher (lib/model.py) -> Sim(3) solver.  Converting segments to
Plücker lines is map preparation and lives in the parent repo (tools/line_prep.py: segments_to_plucker); lines are not
merged (2026-10-30), the cap samples the raw segments.

The solver is the C++ port (cpp/, built into lib/_sim3_solver_cpp*.so) when it is built, else the
numpy reference lib/sim3_solver.py; both give the same pose. Build the C++ one with
    PY=$(which python)
    cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir) && cmake --build cpp/build
"""
import argparse
import numpy as np
import torch

from lib.model import load_matcher
from lib import sim3_solver

try:
    from lib import _sim3_solver_cpp
except ImportError:
    _sim3_solver_cpp = None

MAX_LINES = 4000      # lines per map, uniformly sampled above it (= the training cap; Ruey 2026-11-03, was 5000)

# Per-cell solver presets for the shipped v124 (Ruey 2026-11-17: "Make a solver per cell case").  Parameters only -- the
# algorithm is the same frozen solve_sim3.  Chosen by held-out tuning (parent repo evaluation/solver_tune_v124_cells/: grid of
# 135 configs picked per cell on one half -- ScanNet++ split by scene, space by object, Spires by site -- and kept only where
# it was not worse on the other half at 11 seeds).  Held-out strict vs 'default': ScanNet++ 236 -> 269 (p < 1e-3),
# space_cad 18 -> 22, Spires 1 -> 2; space flash (same / cross) got worse with their picks, so they keep 'default'.
# All cells, held-out half: strict 321 -> 359 (+61/-23), rot<5 437 -> 438.
SOLVER_PRESETS = {
    'default':   dict(topk=300, nsamp=3000, proj_thresh=1.984, skew_min=0.3),    # = solve_sim3's own defaults
    'scannetpp': dict(topk=1000, nsamp=16000, proj_thresh=1.995, skew_min=0.3),
    'space_cad': dict(topk=300, nsamp=8000, proj_thresh=1.984, skew_min=0.3),
    'spires':    dict(topk=600, nsamp=3000, proj_thresh=1.995, skew_min=0.3),
}
CELL_PRESET = {'ScanNet++': 'scannetpp', 'space_cad': 'space_cad', 'space_flash_same': 'default',
               'space_flash_cross': 'default', 'spires_submap': 'spires', 'spires_full': 'spires'}


def solve_sim3(p_q, p_r, prob, topk=300, nsamp=3000, proj_thresh=1.984,
               skew_min=0.3, seed=0, refit_iters=3, sx_max=1e3, polish_iters=3):
    """lib.sim3_solver.solve_sim3, run in C++ when the extension is built. The samples are drawn here
    with numpy exactly as the numpy solver draws them, so both backends return the same pose."""
    if _sim3_solver_cpp is None:
        return sim3_solver.solve_sim3(p_q, p_r, prob, topk, nsamp, proj_thresh, skew_min, seed, refit_iters, sx_max,
                                      polish_iters)
    prob = np.ascontiguousarray(prob)
    if prob.dtype not in (np.float32, np.float64):
        prob = prob.astype(np.float64)
    T = np.random.default_rng(seed).integers(0, min(topk, prob.size), (nsamp, 2))
    return _sim3_solver_cpp.solve_sim3(p_q, p_r, prob, topk=topk, proj_thresh=proj_thresh, skew_min=skew_min,
                                       refit_iters=refit_iters, sx_max=sx_max, polish_iters=polish_iters,
                                       samples=T)


def cap(P, seed=0):
    """Uniform sample of MAX_LINES lines when a (N, 6) Plücker map is larger."""
    P = np.asarray(P, np.float32)
    if len(P) > MAX_LINES:
        P = P[np.sort(np.random.default_rng(seed).choice(len(P), MAX_LINES, replace=False))]
    return P


@torch.no_grad()
def match(model, p_q, p_r, device):
    """Matcher probabilities (len(p_r), len(p_q)).  No input normalization: the matcher is Sim(3)-invariant."""
    t = lambda p: torch.from_numpy(np.asarray(p, np.float32))[None].to(device)
    return model(t(p_r), t(p_q))[0].float().cpu().numpy()


def register(p_q, p_r, model, device, seed=0, preset='default'):
    """Sim(3) (R, t, s) with x_ref = s R x_query + t, from Plücker maps (N, 6) [m; d].  preset: a SOLVER_PRESETS key."""
    p_q, p_r = cap(p_q, seed), cap(p_r, seed)
    return solve_sim3(p_q, p_r, match(model, p_q, p_r, device), seed=seed, **SOLVER_PRESETS[preset])


def _load(path):
    if path.endswith('.npy'):
        a = np.load(path)
    elif path.endswith('.npz'):
        z = np.load(path)
        a = z[z.files[0]]
    else:
        a = np.loadtxt(path)
    return np.asarray(a, float).reshape(-1, 6)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('query'); ap.add_argument('reference')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--preset', default='default', choices=list(SOLVER_PRESETS), help='solver preset (per data type)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', help='save R, t, s to this .npz')
    a = ap.parse_args()
    dev = torch.device(a.device)
    R, t, s = register(_load(a.query), _load(a.reference), load_matcher(a.ckpt, dev), dev, a.seed, a.preset)
    np.set_printoptions(precision=6, suppress=True)
    print(f'solver: {"C++" if _sim3_solver_cpp else "numpy"}\nR =\n{np.asarray(R)}\nt = {np.asarray(t)}\ns = {float(s):.6f}')
    if a.out:
        np.savez(a.out, R=R, t=t, s=s)
