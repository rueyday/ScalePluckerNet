# ScalePluckerNet

**Sim(3) registration of 3D line maps across sensor modalities.** ScalePluckerNet
is a scale-aware Plücker line matcher trained on fully synthetic, SLAM-calibrated
Sim(3) data; paired with the line-based Sim(3) estimator in `lib/sim3_solver.py` (C++ port in `cpp/`)
it registers a scale-ambiguous monocular SLAM map onto a metric RGB-D or LiDAR
line map — recovering scale, rotation and translation from line geometry alone.

**Explanation, theory, and full results live on the
[project page](https://rueyday.github.io/scale-aware-cross-modal-registration/).**
It lives in the parent repo
[scale-aware-cross-modal-registration](https://github.com/rueyday/scale-aware-cross-modal-registration) with the benchmarks and
evaluation tools; this README covers only the codebase.

---

## Architecture (final; `lib/model.py`, no flags)

```
lines [m; d] -> ordinal shape-context encoder -> 12 self/cross attention layers (128 ch, 4 heads)
             -> L2 descriptors + matchability marginals -> balanced Sinkhorn OT (mu 0.1, 30 iterations) -> P
```

**Encoder (ordinal shape context; tag `ordinal_r4k4`, 4 shells since 2026-12-11).** Every line gets its unit direction `d` and its foot point
`q`, the perpendicular offset from the cloud's least-squares centre (the point closest to all lines, which moves with
the map under Sim(3)). For line `i`, every other line is ranked by foot-point distance `|q_j - q_i|` (a ranking needs
no scale), and the ranking is cut into 4 quantile shells (rank edges 8, 32, 128, 512 of 512). Per pair
`(i, j)`, with `u` the unit direction of `q_j - q_i`: the angles `theta = arccos|c|` of `(d_i, d_j)`, `(d_i, u)`, `(d_j, u)`. Per shell:
the means of `cos 2k theta` and `sin 2k theta`, k = 1..4, for each angle (24) -> 24 x 4 = 96, plus per line `|q_i| / max_j |q_j|`
(how far out the line sits in its map) = 97 inputs -> MLP 97 -> 256 -> 256 -> 128. Only an ORDER, sign-invariant angles and a
ratio of distances reach the network, so it is exactly invariant to Sim(3) and to each line's Plücker sign, and quantile shells
describe the same share of a 150-line query and a 4000-line reference.
The networks run under bf16 autocast on CUDA; geometry, the ordering, the matching cost and Sinkhorn stay fp32. This is
the only architecture in main. Its checkpoint is `v156_fsp13_r4k4` epoch 200 (from scratch on fsp13, 200 epochs). Shell count
does not matter on the real cells: with the solver tuned per encoder, 4 shells ties 5 shells (`v150_fsp13_r5k4`, same recipe;
held-out strict 273 vs 266, all 1474 settled pairs 511 vs 524, both n.s.), so the smaller one is kept; 8 shells (v153) and
8 attention layers (v154) trailed. The 5-shell encoder (`ordinal_r5k4`, v150) runs with `~/spn-r5k4/lib/model.py`. The previous encoder `ordinal_f8` (8 shells, cos only, 192 inputs; shipped checkpoint v124)
runs with `~/spn-f8/lib/model.py`; `load_matcher` refuses every other checkpoint. The previous
encoder (`ordinal_f4t`, K 4 + joint terms + triple product, 216 inputs; v113-v121, v117) was dropped as over-engineered
(it did not prove itself on the real cells); its checkpoints need that model code.

**Matching.** SuperGlue-style residual attentional propagation; the matchability head sees each line plus the
other cloud's global mean/max and outputs the Sinkhorn marginals. Loss: balanced BCE on the plan (the marginals learn through it; earlier runs also had a
0.2 x matchability cross-entropy on them, removed 2026-10-29).

Earlier encoders (graff k-NN, absolute-rank ordinal, the order* family, bin ablations), the dustbin, sign-even
embeddings, geometric attention and graph wavelets were all measured and removed; the checkpoints that used them
do not load (`load_matcher` refuses any other architecture rather than running random weights).

## Setup

```bash
conda activate torch5090        # Python 3.11, PyTorch 2.6, CUDA
pip install easydict scipy tensorboardX   # + numpy, torch
```

`registration.py` + `lib/` register two maps with no external service or dataset, on CPU or GPU. The C++
solver additionally needs Eigen, CMake and pybind11 (optional).

## Layout

```
registration.py        END-TO-END: two line maps -> matcher -> Sim(3) (R, t, s)
lib/model.py           the matcher (one architecture) + load_matcher
lib/sim3_solver.py     the Sim(3) estimator, numpy reference (final 2026-12-17)
cpp/                   the same estimator in C++ (header-only, Eigen) + its pybind11 module
lib/{dataloader,loss,trainer}.py   training
train.py               training entry point (defaults = the shipped recipe)
synthetic_gen.py       synthetic training-pair generators: fsp8 (the recipe: random primitive compositions, one shared
                       nuisance range), fsp5 (v102's data), fsp9, fsp10 (fsp8 nudged toward the real cells)
output/                checkpoints
```

## Registering two maps

```bash
python registration.py query.npy reference.npy --ckpt output/<dataset>/<run>/best_val_checkpoint.pth
```

Each map is an `(N, 6)` Plücker line cloud `[m; d]`; the result maps the query onto the reference,
`x_ref = s R x_query + t`. The pipeline: uniform sample of 4000 lines (the training cap; the inference limit: ~100 ms per pair on
the RTX 5090) ->
matcher -> solver. This repo works in Plücker coordinates only: converting segments is map preparation, in the parent
repo's `data_prep/common/line_prep.py`. Lines are not merged (dropped 2026-10-30); the cap samples the raw segments uniformly.

```python
from registration import load_matcher, register, solve_sim3
model = load_matcher(ckpt, device)
R, t, s = register(p_q, p_r, model, device, preset='scannetpp')   # Plücker maps (N,6) [m; d]
R, t, s = solve_sim3(p_q, p_r, prob)        # the solver alone: Plücker (N,6) [m; d], prob (Nr, Nq)
R, t, s, ok = solve_sim3(p_q, p_r, prob, certify=True)   # + the certificate (ok False = reject the pose)
```

`preset` picks the solver parameters per data type (`SOLVER_PRESETS`): topk 600 / nsamp 3000 everywhere, `proj_thresh`
ScanNet++ 1.97, space 1.965, Spires 1.987 (`default` = 1.97). The command line prints the certificate too.

## The Sim(3) estimator (FINAL 2026-12-17)

Ablation against a naive line RANSAC, step by step (accuracy, precision and C++ time on 5%-inlier GT correspondences,
600 per pair): `baselines/solver/README.md` in the parent repo.

`solve_sim3(p_q, p_r, prob, topk=600, nsamp=3000, proj_thresh=1.97, seed=0, refit_iters=2, certify=False)`:

1. candidate correspondences = the top-`topk` matcher scores (many-to-many);
2. `nsamp` random SKEW 2-line samples: two lines give 8 constraints for Sim(3)'s 7 DOF, and only coplanar pairs are
   degenerate (parallel: no rotation, the pose can slide and spin along them; intersecting: a scaling about the meeting
   point fixes both, so the scale is free). A pair is skew iff, in each map's own frame (centre c, median line distance
   L), `|d1 x d2|^2 > 1e-18` and its line distance `|d1.m2 + d2.m1| / |d1 x d2| > 1e-9`. Samples are drawn (numpy
   `default_rng(seed)`) in rounds of `nsamp` until there are `nsamp` skew pairs (at most 4 rounds), so degenerate pairs
   cost no budget. A cheap test, not a filter for quality: near-degenerate samples lose the vote anyway (a rank check
   rejecting them changed nothing: strict on the 5% GT oracle 1184 vs 1185 without, real v156 509 vs 509, 2026-12-17);
   exact degeneracies are what it removes (one line in two many-to-many candidates; segments sharing an endpoint);
3. per sample, both sign families are solved -- Kabsch on (d1, d2) and on (d1, -d2), each plus its 180-degree
   turn about the reference lines' common normal, `(t, s)` by least squares on `m_r = s R m_q + t x (R d_q)` --
   and only hypotheses with `s > 0` are kept. That alone leaves exactly one family (2 hypotheses per sample): for
   skew lines the reciprocal product `w = d1.m2 + d2.m1` scales by `s` under a similarity,
   and flipping one line's sign negates it, so the wrong family can only fit with `s < 0` (one family left on every
   one of 266k samples, oracle and real; exactly parallel reference lines have no twin). No `sign(d1.d2)` test is
   needed (that sign is noise near 90 degrees, where Manhattan scenes put most samples);
4. the hypothesis with the most G(2,4) inliers wins (`||Yq^T Yr||_F^2 > proj_thresh`, the first on ties), counted
   with an exact early exit;
5. refit on the winner's inliers: closed-form L2 (Kabsch on the sign-aligned directions, then `(t, s)` least squares
   on the moments), then `refit_iters` (2) rounds of: re-collect the inliers under the current pose, one exact
   alternating step on their G(2,4) projection cost (closed-form blocks, monotone on the cost, the true pose a fixed
   point). Re-collecting matters more than the step itself: on the 5% GT table, one step on the winner's inliers gives
   85.1% strict, two re-collected rounds 87.4% -- equal to Gauss-Newton on the same cost (87.5%) at less cost.

Steps 3-5 run in the REFERENCE FRAME: positions measured from the reference map's least-squares centre c (the point
closest to all its lines) and divided by L = the median distance of its lines from c, so the threshold means the same
at every scene size. c and L come from each map alone; the matcher input is untouched. No scale prior and no clamp:
**every scale estimate (2-line, L2 refit, exact step) passes the same single check, s > 0**; a failing hypothesis is
dropped and a failing refit step keeps the previous pose.

**Certificate (`certify=True`).** sigma_min of the 7-DOF Sim(3) Jacobian over the final pose's inliers (reference
frame, unit-free); `ok = sigma_min >= CERT_MIN` (2.1). Small means the inliers do not pin the pose down (parallel:
slide / spin; coplanar or concurrent: scale free; too few) -- the classic degeneracy measure of ICP / LiDAR odometry,
here for Sim(3) lines. Post-hoc: the pose is identical with or without it. On the real cells (v156, 11 seeds) it
flags 2 of 2905 successful solves and 44% of the failures; it separates success from failure far better than the
inlier count (AUC .93 vs .79).

**Two backends, one result.** `lib/sim3_solver.py` is the readable numpy reference. `cpp/` is the
optimized port, which `registration.solve_sim3` uses whenever the extension is built. It draws the
sample pool with numpy exactly as the reference does (`4 x nsamp` draws, filtered identically), so the pose matches (599/600 real solves; the last is a scale-collapsed failure in both, equal to 6.5e-6);
on the real cells ~13 ms vs ~100 ms per solve single-threaded. It is the same algorithm: every speed-up
either skips work that provably cannot change the winner (exact early exit, a direction-only upper bound
on the inlier count) or scores in float32 with a rounding guard that falls back to double whenever float
could flip a comparison -- so the selected hypothesis is the double-precision one. The argument is in the
header comment of `cpp/sim3_solver.hpp`.
Build:

```bash
PY=$(which python)
cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
cmake --build cpp/build          # -> lib/_sim3_solver_cpp*.so
```

From C++ directly: `#include "cpp/sim3_solver.hpp"`, `sim3::solve_sim3(p_q, nq, p_r, nr, prob, opts)`.
Without a `samples` array it uses its own generator, so the same seed gives different samples than
numpy.

## Training

```bash
python synthetic_gen.py fsp8 --name <dataset> --n_train 300000 --n_valid 3000 --workers 20   # write the split once
python train.py --dataset <dataset> --name <run> [--gpu_mem_frac 0.7]
python train.py ... --resume output/<dataset>/<run>/checkpoint.pth     # weights, optimizer, schedule, epoch
python train.py ... --init_from <ckpt>                                  # weights only
```

The defaults are the recipe (v113/v114 on fsp8): 200 epochs x 32000 pairs, Adam 5e-4 with a cosine anneal to 1e-6,
32 samples per step, clouds uniformly capped at 4000 lines as at inference (GT matches of dropped lines removed), TF32 off (it reorders the encoder's neighbours). Batches are
same-shape buckets (the generator snaps sizes to a grid) of `min(32, 16384 // n, 8400000 // n^2)` pairs.
The trainer reads a split written by `synthetic_gen.py`, `dataset/<dataset>_train/` (served from a packed,
memory-mapped copy it builds once; each epoch samples 32000 pairs of it), and validates on `dataset/<dataset>_valid/`.

TensorBoard goes to `output/<dataset>/<run>/`; `WANDB=1` mirrors it to Weights & Biases (run id = md5 of the
run name, so restarts and the parent repo's `research/studies/wandb_backfill.py` update the same run).

**Trainer validation (top-100 precision) is a monitor, not a selection rule.** It has disagreed with the real
benchmarks many times; rank checkpoints by registration on the parent repo's cells
(`baselines/eval_matchers_real.py`).

## Plücker conventions

`[m; d]` everywhere (moment first) -- upstream PlueckerNet's data and weights too; only its variable names say
`[d; m]`. Sim(3) law: `d' = R d`, `m' = s R m + t x d'`. Lines are sign-ambiguous (`[m; d] ~ [-m; -d]`). The
**matcher** is invariant by construction (above). The **solver** never canonicalizes: foot points `d x m` and
the G(2,4) projector are sign-invariant, the `(t, s)` solve sign-aligns each line to its reference
(`sign((R d_q).d_r)`), and a 2-line sample solves both relative signs (each with its 180-degree twin about the
common normal, which maps each line onto itself reversed), and `s > 0` keeps the family that fits; the G(2,4) inlier count
arbitrates between the samples.
