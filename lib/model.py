"""ScalePluckerNet: the Plücker line-cloud matcher

    lines [m; d] -> ordinal shape-context encoder -> 12-layer self/cross attention GNN
                 -> L2 descriptors + matchability marginals -> balanced Sinkhorn OT -> P (N1 x N2)

The networks run under bf16 autocast on CUDA; geometry, neighbour ordering, the matching cost and Sinkhorn are always
fp32.  One architecture (tag 'ordinal_r4k4': 4 shells + rotary harmonics K 4 + |q|/max; 4 shells since 2026-12-11, Ruey: "If they tie, I would
go with 4 because it's smaller"; checkpoint v156_fsp13_r4k4 ep200); load_matcher refuses any other checkpoint.
Previous: 'ordinal_r5k4' (5 shells 4,16,64,256,512, 121 inputs; 2026-12-04 .. 12-11, checkpoint v150) runs with ~/spn-r5k4/lib/model.py --
on the settled cells 4 vs 5 shells tie after per-encoder solver tuning (evaluation/solver_tune_shells/).
Previous encoders: 'ordinal_f8' (8 shells, cos harmonics only; v123-v147, shipped v124) runs with ~/spn-f8/lib/model.py (main's
copy before the swap: ~/spn-f8/lib/model_main_ordinal_f8_2026-12-04.py); 'ordinal_f4t' (v113-v121, v117) lives in ~/spn-f4t.
"""
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

WIDTH = 128                      # channels
LAYERS = ['self', 'cross'] * 6   # GNN layers
HEADS = 4
MU = 0.1                         # Sinkhorn entropy
SINKHORN_ITERS = 30              # already past convergence

def MLP(channels: list):
    """1x1 convolutions with GroupNorm(4) + GELU between them """
    layers = []
    for i in range(1, len(channels)):
        layers.append(nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < len(channels) - 1:
            layers += [nn.GroupNorm(4, channels[i]), nn.GELU()]
    return nn.Sequential(*layers)


def pairwiseL2Dist(x1, x2):
    """Batched pairwise L2. (B,N,D),(B,M,D) -> (B,N,M)."""
    x1_norm2 = x1.pow(2).sum(dim=-1, keepdim=True)
    x2_norm2 = x2.pow(2).sum(dim=-1, keepdim=True)
    return torch.baddbmm(
        x2_norm2.transpose(-2, -1), x1, x2.transpose(-2, -1), alpha=-2
    ).add_(x1_norm2).clamp_min_(1e-30).sqrt_()

def line_offsets(raw):
    """Unit directions d and perpendicular offsets q (both (B,3,N)) of every line from the cloud's
    centre c = argmin_x sum_i dist(x, line_i)^2."""
    d = F.normalize(raw[:, 3:], dim=1)
    p0 = torch.cross(d, raw[:, :3], dim=1)
    eye = torch.eye(3, device=d.device, dtype=d.dtype)
    A = (d.shape[-1] + 1e-6) * eye - d @ d.transpose(1, 2)
    c = torch.linalg.solve(A, p0.sum(-1, keepdim=True))            # (B,3,1)
    dp = p0 - c
    return d, dp - d * (d * dp).sum(1, keepdim=True)


class conv_in_ordinal(nn.Module):
    """ORDINAL SHAPE CONTEXT over the whole map: the input encoder.

    For line i, every other line j is ranked by FOOT-POINT distance |q_j - q_i| (q = perpendicular foot from the
    cloud's centre; a ranking needs no scale) and the ranks are cut into 4 quantile shells (rank edges 8, 32, 128, 512
    of 512).  Per pair, the three sign-invariant angles theta = arccos|c| of c = (d_i.d_j, d_i.u, d_j.u), u = unit (q_j - q_i).
    Per shell, for each angle (ROTARY harmonics):
        shell means of cos 2k theta = T_k(2a - 1) and sin 2k theta = sin 2theta U_{k-1}(2a - 1), a = c^2, k = 1..4     24
    24 x 4 shells = 96, + per line |q_i| / max_j |q_j| (how far out the line sits in its map, 0 = core, 1 = farthest) = 97
    -> MLP 97 -> 256 -> 256 -> 128.  Exactly Sim(3)- and sign-invariant.
    Semantic3D (rotation x2, 50% sign flips, top-200, 2 seeds, 2026-12-04; research/pluckernet/spn_variants.py): 8 shells cos only
    (ordinal_f8) 24.4; 8 shells + sin 24.63; 5 shells 24.81; 5 shells + |q|/max 25.25 (PlueckerNet, fair: 24.8).  With 5 coarse
    shells |q|/max carries the rough position the 8 fine far shells used to (+0.44; +0.12 with 8 shells).  Harmonics / pooling
    (same setting, research/pluckernet/enc_ablate.py): K 4 25.13 = K 8 25.10 > K 12 24.85; mean pooling > mean+max 24.33 > max 18.8.
    Real cells (fsp13 from scratch, 200 epochs, solver tuned per encoder, evaluation/solver_tune_shells/): 4 shells (v156) = 5 shells
    (v150), held-out strict 273 vs 266 (p .56), all settled pairs 511 vs 524 (p .39); 8 shells (v153, untuned) 199 vs v150 220 on the
    ScanNet++ tune half. 4 shells kept as the smaller of the tie.
    """

    DEN = 512
    NUMS = (8, 32, 128, 512)
    K = 4                                                           # harmonics per angle (Ruey 2026-12-04: "we can use 4 for now")
    HIDDEN = 256

    def __init__(self, out_channel: int):
        super().__init__()
        self.mlp_node = MLP([2 * 3 * self.K * len(self.NUMS) + 1, self.HIDDEN, self.HIDDEN, out_channel])

    @staticmethod
    @torch._dynamo.disable
    def _shells(N):
        """Inclusive (lo, hi) rank ranges per shell, outside the compiled graph"""
        M = max(int(N) - 1, 1)                                      # neighbours available
        out, prev = [], 1
        for num in conv_in_ordinal.NUMS:                            # strictly increasing, width >= 1
            hi = min(M, max(prev + 1, (num * M) // conv_in_ordinal.DEN))
            out.append((prev, hi) if hi > prev else (max(M - 1, 1), M))
            prev = hi
        return out

    def forward(self, raw):
        with torch.autocast("cuda", enabled=False):                # geometry, ordering and features in fp32
            feats = self._features(raw.float())
        return self.mlp_node(feats)

    def _features(self, raw):
        d, q = line_offsets(raw)                                    # (B,3,N)
        B, _, N = q.shape
        qT = q.transpose(1, 2)
        order = torch.cdist(qT, qT).argsort(dim=-1)[..., 1:]        # (B,N,N-1), self dropped
        base = torch.arange(B, device=q.device).view(-1, 1, 1) * N
        dF, qF = d.transpose(1, 2).reshape(B * N, 3), qT.reshape(B * N, 3)
        di, qi = dF.view(B, N, 1, 3), qF.view(B, N, 1, 3)
        feats = []
        for lo, hi in self._shells(N):
            # flat gather: dT[b, idx] advanced indexing trips an inductor assertion under dynamic=True (torch 2.6)
            flat = (order[..., lo - 1:hi] + base).reshape(-1)
            dj, qj = dF[flat].view(B, N, -1, 3), qF[flat].view(B, N, -1, 3)     # (B,N,w,3)
            u = F.normalize(qj - qi, dim=-1)
            c = torch.stack([(di * dj).sum(-1), (di * u).sum(-1), (dj * u).sum(-1)], 1)   # (B,3,N,w), signed
            a = (c * c).clamp(0, 1)
            x = 2 * a - 1                                           # cos 2 theta
            s2 = 2 * (a * (1 - a)).clamp_min(0).sqrt()              # sin 2 theta >= 0 (theta = arccos|c| in [0, pi/2])
            # Chebyshev recurrences (a complex-rotation form, 5% faster eager, trips torch.compile dynamic=True: inductor CantSplit)
            t0, t1 = torch.ones_like(x), x                          # T_k(cos 2th) = cos 2k th
            u0, u1 = torch.ones_like(x), 2 * x                      # U_{k-1}: sin 2k th = sin 2th U_{k-1}(cos 2th)
            for _ in range(self.K):
                feats.append(t1.mean(-1)); feats.append((s2 * u0).mean(-1))
                t0, t1 = t1, 2 * x * t1 - t0
                u0, u1 = u1, 2 * x * u1 - u0
        r = q.norm(dim=1)                                           # (B,N) |q_i|
        feats.append((r / r.max(-1, keepdim=True).values.clamp_min(1e-30)).unsqueeze(1))
        return torch.cat(feats, 1)                                  # (B,97,N)


def attention(query, key, value):
    """Scaled dot-product attention, memory-efficient kernel. (B, d, H, N) -> (B, d, H, N) """
    q, k, v = (x.permute(0, 2, 3, 1).contiguous() for x in (query, key, value))     # (B, H, N, d)
    return F.scaled_dot_product_attention(q, k, v).permute(0, 3, 1, 2)


class MultiHeadedAttention(nn.Module):
    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.dim = d_model // num_heads
        self.num_heads = num_heads
        self.merge = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.proj = nn.ModuleList([deepcopy(self.merge) for _ in range(3)])

    def forward(self, query, key, value):
        B = query.size(0)
        query, key, value = [l(x).view(B, self.dim, self.num_heads, -1)
                             for l, x in zip(self.proj, (query, key, value))]
        x = attention(query, key, value)
        return self.merge(x.reshape(B, self.dim * self.num_heads, -1))


class AttentionalPropagation(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int):
        super().__init__()
        self.attn = MultiHeadedAttention(num_heads, feature_dim)
        self.mlp = MLP([feature_dim * 2, feature_dim * 2, feature_dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x, source):
        return self.mlp(torch.cat([x, self.attn(x, source, source)], dim=1))


class SpatialAttentionalGNN(nn.Module):
    def __init__(self, feature_dim: int, layer_names: list, num_heads: int):
        super().__init__()
        self.layers = nn.ModuleList([AttentionalPropagation(feature_dim, num_heads)
                                     for _ in range(len(layer_names))])
        self.names = layer_names
        self.mlp = MLP([feature_dim * 3, feature_dim * 2, feature_dim * 2, feature_dim])

    def forward(self, desc0, desc1):
        for layer, name in zip(self.layers, self.names):
            src0, src1 = (desc1, desc0) if name == 'cross' else (desc0, desc1)
            desc0 = desc0 + layer(desc0, src0)
            desc1 = desc1 + layer(desc1, src1)

        # Per-line matchability prior: each side gets global (mean+max) context from the other
        N0, N1 = desc0.size(-1), desc1.size(-1)
        g0 = torch.cat([desc0.mean(-1, keepdim=True), desc0.max(-1, keepdim=True).values], dim=1)
        g1 = torch.cat([desc1.mean(-1, keepdim=True), desc1.max(-1, keepdim=True).values], dim=1)
        desc0_reg = self.mlp(torch.cat([desc0, g1.expand(-1, -1, N0)], dim=1))
        desc1_reg = self.mlp(torch.cat([desc1, g0.expand(-1, -1, N1)], dim=1))
        return desc0, desc1, desc0_reg, desc1_reg

@torch._dynamo.disable
def sinkhorn(M, r, c, mu=MU, iterations=SINKHORN_ITERS, eps=1e-12):
    """Entropic OT plan for cost M (B,N1,N2) with learned marginals r (B,N1), c (B,N2): balanced transport.
    A SuperGlue dustbin was tested and rejected (2026-08-30): calibrated scores that never converted into
    registration accuracy."""
    K = (-M / mu).exp()
    K = K / K.sum(dim=(-2, -1), keepdim=True).clamp_min_(eps)
    r, c = r.unsqueeze(-1), c.unsqueeze(-1)
    u = r
    for _ in range(iterations):                  # fixed count: no per-iteration CUDA sync
        v = c / K.transpose(-2, -1).matmul(u).clamp_min_(eps)
        u = r / K.matmul(v).clamp_min_(eps)
    return (u * K) * v.transpose(-2, -1)


class FeatureExtractorGraph(nn.Module):
    """Ordinal encoder -> self/cross attention GNN -> descriptors + matchability."""

    def __init__(self):
        super().__init__()
        self.conv_in = conv_in_ordinal(WIDTH)
        self.gnn = SpatialAttentionalGNN(WIDTH, LAYERS, HEADS)
        self.final_proj = nn.Conv1d(WIDTH, WIDTH, kernel_size=1, bias=True)
        self.regress = nn.Conv1d(WIDTH, 1, kernel_size=1, bias=True)

    def forward(self, x, y):
        desc0, desc1, x_prob, y_prob = self.gnn(self.conv_in(x), self.conv_in(y))
        return (self.final_proj(desc0), self.final_proj(desc1),
                self.regress(x_prob).softmax(dim=-1), self.regress(y_prob).softmax(dim=-1))


class ScalePluckerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.FeatureExtractor = FeatureExtractorGraph()

    def forward(self, plucker1, plucker2):
        """plucker1 (B,N1,6), plucker2 (B,N2,6), rows [m; d] -> the matching plan P (B,N1,N2)."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=plucker1.is_cuda):
            f1, f2, r, c = self.FeatureExtractor(plucker1.transpose(-2, -1), plucker2.transpose(-2, -1))
        f1 = F.normalize(f1.float().transpose(-2, -1), p=2, dim=-1)              # cost + Sinkhorn in fp32
        f2 = F.normalize(f2.float().transpose(-2, -1), p=2, dim=-1)
        return sinkhorn(pairwiseL2Dist(f1, f2), r.float().squeeze(1), c.float().squeeze(1))


ENCODER = 'ordinal_r4k4'                                           # the checkpoint-config tag of this architecture


def load_matcher(ckpt, device='cpu'):
    """ScalePluckerNet with a checkpoint's weights, in eval mode.  Strict: a checkpoint of any other architecture
    (v102 and earlier, the ~/spn-feat A/B runs) is refused rather than loaded into the wrong layers."""
    state = torch.load(ckpt, weights_only=False, map_location='cpu')
    cfg = dict(state.get('config') or {})
    if cfg.get('encoder') != ENCODER or int(cfg.get('attn_heads', HEADS)) != HEADS:
        raise ValueError(f'{ckpt}: not a ScalePluckerNet ({ENCODER}) checkpoint (config {cfg})')
    model = ScalePluckerNet()
    model.load_state_dict(state.get('state_dict', state))       # strict
    return model.to(device).eval()
