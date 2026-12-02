#!/usr/bin/env python3
"""Hyperion-V2 Exact Z2-Equivariant Neural Architecture (OBS_DIM=256, OUT_DIM=96) + WSP-Write 2.0 Circuit Programmer.

- Exact Z2 mirror symmetry (maxErr < 1e-6) across ux axis -> 2x effective capacity inside byte budget!
- Hyp2RootNet (H=512x3, ~755k effective params) + Hyp2LeafVNet (H=192x2, ~87k effective params)
- wsp_write_init(): TRUE WSP-Write 2.0 analytical circuit construction directly in Z2 weight space (0-SGD playable!)
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM    = 256
N_MOVE     = 17
N_ACT      = 5
N_THROW360 = 32
N_MELEE360 = 16
N_DASH360  = 16
N_AUX      = 10
OUT_DIM    = 96

THROW360_DEG = np.array([
       0.0,   1.5,   3.2,   5.5,   8.5,  12.0,  16.5,  22.0,  29.0,  38.0,  50.0,  65.0,  85.0, 108.0, 132.0, 156.0,
     180.0,-156.0,-132.0,-108.0, -85.0, -65.0, -50.0, -38.0, -29.0, -22.0, -16.5, -12.0,  -8.5,  -5.5,  -3.2,  -1.5,
], dtype=np.float32)


def build_z2_tables():
    in_perm = list(range(OBS_DIM))
    in_sign = [1.0] * OBS_DIM
    for idx in (5, 7, 9, 11, 13, 15, 50, 52, 59, 61, 71, 73, 85, 87, 95, 98, 101, 104, 107, 109):
        in_sign[idx] = -1.0
    # 8 x 16-bin 360° rings starting at 112: k <-> (16 - k) % 16
    for base in range(112, 240, 16):
        for k in range(16):
            in_perm[base + k] = base + ((16 - k) % 16)

    out_perm = list(range(OUT_DIM))
    for k in range(16):
        out_perm[1 + k] = 1 + ((16 - k) % 16)
    for k in range(32):
        out_perm[22 + k] = 22 + ((32 - k) % 32)
    for k in range(16):
        out_perm[54 + k] = 54 + ((16 - k) % 16)
    for k in range(16):
        out_perm[70 + k] = 70 + ((16 - k) % 16)

    inv_outs, pair_outs, seen = [], [], set()
    for i in range(OUT_DIM):
        if i in seen:
            continue
        j = out_perm[i]
        if i == j:
            inv_outs.append(i); seen.add(i)
        else:
            pair_outs.append((i, j)); seen.add(i); seen.add(j)
    return in_perm, in_sign, out_perm, inv_outs, pair_outs


IN_PERM, IN_SIGN, OUT_PERM, INV_OUTS, PAIR_OUTS = build_z2_tables()


def make_hid_swap(h: int) -> list[int]:
    assert h % 2 == 0
    p = []
    for i in range(0, h, 2):
        p.extend([i + 1, i])
    return p


class Z2Linear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, in_perm: list[int], in_sign: list[float] | None = None, bias: bool = True):
        super().__init__()
        assert out_dim % 2 == 0
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.half = out_dim // 2
        self.register_buffer("in_perm", torch.tensor(in_perm, dtype=torch.long))
        if in_sign is None:
            in_sign = [1.0] * in_dim
        self.register_buffer("in_sign", torch.tensor(in_sign, dtype=torch.float32))
        self.w_h = nn.Parameter(torch.empty(self.half, in_dim))
        self.b_h = nn.Parameter(torch.zeros(self.half)) if bias else None
        nn.init.kaiming_uniform_(self.w_h, a=math.sqrt(5))

    def expand(self):
        w_m = self.w_h[:, self.in_perm] * self.in_sign.unsqueeze(0)
        w = torch.stack([self.w_h, w_m], dim=1).reshape(self.out_dim, self.in_dim)
        b = torch.stack([self.b_h, self.b_h], dim=1).reshape(self.out_dim) if self.b_h is not None else None
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.expand()
        return F.linear(x, w, b)


class Z2LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim
        self.eps = eps
        self.g_h = nn.Parameter(torch.ones(dim // 2))
        self.bt_h = nn.Parameter(torch.zeros(dim // 2))

    def expand(self):
        g = torch.stack([self.g_h, self.g_h], dim=1).reshape(self.dim)
        bt = torch.stack([self.bt_h, self.bt_h], dim=1).reshape(self.dim)
        return g, bt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, bt = self.expand()
        return F.layer_norm(x, (self.dim,), g, bt, self.eps)


class Z2Readout(nn.Module):
    def __init__(self, h_dim: int, obs_dim: int):
        super().__init__()
        self.h_dim = h_dim
        self.obs_dim = obs_dim
        self.n_inv = len(INV_OUTS)
        self.n_pair = len(PAIR_OUTS)
        self.register_buffer("in_perm", torch.tensor(IN_PERM, dtype=torch.long))
        self.register_buffer("in_sign", torch.tensor(IN_SIGN, dtype=torch.float32))
        self.register_buffer("h_swap", torch.tensor(make_hid_swap(h_dim), dtype=torch.long))
        self.register_buffer("inv_idx", torch.tensor(INV_OUTS, dtype=torch.long))
        self.register_buffer("pair_a", torch.tensor([a for a, _ in PAIR_OUTS], dtype=torch.long))
        self.register_buffer("pair_b", torch.tensor([b for _, b in PAIR_OUTS], dtype=torch.long))

        self.wh_inv = nn.Parameter(torch.empty(self.n_inv, h_dim // 2))
        self.bh_inv = nn.Parameter(torch.zeros(self.n_inv))
        self.wh_pair = nn.Parameter(torch.empty(self.n_pair, h_dim))
        self.bh_pair = nn.Parameter(torch.zeros(self.n_pair))
        self.ws_inv = nn.Parameter(torch.zeros(self.n_inv, obs_dim))
        self.ws_pair = nn.Parameter(torch.zeros(self.n_pair, obs_dim))
        nn.init.normal_(self.wh_inv, std=0.025)
        nn.init.normal_(self.wh_pair, std=0.025)

    def expand(self):
        dev, dt = self.wh_inv.device, self.wh_inv.dtype
        wh_i = torch.stack([self.wh_inv, self.wh_inv], dim=2).reshape(self.n_inv, self.h_dim)
        ws_i = 0.5 * (self.ws_inv + self.ws_inv[:, self.in_perm] * self.in_sign.unsqueeze(0))
        wh_b = self.wh_pair[:, self.h_swap]
        ws_b = self.ws_pair[:, self.in_perm] * self.in_sign.unsqueeze(0)

        W_h = torch.zeros(OUT_DIM, self.h_dim, device=dev, dtype=dt)
        W_s = torch.zeros(OUT_DIM, self.obs_dim, device=dev, dtype=dt)
        B = torch.zeros(OUT_DIM, device=dev, dtype=dt)
        W_h[self.inv_idx] = wh_i; W_s[self.inv_idx] = ws_i; B[self.inv_idx] = self.bh_inv
        W_h[self.pair_a] = self.wh_pair; W_s[self.pair_a] = self.ws_pair; B[self.pair_a] = self.bh_pair
        W_h[self.pair_b] = wh_b; W_s[self.pair_b] = ws_b; B[self.pair_b] = self.bh_pair
        return W_h, W_s, B

    def forward(self, h: torch.Tensor, x_norm: torch.Tensor) -> torch.Tensor:
        W_h, W_s, B = self.expand()
        return F.linear(h, W_h, B) + F.linear(x_norm, W_s, None)


class Hyp2RootNet(nn.Module):
    def __init__(self, h_mlp: int = 512):
        super().__init__()
        self.h_mlp = h_mlp
        self.h_gru = 0
        self.use_gru = False
        self.fc1 = Z2Linear(OBS_DIM, h_mlp, IN_PERM, IN_SIGN)
        self.ln1 = Z2LayerNorm(h_mlp)
        self.fc2 = Z2Linear(h_mlp, h_mlp, make_hid_swap(h_mlp))
        self.ln2 = Z2LayerNorm(h_mlp)
        self.fc3 = Z2Linear(h_mlp, h_mlp, make_hid_swap(h_mlp))
        self.ln3 = Z2LayerNorm(h_mlp)
        self.head = Z2Readout(h_mlp, OBS_DIM)

    def forward(self, x: torch.Tensor, drop_p: float = 0.0) -> torch.Tensor:
        h1 = F.silu(self.ln1(self.fc1(x)))
        if drop_p > 0.0 and self.training: h1 = F.dropout(h1, p=drop_p, training=True)
        h2 = F.silu(self.ln2(self.fc2(h1)) + h1)
        if drop_p > 0.0 and self.training: h2 = F.dropout(h2, p=drop_p, training=True)
        h3 = F.silu(self.ln3(self.fc3(h2)) + h2)
        return self.head(h3, x)


class Hyp2LeafVNet(nn.Module):
    def __init__(self, h: int = 192):
        super().__init__()
        self.h = h
        self.fc1 = Z2Linear(OBS_DIM, h, IN_PERM, IN_SIGN)
        self.ln1 = Z2LayerNorm(h)
        self.fc2 = Z2Linear(h, h, make_hid_swap(h))
        self.ln2 = Z2LayerNorm(h)
        self.wv_h = nn.Parameter(torch.empty(1, h // 2))
        self.bv = nn.Parameter(torch.zeros(1))
        self.ws_v = nn.Parameter(torch.zeros(1, OBS_DIM))
        self.register_buffer("in_perm", torch.tensor(IN_PERM, dtype=torch.long))
        self.register_buffer("in_sign", torch.tensor(IN_SIGN, dtype=torch.float32))
        nn.init.normal_(self.wv_h, std=0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.ln1(self.fc1(x)))
        h2 = F.relu(self.ln2(self.fc2(h1)) + h1)
        wv = torch.stack([self.wv_h, self.wv_h], dim=2).reshape(1, self.h)
        ws = 0.5 * (self.ws_v + self.ws_v[:, self.in_perm] * self.in_sign.unsqueeze(0))
        return (F.linear(h2, wv, self.bv) + F.linear(x, ws, None)).squeeze(-1)


@torch.no_grad()
def wsp_write_init(net: Hyp2RootNet, mean_np: np.ndarray, istd_np: np.ndarray, scale: float = 1.0):
    """WSP-Write 2.0: Program exact Z2-equivariant world-physics & BFS-topology circuits directly into weight space!
    Zero hardcoded rules at inference: 100% inside differentiable Ws & bh (and exact Z2 symmetry preserved to 0.00)!
    When scale=1.0 -> directly playable at 0-SGD! When scale=0.35 -> clean warm basin for Stage-1 SFT + Stage-2 RL!
    """
    W_raw = np.zeros((OUT_DIM, OBS_DIM), dtype=np.float64)
    B_raw = np.zeros((OUT_DIM,), dtype=np.float64)

    # 1. MOVE[0..16]: stop(0) + 16 compass sectors (1..16)
    B_raw[0] = -0.35
    for k in range(16):
        ang = 2.0 * math.pi * k / 16.0
        ca, sa = math.cos(ang), math.sin(ang)
        o = 1 + k
        # Walk safety (pit + incoming dart clearance) & collapse island escape (latestWalk!)
        W_raw[o, 208 + k] += 5.50   # walkSafeClear[k]
        W_raw[o, 128 + k] += 2.20   # myColMargin[k] (latestWalk!)
        W_raw[o, 112 + k] += 0.65   # myWallDist[k]
        # O(1) BFS shortest-path gradients around lakes & walls!
        W_raw[o, 58] += 1.45 * ca; W_raw[o, 59] += 1.45 * sa   # bfsCoreDir
        W_raw[o, 106] += 1.85 * ca; W_raw[o, 107] += 1.85 * sa # bfsMyDartDir (zero when armed!)
        W_raw[o, 108] += 0.90 * ca; W_raw[o, 109] += 0.90 * sa # bfsEnDartDir (camp grounded enemy dart!)
        W_raw[o, 60] += 0.35 * ca; W_raw[o, 61] += 0.35 * sa   # bfsEnDir (mild approach around walls)
        B_raw[o] += 0.30 * abs(sa)  # slight lateral strafe preference

    # 2. MELEE360[0..15] (out 54..69): exact slash/kick/block/pit-kick physics!
    for k in range(16):
        o = 54 + k
        W_raw[o, 160 + k] += 6.50   # meleeHit[k]
        W_raw[o, 176 + k] += 1.80   # enKickPit[k]
        W_raw[o, 160 + ((k + 1) & 15)] += 0.60
        W_raw[o, 160 + ((k + 15) & 15)] += 0.60

    # 3. DASH360[0..15] (out 70..85): exact 6-tick swept dashSafe + BFS escape!
    for k in range(16):
        ang = 2.0 * math.pi * k / 16.0
        ca, sa = math.cos(ang), math.sin(ang)
        o = 70 + k
        W_raw[o, 144 + k] += 7.00   # dashSafe[k] (-1 pit/dart, +1 safe)
        W_raw[o, 58] += 1.20 * ca; W_raw[o, 59] += 1.20 * sa   # bfsCoreDir
        W_raw[o, 106] += 0.80 * ca; W_raw[o, 107] += 0.80 * sa # bfsMyDartDir

    # 4. THROW360[0..31] (out 22..53): exact 360° Counter-Clash + ballistic throwIntercept!
    for t_i in range(N_THROW360):
        deg = float(THROW360_DEG[t_i]) % 360.0
        pos16 = deg / 22.5
        k0 = int(math.floor(pos16)) & 15
        k1 = (k0 + 1) & 15
        w1 = pos16 - math.floor(pos16)
        w0 = 1.0 - w1
        o = 22 + t_i
        W_raw[o, 192 + k0] += 6.50 * w0; W_raw[o, 192 + k1] += 6.50 * w1  # clashWindow[16]
        W_raw[o, 224 + k0] += 4.50 * w0; W_raw[o, 224 + k1] += 4.50 * w1  # throwIntercept[16]
        if abs(float(THROW360_DEG[t_i])) <= 18.0:
            # Fine lead correction from lateral enemy velocity enSv3.dot(uy) (dim 9, SIGN -1!)
            W_raw[o, 9] += 1.20 * math.sin(math.radians(float(THROW360_DEG[t_i])))

    # 5. ACT[0..4] (out 17..21): calibrated zero-spam action triggers!
    B_raw[17] = +2.40  # A_NONE baseline (disciplined Top-20 patience!)
    # A_THROW (18): fire on strong counter-clash, close/mid clear intercept, or vulnerable/unarmed enemy!
    B_raw[18] = -0.35
    W_raw[18, 0]  = -1.55  # dist/5000: discourage blind long-range throws!
    W_raw[18, 1]  = +1.10  # LOS
    W_raw[18, 38] = +1.40  # enemy stunned!
    W_raw[18, 39] = +1.20  # enemy recalling!
    W_raw[18, 78] = -0.80  # enemy armed -> more patient
    for k in range(16):
        W_raw[18, 192 + k] += 1.65  # sum clashWindow -> instant 360° Counter-Clash!
        W_raw[18, 224 + k] += 0.55  # sum throwIntercept
    # A_MELEE (19): fire immediately whenever ANY sector has meleeHit > 0 (slash kill, pit-kick, or zero-whiff block!)
    B_raw[19] = +0.10
    for k in range(16):
        W_raw[19, 160 + k] += 1.85  # meleeHit[k] (typically 3-5 adjacent sectors lit up -> +5.5..+9.0!)
    # A_DASH (20): fire on imminent dart danger (low walkSafeClear) or collapse trap (latestWalk < latestDash)!
    B_raw[20] = -1.60
    W_raw[20, 56] = -1.40  # low myLatestWalk -> escape dash!
    W_raw[20, 63] = +1.10  # high myLatestDash -> dash CAN escape!
    W_raw[20, 93] = +1.20  # enemy dart flying right now
    for k in range(16):
        W_raw[20, 208 + k] -= 0.14  # when many walk directions are unsafe, consider dashing
        W_raw[20, 144 + k] += 0.12  # only if safe dash directions exist!
    # A_RECALL (21): fire safely at distance when unarmed & grounded, cancel under immediate dart threat!
    B_raw[21] = -0.40
    W_raw[21, 0]  = +1.80  # safe distance
    W_raw[21, 1]  = -0.90  # behind wall -> safer recall!
    W_raw[21, 28] = +1.60  # already S_RECALL -> hold unless threatened!
    W_raw[21, 75] = -1.40  # if we win pickup race, walk to pick up instead of recalling!
    W_raw[21, 93] = -2.80  # enemy dart flying -> CANCEL!
    W_raw[21, 111] = +0.75 # far from grounded dart

    # 6. VALUE (out 86): physical advantage baseline!
    W_raw[86, 64] = +0.55  # myD == HAND
    W_raw[86, 78] = -0.55  # enD == HAND
    W_raw[86, 16] = +0.25  # myRoom
    W_raw[86, 17] = -0.25  # enRoom
    W_raw[86, 56] = +0.35  # myLatestWalk
    W_raw[86, 57] = -0.35  # enLatestWalk
    W_raw[86, 75] = +0.25  # myBfsPickupRace
    W_raw[86, 89] = -0.25  # enBfsPickupRace

    # Convert W_raw * x_raw + B_raw -> W_norm * x_norm + B_norm where x_norm = (x_raw - mean) * istd!
    # x_raw = x_norm / istd + mean  ==>  W_norm = W_raw / istd, B_norm = B_raw + W_raw @ mean
    W_raw *= scale
    B_raw *= scale
    inv_istd = 1.0 / np.maximum(istd_np.astype(np.float64), 1e-6)
    W_norm = W_raw * inv_istd[None, :]
    B_norm = B_raw + (W_raw @ mean_np.astype(np.float64))

    # Write directly into canonical Z2Readout skip weights & biases!
    for i, oi in enumerate(INV_OUTS):
        net.head.ws_inv[i].copy_(torch.from_numpy(W_norm[oi].astype(np.float32)))
        net.head.bh_inv[i] = float(B_norm[oi])
    for i, (oa, _) in enumerate(PAIR_OUTS):
        net.head.ws_pair[i].copy_(torch.from_numpy(W_norm[oa].astype(np.float32)))
        net.head.bh_pair[i] = float(B_norm[oa])


if __name__ == "__main__":
    torch.manual_seed(0)
    mean = np.zeros(OBS_DIM, dtype=np.float32)
    istd = np.ones(OBS_DIM, dtype=np.float32)
    net = Hyp2RootNet(512).eval()
    wsp_write_init(net, mean, istd, scale=1.0)
    x = torch.randn(16, OBS_DIM)
    x_m = x[:, IN_PERM] * torch.tensor(IN_SIGN)
    with torch.no_grad():
        y = net(x)
        ym = net(x_m)
    err = (ym - y[:, OUT_PERM]).abs().max().item()
    lv = Hyp2LeafVNet(192).eval()
    with torch.no_grad():
        v_err = (lv(x) - lv(x_m)).abs().max().item()
    n_p = sum(p.numel() for p in net.parameters())
    n_l = sum(p.numel() for p in lv.parameters())
    print(f"Hyp2RootNet(512x3): {n_p:,} stored ({n_p*2:,} eff) | Z2 maxErr={err:.2e}")
    print(f"Hyp2LeafVNet(192x2): {n_l:,} stored ({n_l*2:,} eff) | Z2 maxErr={v_err:.2e}")
    assert err < 1e-5 and v_err < 1e-5
