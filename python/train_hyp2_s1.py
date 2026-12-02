#!/usr/bin/env python3
"""Hyperion-V2 Stage-1 GPU Trainer: WSP-Write 2.0 Warm Basin -> Top-20 360° SFT + LeafVNet(192x2)."""
from __future__ import annotations

import math, pathlib, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HYP2 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HYP2))
from hyp2_net import (
    OBS_DIM, OUT_DIM, N_MOVE, N_ACT, N_THROW360, N_MELEE360, N_DASH360,
    IN_PERM, IN_SIGN, THROW360_DEG, Hyp2RootNet, Hyp2LeafVNet, wsp_write_init,
)

REC_DTYPE = np.dtype([
    ("x", "<f4", (OBS_DIM,)), ("ac_mask", "u1", (5,)),
    ("move_bin", "<i2"), ("act_bin", "<i2"), ("throw_bin", "<i2"),
    ("melee_bin", "<i2"), ("dash_bin", "<i2"), ("opp_act_bin", "<i2"),
    ("pol_w", "<f4"), ("y_val", "<f4"), ("y_win", "<f4"),
    ("ep_id", "<i4"), ("step_idx", "<i4"),
])


def build_soft_tables(device):
    idx16 = torch.arange(16, device=device, dtype=torch.float32)
    d16 = torch.abs(idx16[:, None] - idx16[None, :])
    d16 = torch.minimum(d16, 16.0 - d16)
    p16 = torch.exp(-0.5 * (d16 / 0.60) ** 2)
    p16 = p16 / p16.sum(dim=-1, keepdim=True)
    pmv = torch.zeros(17, 17, device=device, dtype=torch.float32)
    pmv[0, 0] = 1.0; pmv[1:, 1:] = p16
    deg = torch.from_numpy(THROW360_DEG).to(device)
    dd = torch.abs(deg[:, None] - deg[None, :])
    dd = torch.minimum(dd, 360.0 - dd)
    sig = torch.clamp(torch.abs(deg) * 0.12 + 2.2, 2.2, 14.0)[:, None]
    pth = torch.exp(-0.5 * (dd / sig) ** 2)
    pth = pth / pth.sum(dim=-1, keepdim=True)
    return pmv, p16, pth


def compute_z2_norm(x: np.ndarray):
    """Exact Z2-symmetric float64 mean & istd so Z2 symmetry holds to 0.00!"""
    perm = np.array(IN_PERM, dtype=np.int64)
    sgn = np.array(IN_SIGN, dtype=np.float64)
    x64 = x.astype(np.float64)
    xm = x64[:, perm] * sgn[None, :]
    m = 0.5 * (x64.mean(axis=0) + xm.mean(axis=0))
    m = 0.5 * (m + m[perm] * sgn)
    # Signed features have exact zero mean by Z2 antisymmetry!
    m[sgn < 0] = 0.0
    v = 0.5 * (((x64 - m[None, :]) ** 2).mean(axis=0) + ((xm - m[None, :]) ** 2).mean(axis=0))
    v = 0.5 * (v + v[perm])
    istd = 1.0 / np.sqrt(np.maximum(v, 1e-4))
    istd = 0.5 * (istd + istd[perm])
    return m.astype(np.float32), istd.astype(np.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_bin = HYP2 / "data" / "top20_hyp2.bin"
    arr = np.fromfile(data_bin, dtype=REC_DTYPE)
    print(f"Loaded {len(arr):,} frames from {data_bin} ({device})", flush=True)

    # Strict game-grouped 85/15 split (ep_id // 2 = game_id so BOTH seats stay in same split!)
    gids = np.unique(arr["ep_id"] // 2)
    rng = np.random.default_rng(42)
    perm_g = rng.permutation(gids)
    n_tr = int(0.85 * len(perm_g))
    tr_g = set(perm_g[:n_tr].tolist())
    is_tr = np.isin(arr["ep_id"] // 2, list(tr_g))
    tr, va = arr[is_tr], arr[~is_tr]
    print(f"Split: train={len(tr):,} ({n_tr} games) | val={len(va):,} ({len(gids)-n_tr} games)", flush=True)

    mean_np, istd_np = compute_z2_norm(tr["x"])
    mean_t = torch.from_numpy(mean_np).to(device)
    istd_t = torch.from_numpy(istd_np).to(device)

    def to_gpu(sub):
        return {
            "x": torch.from_numpy(sub["x"].copy()).to(device),
            "acm": torch.from_numpy(sub["ac_mask"].copy()).to(device),
            "mv": torch.from_numpy(sub["move_bin"].astype(np.int64)).to(device),
            "ac": torch.from_numpy(sub["act_bin"].astype(np.int64)).to(device),
            "th": torch.from_numpy(sub["throw_bin"].astype(np.int64)).to(device),
            "ml": torch.from_numpy(sub["melee_bin"].astype(np.int64)).to(device),
            "da": torch.from_numpy(sub["dash_bin"].astype(np.int64)).to(device),
            "oa": torch.from_numpy(sub["opp_act_bin"].astype(np.int64)).to(device),
            "pw": torch.from_numpy(sub["pol_w"].copy()).to(device),
            "yv": torch.from_numpy(sub["y_val"].copy()).to(device),
        }

    gtr, gva = to_gpu(tr), to_gpu(va)
    pmv_t, p16_t, pth_t = build_soft_tables(device)

    # 1. Train Hyp2RootNet(512x3) initialized from WSP-Write 2.0 warm basin!
    net = Hyp2RootNet(512).to(device)
    wsp_write_init(net, mean_np, istd_np, scale=0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2.5e-4)
    epochs = 28
    bs = 1024
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-5)

    N_tr = len(tr)
    best_score = -1e9
    best_sd = None
    t0 = time.monotonic()

    def eval_val():
        net.eval()
        with torch.no_grad():
            xn = (gva["x"] - mean_t) * istd_t
            out = net(xn, 0.0)
            mv_l, ac_l, th_l, ml_l, da_l, v_r = out[:, :17], out[:, 17:22], out[:, 22:54], out[:, 54:70], out[:, 70:86], out[:, 86]
            ac_lm = ac_l.masked_fill(gva["acm"] == 0, -1e4)
            m_mv = gva["mv"] >= 0
            mv_acc = float((mv_l[m_mv].argmax(-1) == gva["mv"][m_mv]).float().mean())
            ac_acc = float((ac_lm.argmax(-1) == gva["ac"]).float().mean())
            m_th = gva["th"] >= 0
            th_acc = float((th_l[m_th].argmax(-1) == gva["th"][m_th]).float().mean()) if m_th.any() else 0.0
            m_off = m_th & (gva["th"] >= 11) & (gva["th"] <= 21)
            off_acc = float(((th_l[m_off].argmax(-1) >= 10) & (th_l[m_off].argmax(-1) <= 22)).float().mean()) if m_off.any() else 0.0
            m_ml = gva["ml"] >= 0
            ml_acc = float((ml_l[m_ml].argmax(-1) == gva["ml"][m_ml]).float().mean()) if m_ml.any() else 0.0
            m_da = gva["da"] >= 0
            da_acc = float((da_l[m_da].argmax(-1) == gva["da"][m_da]).float().mean()) if m_da.any() else 0.0
            vp = torch.tanh(v_r).cpu().numpy()
            yv = gva["yv"].cpu().numpy()
            vr = float(np.corrcoef(vp, yv)[0, 1])
            ac_p = torch.softmax(ac_lm, dim=-1).argmax(-1)
            th_rate = float((ac_p == 1).float().mean()) * 100.0
            sc = mv_acc + ac_acc + 0.5 * (th_acc + ml_acc + da_acc) + 0.8 * vr
            return sc, mv_acc, ac_acc, th_acc, off_acc, ml_acc, da_acc, vr, th_rate

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(N_tr, device=device)
        for s0 in range(0, N_tr, bs):
            idx = perm[s0:s0 + bs]
            xn = (gtr["x"][idx] - mean_t) * istd_t
            out = net(xn, 0.08)
            mv_l, ac_l, th_l, ml_l, da_l, v_r, oa_l = (
                out[:, :17], out[:, 17:22], out[:, 22:54], out[:, 54:70], out[:, 70:86], out[:, 86], out[:, 87:92]
            )
            pw = gtr["pw"][idx]
            # Calibrated focal-mild ACT loss (prevents throw over-firing while preserving rare blocks/clashes/kicks!)
            ac_lm = ac_l.masked_fill(gtr["acm"][idx] == 0, -1e4)
            ac_y = gtr["ac"][idx]
            logp_ac = F.log_softmax(ac_lm, dim=-1)
            nll_ac = -logp_ac.gather(1, ac_y.unsqueeze(1)).squeeze(1)
            pt_ac = torch.exp(-nll_ac.detach()).clamp(1e-4, 1.0)
            cls_w = torch.tensor([1.0, 2.2, 2.5, 2.0, 1.3], device=device)[ac_y]
            l_ac = (nll_ac * (1.0 - pt_ac).clamp_min(1e-4).pow(0.5) * cls_w * pw).sum() / pw.sum().clamp_min(1.0)

            # Soft-circular MOVE / THROW360 / MELEE360 / DASH360 losses
            m_mv = gtr["mv"][idx] >= 0
            if m_mv.any():
                l_mv = (-(pmv_t[gtr["mv"][idx][m_mv]] * F.log_softmax(mv_l[m_mv], dim=-1)).sum(-1) * pw[m_mv]).sum() / pw[m_mv].sum().clamp_min(1.0)
            else: l_mv = torch.tensor(0.0, device=device)
            m_th = gtr["th"][idx] >= 0
            if m_th.any():
                l_th = (-(pth_t[gtr["th"][idx][m_th]] * F.log_softmax(th_l[m_th], dim=-1)).sum(-1) * pw[m_th]).sum() / pw[m_th].sum().clamp_min(1.0)
            else: l_th = torch.tensor(0.0, device=device)
            m_ml = gtr["ml"][idx] >= 0
            if m_ml.any():
                l_ml = (-(p16_t[gtr["ml"][idx][m_ml]] * F.log_softmax(ml_l[m_ml], dim=-1)).sum(-1) * pw[m_ml]).sum() / pw[m_ml].sum().clamp_min(1.0)
            else: l_ml = torch.tensor(0.0, device=device)
            m_da = gtr["da"][idx] >= 0
            if m_da.any():
                l_da = (-(p16_t[gtr["da"][idx][m_da]] * F.log_softmax(da_l[m_da], dim=-1)).sum(-1) * pw[m_da]).sum() / pw[m_da].sum().clamp_min(1.0)
            else: l_da = torch.tensor(0.0, device=device)

            l_val = F.smooth_l1_loss(torch.tanh(v_r), gtr["yv"][idx])
            m_oa = gtr["oa"][idx] >= 0
            l_oa = F.cross_entropy(oa_l[m_oa], gtr["oa"][idx][m_oa]) if m_oa.any() else torch.tensor(0.0, device=device)

            loss = l_ac + 1.15 * l_mv + 0.90 * l_th + 0.80 * l_ml + 0.70 * l_da + 1.10 * l_val + 0.15 * l_oa
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sched.step()
        if ep in (1, 5, 10, 15, 20, 24, 28):
            sc, mva, aca, tha, offa, mla, daa, vr, thr = eval_val()
            print(f"  Root ep {ep:2d}/{epochs} [{time.monotonic()-t0:4.1f}s] | mv={100*mva:.1f}% ac={100*aca:.1f}% "
                  f"th360={100*tha:.1f}%(off={100*offa:.1f}%) ml360={100*mla:.1f}% da360={100*daa:.1f}% | val_r={vr:+.4f} | T={thr:.2f}%", flush=True)
            if sc > best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    ckpt_dir = HYP2 / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "mean": mean_np, "istd": istd_np, "h_mlp": 512}, ckpt_dir / "hyp2_s1_root.pt")

    # 2. Train High-Precision Hyp2LeafVNet(192x2) directly on Top-20 outcomes!
    lv = Hyp2LeafVNet(192).to(device)
    opt_l = torch.optim.AdamW(lv.parameters(), lr=1.5e-3, weight_decay=4e-4)
    sch_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=24, eta_min=5e-5)
    best_vr, best_lsd = -1.0, None
    for ep in range(1, 25):
        lv.train()
        perm = torch.randperm(N_tr, device=device)
        for s0 in range(0, N_tr, 2048):
            idx = perm[s0:s0 + 2048]
            xn = (gtr["x"][idx] - mean_t) * istd_t
            loss = F.smooth_l1_loss(torch.tanh(lv(xn)), gtr["yv"][idx])
            opt_l.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(lv.parameters(), 1.0); opt_l.step()
        sch_l.step()
        if ep in (1, 6, 12, 18, 24):
            lv.eval()
            with torch.no_grad():
                vp = torch.tanh(lv((gva["x"] - mean_t) * istd_t)).cpu().numpy()
                vr = float(np.corrcoef(vp, gva["yv"].cpu().numpy())[0, 1])
            print(f"  LeafV ep {ep:2d}/24 [{time.monotonic()-t0:4.1f}s] | val_r={vr:+.4f}", flush=True)
            if vr > best_vr:
                best_vr = vr
                best_lsd = {k: v.detach().cpu().clone() for k, v in lv.state_dict().items()}
    torch.save({"state_dict": best_lsd, "mean": mean_np, "istd": istd_np, "h": 192}, ckpt_dir / "hyp2_s1_leafv.pt")
    print(f"DONE Stage-1 in {time.monotonic()-t0:.1f}s! Best LeafV val_r={best_vr:+.4f}", flush=True)


if __name__ == "__main__":
    main()
