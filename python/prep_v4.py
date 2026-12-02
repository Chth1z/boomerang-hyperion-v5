#!/usr/bin/env python3
"""Prepare Hyperion-V4 coordinate-aligned SFT anchor (hyp2_s1_v4b.pt) and warm-start (hyp4_init.pt)
using ALL 5 newly fixed physics sensors on all 825 unique Top-20 games."""
from __future__ import annotations

import pathlib, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HYP2 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HYP2))
from hyp2_net import Hyp2RootNet
from train_hyp2_s1 import REC_DTYPE, build_soft_tables


def train_sft(init_sd, mean_np, istd_np, gtr, gva, pmv_t, p16_t, pth_t, device, lr, epochs, label):
    mean_t = torch.from_numpy(mean_np).to(device)
    istd_t = torch.from_numpy(istd_np).to(device)
    net = Hyp2RootNet(512).to(device)
    net.load_state_dict(init_sd)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    t0 = time.monotonic()
    n_tr = gtr["x"].shape[0]

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr, device=device)
        for s0 in range(0, n_tr, 1024):
            idx = perm[s0:s0 + 1024]
            xn = (gtr["x"][idx] - mean_t) * istd_t
            out = net(xn, 0.05)
            mv_l, ac_l, th_l, ml_l, da_l, v_r, oa_l = (
                out[:, :17], out[:, 17:22], out[:, 22:54], out[:, 54:70], out[:, 70:86], out[:, 86], out[:, 87:92]
            )
            pw = gtr["pw"][idx]
            ac_lm = ac_l.masked_fill(gtr["acm"][idx] == 0, -1e4)
            ac_y = gtr["ac"][idx]
            logp_ac = F.log_softmax(ac_lm, dim=-1)
            nll_ac = -logp_ac.gather(1, ac_y.unsqueeze(1)).squeeze(1)
            pt_ac = torch.exp(-nll_ac.detach()).clamp(1e-4, 1.0)
            cls_w = torch.tensor([1.0, 2.0, 2.8, 2.0, 1.3], device=device)[ac_y]
            l_ac = (nll_ac * (1.0 - pt_ac).clamp_min(1e-4).pow(0.5) * cls_w * pw).sum() / pw.sum().clamp_min(1.0)
            m_mv = gtr["mv"][idx] >= 0
            l_mv = (-(pmv_t[gtr["mv"][idx][m_mv]] * F.log_softmax(mv_l[m_mv], dim=-1)).sum(-1) * pw[m_mv]).sum() / pw[m_mv].sum().clamp_min(1.0) if m_mv.any() else 0.0
            m_th = gtr["th"][idx] >= 0
            l_th = (-(pth_t[gtr["th"][idx][m_th]] * F.log_softmax(th_l[m_th], dim=-1)).sum(-1) * pw[m_th]).sum() / pw[m_th].sum().clamp_min(1.0) if m_th.any() else 0.0
            m_ml = gtr["ml"][idx] >= 0
            l_ml = (-(p16_t[gtr["ml"][idx][m_ml]] * F.log_softmax(ml_l[m_ml], dim=-1)).sum(-1) * pw[m_ml]).sum() / pw[m_ml].sum().clamp_min(1.0) if m_ml.any() else 0.0
            m_da = gtr["da"][idx] >= 0
            l_da = (-(p16_t[gtr["da"][idx][m_da]] * F.log_softmax(da_l[m_da], dim=-1)).sum(-1) * pw[m_da]).sum() / pw[m_da].sum().clamp_min(1.0) if m_da.any() else 0.0
            l_val = F.smooth_l1_loss(torch.tanh(v_r), gtr["yv"][idx])
            m_oa = gtr["oa"][idx] >= 0
            l_oa = F.cross_entropy(oa_l[m_oa], gtr["oa"][idx][m_oa]) if m_oa.any() else 0.0
            loss = l_ac + 1.15 * l_mv + 0.90 * l_th + 0.95 * l_ml + 0.70 * l_da + 1.10 * l_val + 0.15 * l_oa
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
        if ep in (1, epochs // 2, epochs):
            net.eval()
            with torch.no_grad():
                out = net((gva["x"] - mean_t) * istd_t, 0.0)
                ac_lm = out[:, 17:22].masked_fill(gva["acm"] == 0, -1e4)
                m_ml = gva["ml"] >= 0
                ml_acc = float((out[:, 54:70][m_ml].argmax(-1) == gva["ml"][m_ml]).float().mean()) if m_ml.any() else 0.0
                m_th = gva["th"] >= 0
                th_acc = float((out[:, 22:54][m_th].argmax(-1) == gva["th"][m_th]).float().mean()) if m_th.any() else 0.0
                vr = float(np.corrcoef(torch.tanh(out[:, 86]).cpu().numpy(), gva["yv"].cpu().numpy())[0, 1])
                ac_p = ac_lm.argmax(-1)
                print(
                    f"  [{label}] ep {ep:2d}/{epochs} [{time.monotonic()-t0:4.1f}s] | ac={100*float((ac_p==gva['ac']).float().mean()):.1f}% "
                    f"th360={100*th_acc:.1f}% ml360={100*ml_acc:.1f}% val_r={vr:+.4f} "
                    f"T={100*float((ac_p==1).float().mean()):.2f}% M={100*float((ac_p==2).float().mean()):.2f}%",
                    flush=True,
                )
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ck = torch.load(HYP2 / "ckpt" / "hyp2_s1_root.pt", map_location="cpu", weights_only=False)
    s3_ck = torch.load(HYP2 / "ckpt_roa_s3" / "hyp2_roa_ema600.pt", map_location="cpu", weights_only=False)
    mean_np = base_ck["mean"].astype(np.float32)
    istd_np = base_ck["istd"].astype(np.float32)

    bin_p = HYP2 / "data" / "top20_hyp2_v4b.bin"
    arr = np.fromfile(bin_p, dtype=REC_DTYPE)
    gids = np.unique(arr["ep_id"] // 2)
    rng = np.random.default_rng(77)
    pg = rng.permutation(gids)
    tr_g = set(pg[:int(0.88 * len(pg))].tolist())
    is_tr = np.isin(arr["ep_id"] // 2, list(tr_g))
    tr, va = arr[is_tr], arr[~is_tr]
    print(f"Loaded {bin_p.name}: {len(arr):,} frames ({len(gids)} unique Top games) -> tr={len(tr):,} va={len(va):,}", flush=True)

    def to_gpu(sub):
        return {
            k: torch.from_numpy(sub[f].astype(dt) if dt else sub[f].copy()).to(device)
            for k, f, dt in [
                ("x", "x", None), ("acm", "ac_mask", None), ("mv", "move_bin", np.int64),
                ("ac", "act_bin", np.int64), ("th", "throw_bin", np.int64), ("ml", "melee_bin", np.int64),
                ("da", "dash_bin", np.int64), ("oa", "opp_act_bin", np.int64), ("pw", "pol_w", None), ("yv", "y_val", None),
            ]
        }

    gtr, gva = to_gpu(tr), to_gpu(va)
    pmv_t, p16_t, pth_t = build_soft_tables(device)

    # 1. Clean Top-20 SFT anchor (hyp2_s1_v4b.pt) with ALL 5 fixed physics sensors
    s1_sd = train_sft(base_ck["state_dict"], mean_np, istd_np, gtr, gva, pmv_t, p16_t, pth_t, device, lr=4.5e-4, epochs=14, label="S1-v4b")
    s1_pt = HYP2 / "ckpt" / "hyp2_s1_v4b.pt"
    torch.save({"state_dict": s1_sd, "mean": mean_np, "istd": istd_np, "h_mlp": 512}, s1_pt)
    print(f"Saved -> {s1_pt}", flush=True)

    # 2. Warm-Start for V4 RL: 0.80 * s3_ema600 + 0.20 * s1_v4b (WiSE-FT) + 2 gentle alignment epochs to the 5 fixed physics sensors!
    wise_sd = {}
    for k in s3_ck["state_dict"]:
        v3 = s3_ck["state_dict"][k]
        v1 = s1_sd[k]
        wise_sd[k] = (0.80 * v3.float() + 0.20 * v1.float()).to(v3.dtype) if v3.is_floating_point() else v3.clone()

    init_sd = train_sft(wise_sd, mean_np, istd_np, gtr, gva, pmv_t, p16_t, pth_t, device, lr=1.0e-4, epochs=2, label="V4-WarmAlign")
    init_pt = HYP2 / "ckpt" / "hyp4_init.pt"
    torch.save({"state_dict": init_sd, "mean": mean_np, "istd": istd_np, "h_mlp": 512}, init_pt)
    print(f"Saved -> {init_pt}", flush=True)


if __name__ == "__main__":
    main()
