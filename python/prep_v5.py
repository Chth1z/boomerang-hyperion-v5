#!/usr/bin/env python3
"""Prepare Hyperion-V5 SFT anchor (hyp2_s1_v5.pt) and warm-start (hyp5_init.pt)
incorporating all fresh v_4ba8fee9fc5a live Top-12 replays + exact D_CALL recall-block feature."""
from __future__ import annotations

import pathlib, sys
import numpy as np
import torch

HYP2 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HYP2))
from train_hyp2_s1 import REC_DTYPE, build_soft_tables
from prep_v4 import train_sft


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    base_ck = torch.load(HYP2 / "ckpt" / "hyp2_s1_root.pt", map_location="cpu", weights_only=False)
    v4_ck = torch.load(HYP2 / "ckpt_v4" / "hyp2_roa_ema600.pt", map_location="cpu", weights_only=False)
    mean_np = base_ck["mean"].astype(np.float32)
    istd_np = base_ck["istd"].astype(np.float32)

    bin_p = HYP2 / "data" / "top20_hyp2_v5.bin"
    arr = np.fromfile(bin_p, dtype=REC_DTYPE)
    gids = np.unique(arr["ep_id"] // 2)
    rng = np.random.default_rng(88)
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

    s1_sd = train_sft(base_ck["state_dict"], mean_np, istd_np, gtr, gva, pmv_t, p16_t, pth_t, device, lr=4.5e-4, epochs=14, label="S1-v5")
    s1_pt = HYP2 / "ckpt" / "hyp2_s1_v5.pt"
    torch.save({"state_dict": s1_sd, "mean": mean_np, "istd": istd_np, "h_mlp": 512}, s1_pt)
    print(f"Saved -> {s1_pt}", flush=True)

    # Warm-start directly from our live Hyperion-V4 champion (0.85 * v4_ema600 + 0.15 * s1_v5) + 2 gentle align epochs!
    wise_sd = {}
    for k in v4_ck["state_dict"]:
        v4 = v4_ck["state_dict"][k]
        v1 = s1_sd[k]
        wise_sd[k] = (0.85 * v4.float() + 0.15 * v1.float()).to(v4.dtype) if v4.is_floating_point() else v4.clone()

    init_sd = train_sft(wise_sd, mean_np, istd_np, gtr, gva, pmv_t, p16_t, pth_t, device, lr=8.0e-5, epochs=2, label="V5-WarmAlign")
    init_pt = HYP2 / "ckpt" / "hyp5_init.pt"
    torch.save({"state_dict": init_sd, "mean": mean_np, "istd": istd_np, "h_mlp": 512}, init_pt)
    print(f"Saved -> {init_pt}", flush=True)


if __name__ == "__main__":
    main()
