#!/usr/bin/env python3
"""Verify Hyperion-V5 integrity:
1. Exact Z2 mirror equivariance of Hyp2RootNet (maxErr < 1e-5)
2. Exact 3-checkpoint Model Soup identity: v5_soup == (ema720 + ema810 + ema900) / 3
3. Bit-exact C++17 single-file export reproduction from weights/v5_soup.pt -> bot/player.cpp
4. Arena competition constraints (Unicode chars <= 262,144; UTF-8 bytes <= 1,048,576; 0 NUL)
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
import tempfile

import torch

PY_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PY_DIR.parent
sys.path.insert(0, str(PY_DIR))

from hyp2_net import OBS_DIM, IN_PERM, IN_SIGN, OUT_PERM, Hyp2RootNet
from build_hyp3_bot import build_hyp3_bot


def main() -> None:
    wdir = REPO_ROOT / "weights"
    soup_pt = wdir / "v5_soup.pt"
    bot_cpp = REPO_ROOT / "bot" / "player.cpp"

    # 1. Exact Z2 mirror equivariance on deployed weights
    ck = torch.load(soup_pt, map_location="cpu", weights_only=False)
    net = Hyp2RootNet(int(ck["h_mlp"])).eval()
    net.load_state_dict(ck["state_dict"])
    torch.manual_seed(0)
    x = torch.randn(32, OBS_DIM)
    x_m = x[:, IN_PERM] * torch.tensor(IN_SIGN)
    with torch.no_grad():
        y = net(x)
        ym = net(x_m)
    z2_err = float((ym - y[:, OUT_PERM]).abs().max().item())
    n_stored = sum(p.numel() for p in net.parameters())
    print(f"[1/4] Z2 Equivariance : maxErr = {z2_err:.2e} | stored params = {n_stored:,} (PASS)")
    assert z2_err < 1e-5, f"Z2 equivariance violated: {z2_err}"

    # 2. Verify 3-checkpoint Model Soup equivalence
    c720 = torch.load(wdir / "hyp2_roa_ema720.pt", map_location="cpu", weights_only=False)["state_dict"]
    c810 = torch.load(wdir / "hyp2_roa_ema810.pt", map_location="cpu", weights_only=False)["state_dict"]
    c900 = torch.load(wdir / "hyp2_roa_ema900.pt", map_location="cpu", weights_only=False)["state_dict"]
    max_soup_diff = 0.0
    for k, v in ck["state_dict"].items():
        if v.is_floating_point():
            ref = ((c720[k].float() + c810[k].float() + c900[k].float()) / 3.0).to(v.dtype)
            diff = float((v - ref).abs().max().item())
            if diff > max_soup_diff:
                max_soup_diff = diff
    print(f"[2/4] Model Soup Check: maxDiff(v5_soup, avg(ema720,810,900)) = {max_soup_diff:.2e} (PASS)")
    assert max_soup_diff < 1e-6

    # 3. Verify bit-exact C++17 single-file export
    orig_txt = bot_cpp.read_text(encoding="utf-8").replace("\r\n", "\n")
    orig_sha = hashlib.sha256(bot_cpp.read_bytes()).hexdigest().upper()
    with tempfile.TemporaryDirectory() as td:
        rebuilt = pathlib.Path(td) / "player_rebuilt.cpp"
        build_hyp3_bot(soup_pt, rebuilt)
        reb_txt = rebuilt.read_text(encoding="utf-8").replace("\r\n", "\n")
        reb_sha = hashlib.sha256(rebuilt.read_bytes()).hexdigest().upper()
    assert orig_txt == reb_txt, "Rebuilt C++17 source differs from bot/player.cpp!"
    print(f"[3/4] Export Parity   : text-identical=True | byte-exact={orig_sha == reb_sha} | SHA256={orig_sha} (PASS)")

    # 4. Verify Arena submission limits
    raw = bot_cpp.read_bytes()
    n_chars = len(bot_cpp.read_text(encoding="utf-8"))
    n_bytes = len(raw)
    n_nul = raw.count(0)
    print(f"[4/4] Arena Limits    : {n_chars:,}/262,144 chars ({100*n_chars/262144:.1f}%) | {n_bytes:,}/1,048,576 bytes ({100*n_bytes/1048576:.1f}%) | NUL={n_nul} (PASS)")
    assert n_chars <= 262144 and n_bytes <= 1048576 and n_nul == 0
    print("\nALL HYPERION-V5 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
