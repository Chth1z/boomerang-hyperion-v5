#!/usr/bin/env python3
"""Build 100% self-contained single-file C++17 Hyperion-V5 bot from PyTorch weights.

Default settings reproduce the live deployed v5 bot (`v_d251dbf903b5`) bit-for-bit
from `weights/v5_soup.pt`.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

PY_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PY_DIR.parent
CPP_DIR = REPO_ROOT / "cpp"
sys.path.insert(0, str(PY_DIR))

from hyp2_export import export_hyp2_weights_hpp


def strip_hyp3_includes(src: str) -> str:
    out = []
    for ln in src.splitlines():
        s = ln.strip()
        if not s or s.startswith("//") or s == "#pragma once":
            continue
        if s.startswith('#include "hyp2_') or s.startswith('#include "hyp3_') or s.startswith('#include "dart.hpp"'):
            continue
        out.append(ln if 'R"WSP(' in ln else s)
    return "\n".join(out)


def build_hyp3_bot(
    root_ckpt: pathlib.Path,
    out_cpp: pathlib.Path,
    leaf_ckpt: pathlib.Path | None = None,
    v2_compat: int = 0,
    enable_exact_block: int = 0,
    enable_lethal_melee: int = 1,
    enable_pit_veto: int = 1,
    enable_clash_veto: int = 0,
    enable_style_adapt: int = 1,
    base_move_temp: float = 0.0,
    sniper_move_temp: float = 0.0,
    block_penalty_k: float = 2.2,
    clash_throw_pen: float = 0.0,
    fake_recall_bait: int = 0,
) -> dict:
    out_cpp.parent.mkdir(parents=True, exist_ok=True)
    tmp_hpp = out_cpp.with_suffix(".w.tmp.hpp")
    meta = export_hyp2_weights_hpp(root_ckpt, tmp_hpp, leaf_ckpt)
    w_src = strip_hyp3_includes(tmp_hpp.read_text(encoding="utf-8"))
    tmp_hpp.unlink(missing_ok=True)
    obs_src = strip_hyp3_includes((CPP_DIR / "hyp2_obs.hpp").read_text(encoding="utf-8"))
    srh_src = strip_hyp3_includes((CPP_DIR / "hyp2_search.hpp").read_text(encoding="utf-8"))
    tac_src = strip_hyp3_includes((CPP_DIR / "hyp3_tactics.hpp").read_text(encoding="utf-8"))

    glue = f'''
struct Hyp2NetWrap {{ static hyp2net::Engine& engine() {{ return hyp2net::engine(); }} }};
struct Hyp3Bot {{
    hyp3::Hyp3Agent<Hyp2NetWrap> agent;
    Hyp3Bot() {{
        agent.v3.v2Compat          = {int(v2_compat)};
        agent.v3.enableExactBlock  = {int(enable_exact_block)};
        agent.v3.enableLethalMelee = {int(enable_lethal_melee)};
        agent.v3.enablePitVeto     = {int(enable_pit_veto)};
        agent.v3.enableClashVeto   = {int(enable_clash_veto)};
        agent.v3.enableStyleAdapt  = {int(enable_style_adapt)};
        agent.v3.baseMoveTemp      = {base_move_temp:.4f};
        agent.v3.sniperMoveTemp    = {sniper_move_temp:.4f};
        agent.v3.blockPenaltyK     = {block_penalty_k:.4f};
        agent.v3.clashThrowPen     = {clash_throw_pen:.4f};
        agent.v3.fakeRecallBait    = {int(fake_recall_bait)};
    }}
    dart::Action decide(const dart::Obs& o) {{ return agent.decide(o); }}
}};
DART_MAIN(Hyp3Bot)
'''
    full = (
        '// Hyperion-V3: Z2-Equivariant ResMLP + Exact Physics Micro-Rules + In-Match Style Adaptation\n'
        '#include "dart.hpp"\n\n'
        + obs_src + "\n\n" + w_src + "\n\n" + srh_src + "\n\n" + tac_src + "\n" + glue
    )
    # Match original LF-normalized text emission on POSIX / CRLF-agnostic byte comparison
    with open(out_cpp, "w", encoding="utf-8") as fh:
        fh.write(full)
    raw_b = out_cpp.read_bytes()
    n_ch, n_by, n_nul = len(full), len(raw_b), raw_b.count(0)
    sha = hashlib.sha256(raw_b).hexdigest().upper()
    print(f"Built {out_cpp.name}: {n_ch:,} chars (<=262,144) | {n_by:,} bytes (<=1,048,576) | NUL={n_nul} | SHA256={sha}")
    assert n_ch <= 262144 and n_by <= 1048576 and n_nul == 0
    meta["bot_chars"], meta["bot_bytes"], meta["sha256"] = n_ch, n_by, sha
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a Hyperion-V5 PyTorch checkpoint to a single-file C++17 bot.")
    ap.add_argument("--ckpt", type=pathlib.Path, default=REPO_ROOT / "weights" / "v5_soup.pt")
    ap.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "bot" / "player.cpp")
    ap.add_argument("--pure-nn", action="store_true", help="Disable all runtime micro-guards (pure neural policy)")
    args = ap.parse_args()

    if args.pure_nn:
        build_hyp3_bot(
            args.ckpt, args.out,
            enable_exact_block=0, enable_lethal_melee=0, enable_pit_veto=0,
            enable_clash_veto=0, enable_style_adapt=0,
            base_move_temp=0.0, sniper_move_temp=0.0, clash_throw_pen=0.0, fake_recall_bait=0,
        )
    else:
        build_hyp3_bot(args.ckpt, args.out)


if __name__ == "__main__":
    main()
