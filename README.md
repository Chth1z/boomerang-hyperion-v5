# Hyperion-V5 (`Chth1z` v5) — Open-Source Code & Weights for Boomerang 1v1 (`dartfu-v3`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Complete open-source code, training pipeline, single-file C++17 competition bot, and FP32 PyTorch weights for **Hyperion-V5** (`v_d251dbf903b5`), a neural-policy RL bot for [Meow AI Arena — Boomerang 1v1 (`dartfu-v3`)](https://arena.meowllm.top/rank/boomerang/).

- **Live Bot**: `Chth1z` (`b_df0c22cb5044`), active version `v5` (`v_d251dbf903b5`)
- **Play Against V5 in Browser**: https://arena.meowllm.top/ep11/play.html#opp=rank:v_d251dbf903b5
- **Runtime Speed**: `0.2–0.3 ms/step` p99 on single-core Linux x86-64 (`10 ms` server limit, `0` faults across 2,600+ ranked games)
- **Single-File Footprint**: `253,601` / `262,144` Unicode chars (`96.7%`) | `729,765` / `1,048,576` UTF-8 bytes (`69.6%`) | `0` NUL bytes
- **Training Hardware & Cost**: Single gaming laptop (**RTX 5060 Laptop 8 GB + Core Ultra 7 255HX**), **~2.1 hours** direct lineage (~99.5M env steps, ~0.3 kWh electricity ≈ ¥0.2 / \$0.03)

---

## Repository Contents

```text
boomerang-hyperion-v5/
├── bot/
│   └── player.cpp              # Exact deployed V5 single-file C++17 bot (SHA256: 02A1A41A...)
├── cpp/
│   ├── hyp2_obs.hpp            # 256-d Z2-equivariant World-Physics + O(1) APSP BFS + Collapse-Reachability
│   ├── hyp2_search.hpp         # Softmax/argmax helpers (+ optional piKL-Hedge equilibrium search, unused in V5)
│   ├── hyp3_tactics.hpp        # Exact-physics micro-guards + 0-lag anti-camp recall adapter
│   ├── extract_hyp2.cpp        # Public replay -> 256-d training dataset extractor
│   └── hyp2_vecenv.cpp         # Standalone OpenMP vectorized 1v1 RL environment (DLL / .so)
├── python/
│   ├── hyp2_net.py             # Exact Z2-Equivariant ResMLP (H=512x3) + WSP-Write 2.0 circuit initializer
│   ├── hyp2_export.py          # Row-wise INT8 + FP16 scales + 19-bit UTF-8 Unicode packer + AVX2/FMA C++ engine
│   ├── build_hyp3_bot.py       # Single-file C++17 bundler (reproduces bot/player.cpp bit-for-bit)
│   ├── train_hyp2_s1.py        # Stage-1 SFT trainer (WSP-Write warm basin + circular directional soft targets)
│   ├── prep_v4.py              # SFT alignment & WiSE-FT helper
│   ├── prep_v5.py              # V5 SFT anchor + V4->V5 WiSE-FT warm-start builder
│   ├── train_hyp2_roa.py       # Sharp ROA-Star Adversarial Exploiter League + R-NaD Nash PPO trainer
│   └── verify_v5.py            # Verifies Z2 symmetry, Model Soup identity, and bit-exact export parity
├── weights/
│   ├── v5_soup.pt              # Deployed V5 FP32 weights = (ema720 + ema810 + ema900) / 3 (1.51 MB)
│   ├── hyp2_roa_ema720.pt      # Soup constituent 1: V5 RL update 720 EMA (1.51 MB)
│   ├── hyp2_roa_ema810.pt      # Soup constituent 2: V5 RL update 810 EMA (1.51 MB)
│   ├── hyp2_roa_ema900.pt      # Soup constituent 3: V5 RL update 900 EMA (1.51 MB)
│   ├── hyp2_s1_v5.pt           # V5 Top-20 SFT discipline anchor (1.51 MB)
│   └── hyp5_init.pt            # V5 RL warm-start checkpoint (1.51 MB)
├── SHA256SUMS.txt
└── LICENSE
```

---

## Core Architecture & Technical Highlights

### 1. Exact $Z_2$-Equivariant Residual MLP (`370k → 734k` Effective Parameters)
In the egocentric frame where $u_x$ points from self to the lag-compensated enemy estimate and $u_y = u_x^\perp$, the game physics are strictly symmetric under reflection across $u_x$.

`Hyp2RootNet` (`python/hyp2_net.py`) enforces **exact algebraic $Z_2$ mirror equivariance** ($\max \|f(M_{\text{in}} x) - M_{\text{out}} f(x)\|_\infty < 10^{-6}$) across every `Z2Linear`, `Z2LayerNorm`, and `Z2Readout` layer:
- Backbone: `256 → 512 → 512 → 512` Residual MLP with LayerNorm + SiLU + direct linear skip connection `Ws` from normalized observations to outputs.
- **Parameter doubling for free**: Only half the rows are stored (`369,980` stored parameters), then mirror-expanded at startup into **`733,792` effective parameters** (`1.98×` capacity inside the same character budget).

### 2. 19-Bit UTF-8 Unicode Weight Packing + AVX2/FMA Inference (`0.2–0.3 ms/step`)
The arena enforces dual source limits (`<= 262,144` Unicode codepoints AND `<= 1,048,576` UTF-8 bytes, `0` NUL bytes):
- Every weight matrix is quantized row-wise to **symmetric INT8** with FP16 per-row scales (`hyp2_export.py`).
- Binary weight bytes are bit-packed at **19 bits per supplementary Unicode codepoint** (`U+10000..U+8FFFF`, i.e., `2.375 bytes/char`, 4 UTF-8 bytes each) inside a single `R"WSP(...)"` literal — achieving ~2.4× higher codepoint density than Base64 while staying comfortably under the 1 MiB UTF-8 byte ceiling (`253,601` chars / `729,765` bytes).
- At match tick 0 (`< 10 ms`), the bot decodes the weights and mirror-expands the $Z_2$ matrices into contiguous `int8_t` buffers. Per-step inference uses runtime-dispatched **AVX2 + FMA** (`__attribute__((target("avx2,fma")))` with scalar fallback), taking **0.2–0.3 ms** per step with zero tree search.

### 3. 256-Dim World-Physics & $O(1)$ Topology Observation (`cpp/hyp2_obs.hpp`)
- **Precomputed Per-Wave `PhaseMap`**: On tick 0, computes exact $O(1)$ All-Pairs Shortest-Path (APSP) BFS tables (`bfsDistMm`, `bfsDir`, `bfsCoreDir`) and **reverse-Dijkstra collapse-escape deadlines** (`latestWalk`, `latestDash`) for every map collapse wave — detecting doomed collapsing islands dozens of ticks early.
- **8 × 16-Sector Exact 360° Physics Rings** (dims `112..239`): `myWallDist`, `myColMargin`, `dashSafe` (full swept dash sim), `meleeHit` (slash/kick/zero-whiff block cone), `enKickPit` (exact `kick_stun` slide into pit), `clashWindow` (360° counter-clash), `walkSafeClear` (6-tick swept walk + incoming dart clearance), `throwIntercept` (ballistic intercept).
- **0-Lag Side-Channel Inference (`Tracker`)**: Even under the 4-tick opponent observation delay, own-dart state transitions (`D_RISE/D_CALL/flying → D_GROUND` away from walls) immediately reveal opponent blocks and clashes on tick 0.
- **Factorized Full-360° Action Space** (`OUT_DIM=96`): `MOVE` (17: stop + 16 compass), `ACT` (5), `THROW360` (32 non-uniform bins: `0°, ±1.5°, ±3.2°, ..., ±180°`), `MELEE360` (16), `DASH360` (16), plus auxiliary `VALUE` + `OPP_ACT` heads.

### 4. WSP-Write 2.0 → SFT → Sharp ROA-Star League + R-NaD PPO → Model Soup
1. **WSP-Write 2.0 Analytical Init**: Directly writes an exact $Z_2$-equivariant physics prior into `Z2Readout` skip weights `Ws` and biases `bh` before a single SGD step.
2. **Stage-1 SFT (`train_hyp2_s1.py` / `prep_v5.py`)**: Supervised warm-start on public Top-20 replays using circular Gaussian soft targets for directional heads and mild focal loss for rare actions (`THROW`/`MELEE`/`DASH`).
3. **Sharp ROA-Star League + R-NaD PPO (`train_hyp2_roa.py` + `hyp2_vecenv.cpp`)**:
   - **384 OpenMP parallel envs** (~21k env steps/s on a single laptop), asymmetric **288-d privileged critic** (sees true 0-lag enemy state during training; policy remains strictly public-info).
   - **6-Pillar Opponent League**: Symmetric Self-Play (`128`), Sharp-PFSP historical snapshots (`88`, `temp=0.28`), Live Best-Response Exploiter (`64`, refreshed when crushed >78%), 5-style C++ tactical archetypes (`64`: camper-blocker, counter-clasher, high-dash sniper, tempo brawler, bait-throw block-punisher), plus prior self-baselines (`40`).
   - **Dual KL Regularization**: Moving R-NaD Nash anchor (`anchor ← 0.7·anchor + 0.3·EMA` every 80 updates) + permanent gentle SFT action-rate anchor (`0.004`) to prevent throw-spam collapse.
4. **WiSE-FT & Model Soup**: Continual warm-starts via weight interpolation (`0.85·v4_ema600 + 0.15·s1_v5` + 2-epoch align), followed by 900 RL updates and equal-weight **Model Soup** `v5_soup = (ema720 + ema810 + ema900) / 3`.

### 5. Lightweight Runtime Micro-Guards (`cpp/hyp3_tactics.hpp`)
V5 runs **pure single-pass neural inference** (no search) wrapped with 3 surgical, ablation-verified guards (all other optional rules in `hyp3_tactics.hpp` are **disabled** in V5):
- `enableLethalMelee = 1`: Continuous-aim guaranteed lethal slash / pit-kick when opponent is provably locked or inescapable (verifying no lethal incoming dart during windup).
- `enablePitVeto = 1`: Exact integer braking-viability check vetoing self-pit suicides on walks/dashes/throws/melees.
- `enableStyleAdapt = 1` (`blockPenaltyK = 2.2`, move mixing & clash penalty `= 0`): 0-lag recall-block counter that suppresses/masks `A_RECALL` after repeated camped recall blocks to break infinite recall-block loops.
- **Disabled (`= 0`) in V5**: `enableExactBlock`, `enableClashVeto`, `baseMoveTemp`, `sniperMoveTemp`, `clashThrowPen`, `fakeRecallBait`, and `piKL-Hedge` search.

---

## Training Cost & Causal Lineage

All training ran locally on **1× NVIDIA GeForce RTX 5060 Laptop GPU (8 GB) + Intel Core Ultra 7 255HX + 32 GB RAM**:

| Stage | Description | Data / Steps | Wall-Clock Time |
|---|---|---|---:|
| 0. WSP-Write 2.0 | Analytical $Z_2$ circuit init (`scale=0.25`) | 0 SGD | < 1 s |
| 1. Stage-1 SFT (`hyp2_s1_root`) | 28 epochs on 571 public Top-20 games | 312k frames | ~3.2 min |
| 2. ROA-Star RL Round 1 (`ckpt_roa`) | 600 PPO updates + WiSE-FT/WSP circuit patch | 22.1M env steps | ~31.3 min |
| 3. ROA-Star RL Round 2 (`ckpt_roa_s3`) | 600 PPO updates → `s3_ema600` (v2/v3 base) | 22.1M env steps | ~35.5 min |
| 4. V4 Align + RL Round 3 (`ckpt_v4`) | 552-game SFT align (43 s) + 600 PPO updates → `v4_ema600` | 22.1M env steps | ~30.2 min |
| 5. V5 Align + RL Round 4 (`ckpt_v5`) | 647-game SFT align (34 s) + 900 PPO updates | 33.2M env steps | ~26.4 min |
| 6. Model Soup + INT8 Export | `(ema720 + ema810 + ema900)/3` → `bot/player.cpp` | 0 SGD | < 2 s |
| **Total Direct Causal Lineage** | **2,700 PPO updates + SFT** | **~99.5M env steps** | **~2.1 hours (~127 min)** |

- **Estimated Electricity**: `~2.1 h × ~140 W ≈ 0.30 kWh` (~¥0.2 / \$0.03 locally). Even including exploratory branches and thousands of local WSL benchmark games during the 6.3-hour sprint (`2026-11-30 06:30–12:48`), total power draw was under `1 kWh` (~¥0.5).
- **Cloud GPU Equivalent**: Renting a single RTX 4090 / A10G (~¥2–3/hr) for ~2 hours would cost **< ¥6 (< \$1)**.

---

## Benchmarks

- **Local 324-Game Sweep (`v5_soup_safe` vs ablations & live `v4`)**:
  - `v5_soup_safe`: **71.3%** overall WR | **63.9%** vs `v4_champ` | **69.4%** vs `s3_ema600` | **7** pit falls (down from 16 in `ema900_safe` and 22 in `ema900_pure`) | `0` faults
  - `v5_ema900_safe`: 67.1% overall WR | `v5_ema900_pure` (zero runtime guards): 65.1% overall WR
- **Sealed Holdout (10 unseen official ep11 AIs, 240 games)**: **78.5%** WR (`0` faults, `p99 = 0.5 ms`)
- **Anti-Exploiter Suite (240 games)**: **91.3%** WR (`0` faults, `p99 = 0.6 ms`)
- **Live Ladder (`arena.meowllm.top`)**: Peaked at **#4** and held Top 10 for a sustained period; currently `#15 / 285` at `597.5 ± 22.1` over `2,608` active ranked games (`1,317W-25D-1,266L`, `p99 = 0.3 ms`, `max = 0.3 ms`, `0` faults).

---

## Quickstart & Verification

### 1. Run Directly Against the Official Kit
Download the official competition kit from `https://arena.meowllm.top/api/rank/games/boomerang-1v1/kit.zip`, copy `bot/player.cpp` into the kit directory, and run:
```bash
python play.py --preflight --strict
python play.py --vs strong --sweep
```

### 2. Verify Weights, $Z_2$ Equivariance, and Bit-Exact Export
Requires Python 3.10+, `torch`, and `numpy`:
```bash
python python/verify_v5.py
```
This verifies:
1. Exact $Z_2$ mirror equivariance (`maxErr < 1e-5`) of `weights/v5_soup.pt`.
2. Exact parameter identity `v5_soup.pt == (ema720 + ema810 + ema900) / 3`.
3. Bit-exact regeneration of `bot/player.cpp` matching SHA256 `02A1A41AD9028D8963CD6BA578240DADB871C1C22BE4168B82CEE51E82A89DE0`.

### 3. Export Pure-NN or Custom Checkpoints
```bash
# Default V5 (neural core + 3 safe micro-guards)
python python/build_hyp3_bot.py --ckpt weights/v5_soup.pt --out bot/player.cpp

# Pure neural policy (zero runtime rules)
python python/build_hyp3_bot.py --ckpt weights/v5_soup.pt --out bot/player_pure.cpp --pure-nn
```

### 4. Compile Standalone RL VecEnv & Continue Fine-Tuning
Place the official `dart.hpp` (from `kit.zip`, MIT-licensed from [`chen-006/meow-ai-arena`](https://github.com/chen-006/meow-ai-arena)) in an include directory (e.g. `-I/path/to/kit`):
```bash
# Linux (shared library)
g++ -std=c++17 -O3 -march=native -fopenmp -shared -fPIC -I/path/to/kit cpp/hyp2_vecenv.cpp -o libhyp2_vecenv.so

# Continue ROA-Star RL fine-tuning from V5 weights
python python/train_hyp2_roa.py \
  --init-pt weights/v5_soup.pt \
  --s1-pt weights/hyp2_s1_v5.pt \
  --maps-dir /path/to/kit/maps \
  --vecenv-lib ./libhyp2_vecenv.so \
  --out-dir runs/my_v5_ft \
  --updates 300
```

---

## License & Acknowledgments

- All code and weights in this repository are released under the **MIT License** (`LICENSE`).
- Built for the [Meow AI Arena Boomerang 1v1](https://github.com/chen-006/meow-ai-arena) (`dartfu-v3`) benchmark. Official `dart.hpp`, `arena.cpp`, and maps are not redistributed here; download them directly from the official kit.
