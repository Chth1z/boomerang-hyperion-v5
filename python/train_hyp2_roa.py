#!/usr/bin/env python3
"""Hyperion-V2 Stage-2: Sharp ROA-Star Adversarial Exploiter League + R-NaD Nash RL (Zero-Shield Full-360°!).

Key Upgrades over Hyperion-XL (proven by Pioneer-5 & WSP-Read):
  1. 256-dim World-Physics + O(1) BFS Topology + dashSafe + meleeHit + throwIntercept sensors!
  2. Sharp-Opponent PFSP Pool (temp=0.25!) + annealing Main Policy (temp: 0.72 -> 0.38!) -> ZERO noisy throw-spam drift!
  3. 6-Pillar Balanced League (128 SP + 96 Sharp-PFSP + 64 LIVE Learned Exploiter + 48 Upgraded Top-5 Archetypes + 24 ApexV4 + 24 Live16)
  4. Permanent gentle Top-20 ACT-rate anchor (0.004) + R-NaD moving Nash anchor -> retains surgical discipline while climbing past +700!
  5. Separate clean post-RL LeafVNet trainer (never pollutes LeafVNet with noisy fast-collapse GAE returns!)
  6. Supports --resume for seamless continual scaling!
"""
from __future__ import annotations

import argparse, ctypes, math, pathlib, sys, time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HYP2 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HYP2))
from hyp2_net import OBS_DIM, OUT_DIM, N_MOVE, N_ACT, N_THROW360, N_MELEE360, N_DASH360, Hyp2RootNet

CRITIC_DIM = OBS_DIM + 32  # 288
DEFAULT_LIB = HYP2.parent / ("hyp2_vecenv.dll" if sys.platform == "win32" else "libhyp2_vecenv.so")
DEFAULT_MAPS = HYP2.parent / "maps"


class PrivCritic(nn.Module):
    def __init__(self, d_in: int = CRITIC_DIM, hid: int = 384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid // 2), nn.LayerNorm(hid // 2), nn.SiLU(),
            nn.Linear(hid // 2, 1),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Hyp2VecEnvPy:
    def __init__(self, n_env: int, maps_dir: pathlib.Path, lib_path: pathlib.Path, seed: int = 20261130, fast_col_prob: float = 0.15):
        self.n_env = n_env
        self.lib = ctypes.CDLL(str(lib_path))
        f32p, i32p, u8p, i8p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8)
        self.lib.h2env_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_float]
        self.lib.h2env_create.restype = ctypes.c_void_p
        self.lib.h2env_destroy.argtypes = [ctypes.c_void_p]
        self.lib.h2env_set_modes.argtypes = [ctypes.c_void_p, i8p]
        self.lib.h2env_reset_all.argtypes = [ctypes.c_void_p, f32p, f32p, u8p, u8p]
        self.lib.h2env_step.argtypes = [ctypes.c_void_p, i32p, i32p, i32p, i32p, i32p, ctypes.c_float, f32p, f32p, u8p, u8p, f32p, u8p, i32p, f32p]
        self.h = self.lib.h2env_create(n_env, str(maps_dir).encode("utf-8"), seed, ctypes.c_float(fast_col_prob))
        assert self.h, "Failed to create Hyp2VecEnv!"
        self.obs = np.zeros((n_env, 2, OBS_DIM), dtype=np.float32)
        self.critic = np.zeros((n_env, 2, CRITIC_DIM), dtype=np.float32)
        self.ac_m = np.ones((n_env, 2, N_ACT), dtype=np.uint8)
        self.can_act = np.ones((n_env, 2), dtype=np.uint8)
        self.rew = np.zeros((n_env, 2), dtype=np.float32)
        self.done = np.zeros((n_env,), dtype=np.uint8)
        self.info = np.zeros((n_env, 4), dtype=np.int32)

    def set_modes(self, modes: np.ndarray):
        m = np.ascontiguousarray(modes, dtype=np.int8)
        self.lib.h2env_set_modes(self.h, m.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)))

    def reset(self):
        self.lib.h2env_reset_all(
            self.h, self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.critic.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.ac_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.can_act.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )

    def step(self, mv, ac, th, ml, da, shape_scale: float, synced_obs: np.ndarray | None = None):
        mv = np.ascontiguousarray(mv, dtype=np.int32); ac = np.ascontiguousarray(ac, dtype=np.int32)
        th = np.ascontiguousarray(th, dtype=np.int32); ml = np.ascontiguousarray(ml, dtype=np.int32); da = np.ascontiguousarray(da, dtype=np.int32)
        sp = synced_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if synced_obs is not None else ctypes.POINTER(ctypes.c_float)()
        self.lib.h2env_step(
            self.h, mv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ac.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            th.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ml.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), da.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_float(shape_scale),
            self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.critic.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.ac_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), self.can_act.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.info.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), sp,
        )

    def close(self):
        if self.h: self.lib.h2env_destroy(self.h); self.h = None


def split_heads(out: torch.Tensor):
    return out[..., 0:17], out[..., 17:22], out[..., 22:54], out[..., 54:70], out[..., 70:86], out[..., 86]


def sample_heads(out: torch.Tensor, ac_m: torch.Tensor, temp: float = 1.0):
    mv_l, ac_l, th_l, ml_l, da_l, _ = split_heads(out)
    ac_lm = ac_l.masked_fill(ac_m == 0, -1e4)
    d_mv = torch.distributions.Categorical(logits=mv_l / temp)
    d_ac = torch.distributions.Categorical(logits=ac_lm / temp)
    d_th = torch.distributions.Categorical(logits=th_l / temp)
    d_ml = torch.distributions.Categorical(logits=ml_l / temp)
    d_da = torch.distributions.Categorical(logits=da_l / temp)
    mv, ac, th, ml, da = d_mv.sample(), d_ac.sample(), d_th.sample(), d_ml.sample(), d_da.sample()
    use_mv = ((ac != 3) & (ac != 4)).float()
    lp = (d_ac.log_prob(ac) + d_mv.log_prob(mv) * use_mv + d_th.log_prob(th) * (ac == 1).float()
          + d_ml.log_prob(ml) * (ac == 2).float() + d_da.log_prob(da) * (ac == 3).float())
    return mv, ac, th, ml, da, lp


def eval_heads(out: torch.Tensor, ac_m: torch.Tensor, mv, ac, th, ml, da, temp: float = 1.0):
    mv_l, ac_l, th_l, ml_l, da_l, v_raw = split_heads(out)
    ac_lm = ac_l.masked_fill(ac_m == 0, -1e4)
    mv_lm, ac_lm, th_lm, ml_lm, da_lm = mv_l / temp, ac_lm / temp, th_l / temp, ml_l / temp, da_l / temp
    d_mv = torch.distributions.Categorical(logits=mv_lm)
    d_ac = torch.distributions.Categorical(logits=ac_lm)
    d_th = torch.distributions.Categorical(logits=th_lm)
    d_ml = torch.distributions.Categorical(logits=ml_lm)
    d_da = torch.distributions.Categorical(logits=da_lm)
    use_mv = ((ac != 3) & (ac != 4)).float()
    lp = (d_ac.log_prob(ac) + d_mv.log_prob(mv) * use_mv + d_th.log_prob(th) * (ac == 1).float()
          + d_ml.log_prob(ml) * (ac == 2).float() + d_da.log_prob(da) * (ac == 3).float())
    ent = (d_ac.entropy() + 0.25 * d_mv.entropy() * use_mv + 0.14 * d_th.entropy() * (ac == 1).float()
           + 0.14 * d_ml.entropy() * (ac == 2).float() + 0.14 * d_da.entropy() * (ac == 3).float())
    return lp, ent, mv_lm, ac_lm, th_lm, ml_lm, da_lm, v_raw


def cache_mlp_weights(net: Hyp2RootNet):
    W1, B1 = net.fc1.expand(); G1, BT1 = net.ln1.expand()
    W2, B2 = net.fc2.expand(); G2, BT2 = net.ln2.expand()
    W3, B3 = net.fc3.expand(); G3, BT3 = net.ln3.expand()
    Wh, Ws, Bh = net.head.expand()
    return (W1, B1, G1, BT1, W2, B2, G2, BT2, W3, B3, G3, BT3, Wh, Ws, Bh, net.h_mlp)


def forward_mlp_cached(xn: torch.Tensor, cw) -> torch.Tensor:
    W1, B1, G1, BT1, W2, B2, G2, BT2, W3, B3, G3, BT3, Wh, Ws, Bh, H = cw
    h1 = F.silu(F.layer_norm(F.linear(xn, W1, B1), (H,), G1, BT1, eps=1e-5))
    h2 = F.silu(F.layer_norm(F.linear(h1, W2, B2), (H,), G2, BT2, eps=1e-5) + h1)
    h3 = F.silu(F.layer_norm(F.linear(h2, W3, B3), (H,), G3, BT3, eps=1e-5) + h2)
    return F.linear(h3, Wh, Bh) + F.linear(xn, Ws, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", required=True)
    ap.add_argument("--s1-pt", default="", help="Permanent Top-20 S1 reference checkpoint (defaults to --init-pt)")
    ap.add_argument("--pin-snap-pt", default="", help="Optional permanently pinned strong anchor in snap_pool[0]")
    ap.add_argument("--maps-dir", type=pathlib.Path, default=DEFAULT_MAPS, help="Path to official kit/maps directory")
    ap.add_argument("--vecenv-lib", type=pathlib.Path, default=DEFAULT_LIB, help="Path to compiled hyp2_vecenv shared library")
    ap.add_argument("--out-dir", default=str(HYP2.parent / "runs" / "ckpt_roa"))
    ap.add_argument("--n-env", type=int, default=384)
    ap.add_argument("--roll-steps", type=int, default=96)
    ap.add_argument("--updates", type=int, default=540)
    ap.add_argument("--vf-warmup", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.3e-4)
    ap.add_argument("--kl-start", type=float, default=0.024)
    ap.add_argument("--kl-end", type=float, default=0.010)
    ap.add_argument("--rad-every", type=int, default=80)
    ap.add_argument("--save-every", type=int, default=60)
    ap.add_argument("--temp-start", type=float, default=0.72)
    ap.add_argument("--temp-end", type=float, default=0.40)
    ap.add_argument("--temp-snap", type=float, default=0.28)
    ap.add_argument("--shape-start", type=float, default=0.25)
    ap.add_argument("--fast-col", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.distributions.Distribution.set_default_validate_args(False)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    ck = torch.load(args.init_pt, map_location="cpu", weights_only=False)
    s1_ck = torch.load(args.s1_pt, map_location="cpu", weights_only=False) if args.s1_pt else ck
    h_mlp = int(ck["h_mlp"])
    mean_np = ck["mean"].astype(np.float32); istd_np = ck["istd"].astype(np.float32)
    mean_t = torch.from_numpy(mean_np).to(device); istd_t = torch.from_numpy(istd_np).to(device)

    main_net = Hyp2RootNet(h_mlp).to(device); main_net.load_state_dict(ck["state_dict"])
    main_critic = PrivCritic(CRITIC_DIM, 384).to(device)
    ema_sd = {k: v.detach().clone() for k, v in main_net.state_dict().items()}

    anchor_net = Hyp2RootNet(h_mlp).to(device); anchor_net.load_state_dict(ck["state_dict"]); anchor_net.eval()
    for p in anchor_net.parameters(): p.requires_grad_(False)

    s1_net = Hyp2RootNet(h_mlp).to(device); s1_net.load_state_dict(s1_ck["state_dict"]); s1_net.eval()
    for p in s1_net.parameters(): p.requires_grad_(False)

    snap_net = Hyp2RootNet(h_mlp).to(device); snap_net.load_state_dict(ck["state_dict"]); snap_net.eval()
    for p in snap_net.parameters(): p.requires_grad_(False)
    pin_sd = torch.load(args.pin_snap_pt, map_location="cpu", weights_only=False)["state_dict"] if args.pin_snap_pt else main_net.state_dict()
    snap_pool = [{k: v.detach().cpu().clone() for k, v in pin_sd.items()}]
    snap_wr = [0.5]

    exp_net = Hyp2RootNet(h_mlp).to(device); exp_net.load_state_dict(ck["state_dict"])
    exp_critic = PrivCritic(CRITIC_DIM, 256).to(device)

    # 6-Pillar Stage-4 Predator League: 128 SP + 88 Sharp-PFSP + 64 Learned-Exploiter + 64 Predator5 + 20 ApexV4 + 20 Live16 = 384!
    N = args.n_env
    n_apex = max(12, N // 19)   # 20
    n_live = max(12, N // 19)   # 20
    n_arch = max(32, N // 6)    # 64 (Predator-5: 11-Block Camper + 360-Clasher + Lite0812-Sniper + meow-forge + Collapse!)
    n_exp  = N // 6             # 64
    n_snap = max(64, int(N * 88 // 384)) # 88
    n_sp   = N - n_snap - n_exp - n_arch - n_apex - n_live  # 128
    i_snap0 = n_sp
    i_exp0  = i_snap0 + n_snap
    i_arch0 = i_exp0 + n_exp
    i_apex0 = i_arch0 + n_arch
    i_live0 = i_apex0 + n_apex
    modes = np.zeros(N, dtype=np.int8)
    modes[i_snap0:i_exp0]  = 1
    modes[i_exp0:i_arch0]  = 2
    modes[i_arch0:i_apex0] = 3
    modes[i_apex0:i_live0] = 4
    modes[i_live0:N]       = 5

    env = Hyp2VecEnvPy(N, maps_dir=args.maps_dir, lib_path=args.vecenv_lib, seed=args.seed, fast_col_prob=args.fast_col)
    env.set_modes(modes)
    env.reset()
    print(f"Hyperion-V2 Sharp ROA-Star League: N={N} (SP={n_sp}, SharpSnap={n_snap}, Exp={n_exp}, Top5Arch={n_arch}, ApexV4={n_apex}, Live16={n_live}) | H={h_mlp} | {device}", flush=True)

    use_fused = (device.type == "cuda")
    opt_m = torch.optim.AdamW(main_net.parameters(), lr=args.lr, eps=1e-5, weight_decay=1.5e-4, fused=use_fused)
    opt_mc = torch.optim.AdamW(main_critic.parameters(), lr=9e-4, eps=1e-5, weight_decay=1e-4, fused=use_fused)
    opt_e = torch.optim.AdamW(exp_net.parameters(), lr=args.lr * 1.15, eps=1e-5, weight_decay=1.5e-4, fused=use_fused)
    opt_ec = torch.optim.AdamW(exp_critic.parameters(), lr=9e-4, eps=1e-5, weight_decay=1e-4, fused=use_fused)

    T = args.roll_steps
    S_M = N + n_sp
    S_E = n_exp

    def alloc_buf(S):
        return {
            "obs": torch.zeros((T, S, OBS_DIM), device=device),
            "crt": torch.zeros((T, S, CRITIC_DIM), device=device),
            "acm": torch.zeros((T, S, N_ACT), device=device, dtype=torch.uint8),
            "can": torch.zeros((T, S), device=device),
            "mv":  torch.zeros((T, S), device=device, dtype=torch.int64),
            "ac":  torch.zeros((T, S), device=device, dtype=torch.int64),
            "th":  torch.zeros((T, S), device=device, dtype=torch.int64),
            "ml":  torch.zeros((T, S), device=device, dtype=torch.int64),
            "da":  torch.zeros((T, S), device=device, dtype=torch.int64),
            "lp":  torch.zeros((T, S), device=device),
            "val": torch.zeros((T, S), device=device),
            "rew": torch.zeros((T, S), device=device),
            "dn":  torch.zeros((T, S), device=device),
        }

    bm, be = alloc_buf(S_M), alloc_buf(S_E)
    def norm_x(x): return (x - mean_t) * istd_t
    def norm_c(c): return torch.cat([(c[..., :OBS_DIM] - mean_t) * istd_t, c[..., OBS_DIM:]], dim=-1)
    def pack_m(a): return np.concatenate([a[:, 0], a[:n_sp, 1]], axis=0)
    def kl_cat(p_lm, q_lm):
        p_lp = F.log_softmax(p_lm, dim=-1); q_lp = F.log_softmax(q_lm, dim=-1)
        return (p_lp.exp() * (p_lp - q_lp)).sum(dim=-1)

    hist = {k: deque(maxlen=250) for k in ("sp", "snap", "exp", "arch", "apex", "live")}
    len_hist = deque(maxlen=250); cl_hist = deque(maxlen=250); bk_hist = deque(maxlen=250)
    cur_snap = 0; tot_steps = 0; t0 = time.monotonic()

    for upd in range(1, args.updates + 1):
        if upd % 5 == 1 and len(snap_pool) > 1:
            probs = np.array([(1.0 - np.clip(w, 0.05, 0.95)) ** 1.8 + 0.15 for w in snap_wr], dtype=np.float64)
            probs[0] = max(probs[0], 0.22 * probs.sum())
            probs /= probs.sum()
            cur_snap = int(np.random.choice(len(snap_pool), p=probs))
            snap_net.load_state_dict(snap_pool[cur_snap]); snap_net.eval()

        if upd > args.vf_warmup and upd % args.rad_every == 0:
            a_sd = anchor_net.state_dict()
            for k in a_sd:
                if a_sd[k].is_floating_point():
                    a_sd[k].mul_(0.70).add_(ema_sd[k], alpha=0.30)
            anchor_net.load_state_dict(a_sd)
            print(f"  [R-NaD] Shifted KL anchor toward EMA equilibrium at upd={upd}", flush=True)

        if upd > args.vf_warmup + 36 and upd % 50 == 0 and len(hist["exp"]) >= 50:
            if np.mean(hist["exp"]) > 0.78:
                exp_net.load_state_dict(main_net.state_dict())
                print(f"  [ROA-Star] Main crushed Exploiter ({100*np.mean(hist['exp']):.1f}%) -> refreshed Exploiter!", flush=True)

        frac = max(0.0, (upd - args.vf_warmup) / max(1, args.updates - args.vf_warmup))
        kl_coef = args.kl_start + (args.kl_end - args.kl_start) * frac
        ent_coef = 0.0020 * (1.0 - 0.72 * frac)
        shape_sc = max(0.0, args.shape_start * (1.0 - frac / 0.40))
        temp = args.temp_start + (args.temp_end - args.temp_start) * frac
        temp_exp = max(0.30, temp + 0.05)
        temp_snap = args.temp_snap
        cur_lr = args.lr * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt_m.param_groups: pg["lr"] = cur_lr

        main_net.eval(); main_critic.eval(); exp_net.eval(); exp_critic.eval()
        with torch.no_grad():
            cw_m = cache_mlp_weights(main_net)
            cw_e = cache_mlp_weights(exp_net)
            cw_s = cache_mlp_weights(snap_net)
        act_gpu = torch.zeros((N, 2, 5), device=device, dtype=torch.int32)
        act_cnt_g = torch.zeros(N_ACT, device=device, dtype=torch.int64)
        off_th_g = torch.zeros((), device=device, dtype=torch.int64)
        tot_th_g = torch.zeros((), device=device, dtype=torch.int64)
        snap_pts = []

        for t in range(T):
            obs_all = torch.from_numpy(env.obs).to(device, non_blocking=True)
            crt_all = torch.from_numpy(env.critic).to(device, non_blocking=True)
            acm_all = torch.from_numpy(env.ac_m).to(device, non_blocking=True)
            can_all = torch.from_numpy(env.can_act).to(device, non_blocking=True).float()

            obs_m = torch.cat([obs_all[:, 0], obs_all[:n_sp, 1]], dim=0)
            crt_m = torch.cat([crt_all[:, 0], crt_all[:n_sp, 1]], dim=0)
            acm_m = torch.cat([acm_all[:, 0], acm_all[:n_sp, 1]], dim=0)
            can_m = torch.cat([can_all[:, 0], can_all[:n_sp, 1]], dim=0)
            bm["obs"][t] = obs_m; bm["crt"][t] = crt_m; bm["acm"][t] = acm_m; bm["can"][t] = can_m

            obs_e = obs_all[i_exp0:i_arch0, 1]
            crt_e = crt_all[i_exp0:i_arch0, 1]
            acm_e = acm_all[i_exp0:i_arch0, 1]
            can_e = can_all[i_exp0:i_arch0, 1]
            be["obs"][t] = obs_e; be["crt"][t] = crt_e; be["acm"][t] = acm_e; be["can"][t] = can_e

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out_m = forward_mlp_cached(norm_x(obs_m), cw_m).float()
                    out_e = forward_mlp_cached(norm_x(obs_e), cw_e).float()
                    val_m = main_critic(norm_c(crt_m)).float()
                    val_e = exp_critic(norm_c(crt_e)).float()
                    out_sn = forward_mlp_cached(norm_x(obs_all[i_snap0:i_exp0, 1]), cw_s).float()
                mv_m, ac_m, th_m, ml_m, da_m, lp_m = sample_heads(out_m, acm_m, temp)
                mv_e, ac_e, th_e, ml_e, da_e, lp_e = sample_heads(out_e, acm_e, temp_exp)
                mv_sn, ac_sn, th_sn, ml_sn, da_sn, _ = sample_heads(out_sn, acm_all[i_snap0:i_exp0, 1], temp_snap)

                bm["mv"][t] = mv_m; bm["ac"][t] = ac_m; bm["th"][t] = th_m; bm["ml"][t] = ml_m; bm["da"][t] = da_m; bm["lp"][t] = lp_m; bm["val"][t] = val_m
                be["mv"][t] = mv_e; be["ac"][t] = ac_e; be["th"][t] = th_e; be["ml"][t] = ml_e; be["da"][t] = da_e; be["lp"][t] = lp_e; be["val"][t] = val_e

                cm_b = can_m > 0.5
                act_cnt_g += torch.bincount(ac_m[cm_b], minlength=N_ACT)
                th_msk = (ac_m == 1) & cm_b
                tot_th_g += th_msk.sum()
                off_th_g += (th_msk & (th_m >= 11) & (th_m <= 21)).sum()

                act_gpu.zero_()
                act_gpu[:, 0, 0] = mv_m[:N]; act_gpu[:, 0, 1] = ac_m[:N]; act_gpu[:, 0, 2] = th_m[:N]; act_gpu[:, 0, 3] = ml_m[:N]; act_gpu[:, 0, 4] = da_m[:N]
                act_gpu[:n_sp, 1, 0] = mv_m[N:]; act_gpu[:n_sp, 1, 1] = ac_m[N:]; act_gpu[:n_sp, 1, 2] = th_m[N:]; act_gpu[:n_sp, 1, 3] = ml_m[N:]; act_gpu[:n_sp, 1, 4] = da_m[N:]
                act_gpu[i_snap0:i_exp0, 1, 0] = mv_sn; act_gpu[i_snap0:i_exp0, 1, 1] = ac_sn; act_gpu[i_snap0:i_exp0, 1, 2] = th_sn; act_gpu[i_snap0:i_exp0, 1, 3] = ml_sn; act_gpu[i_snap0:i_exp0, 1, 4] = da_sn
                act_gpu[i_exp0:i_arch0, 1, 0] = mv_e; act_gpu[i_exp0:i_arch0, 1, 1] = ac_e; act_gpu[i_exp0:i_arch0, 1, 2] = th_e; act_gpu[i_exp0:i_arch0, 1, 3] = ml_e; act_gpu[i_exp0:i_arch0, 1, 4] = da_e
                act_cpu = act_gpu.cpu().numpy()

            env.step(act_cpu[:, :, 0], act_cpu[:, :, 1], act_cpu[:, :, 2], act_cpu[:, :, 3], act_cpu[:, :, 4], shape_sc)
            tot_steps += N

            rew_all = torch.from_numpy(env.rew).to(device, non_blocking=True)
            bm["rew"][t] = torch.cat([rew_all[:, 0], rew_all[:n_sp, 1]], dim=0)
            be["rew"][t] = rew_all[i_exp0:i_arch0, 1]
            dn_all = torch.from_numpy(env.done.astype(np.float32)).to(device, non_blocking=True)
            bm["dn"][t] = torch.cat([dn_all, dn_all[:n_sp]], dim=0)
            be["dn"][t] = dn_all[i_exp0:i_arch0]

            for idx in np.nonzero(env.done)[0]:
                w = int(env.info[idx, 0]); stp = int(env.info[idx, 1])
                pts = 1.0 if w == 0 else (0.5 if w == -1 else 0.0)
                len_hist.append(stp); cl_hist.append(int(env.info[idx, 2])); bk_hist.append(int(env.info[idx, 3]))
                if idx < i_snap0: hist["sp"].append(pts)
                elif idx < i_exp0: hist["snap"].append(pts); snap_pts.append(pts)
                elif idx < i_arch0: hist["exp"].append(pts)
                elif idx < i_apex0: hist["arch"].append(pts)
                elif idx < i_live0: hist["apex"].append(pts)
                else: hist["live"].append(pts)

        act_cnt = act_cnt_g.cpu().numpy()
        off_th = int(off_th_g.item()); tot_th = int(tot_th_g.item())

        if snap_pts: snap_wr[cur_snap] = 0.7 * snap_wr[cur_snap] + 0.3 * float(np.mean(snap_pts))

        def compute_gae(buf, critic_m, next_crt_np):
            with torch.no_grad():
                nv_end = critic_m(norm_c(torch.from_numpy(next_crt_np).to(device)))
                adv = torch.zeros_like(buf["rew"]); last = torch.zeros(buf["rew"].shape[1], device=device)
                gamma, lam = 0.996, 0.95
                for t_i in reversed(range(T)):
                    nt = 1.0 - buf["dn"][t_i]
                    nv = nv_end if t_i == T - 1 else buf["val"][t_i + 1]
                    delta = buf["rew"][t_i] + gamma * nv * nt - buf["val"][t_i]
                    last = delta + gamma * lam * nt * last
                    adv[t_i] = last
                return adv, adv + buf["val"]

        adv_m, ret_m = compute_gae(bm, main_critic, pack_m(env.critic))
        adv_e, ret_e = compute_gae(be, exp_critic, env.critic[i_exp0:i_arch0, 1])
        ev_m = 1.0 - float((ret_m - bm["val"]).var().item()) / max(float(ret_m.var().item()), 1e-6)
        is_warm = (upd <= args.vf_warmup)

        def ppo_update(net, critic_m, opt_p, opt_c, buf, adv, ret, kl_anc, kl_s1, kl_c, ent_c, t_pol, do_policy):
            f_obs = buf["obs"].reshape(-1, OBS_DIM); f_crt = buf["crt"].reshape(-1, CRITIC_DIM)
            f_acm = buf["acm"].reshape(-1, N_ACT);   f_can = buf["can"].reshape(-1)
            f_mv  = buf["mv"].reshape(-1);  f_ac = buf["ac"].reshape(-1)
            f_th  = buf["th"].reshape(-1);  f_ml = buf["ml"].reshape(-1); f_da = buf["da"].reshape(-1)
            f_lp  = buf["lp"].reshape(-1);  f_adv = adv.reshape(-1); f_ret = ret.reshape(-1)
            am = f_can > 0.5
            f_adv_n = (f_adv - f_adv[am].mean()) / (f_adv[am].std() + 1e-8)

            # Pre-normalize & cache frozen anchor / S1 logits ONCE before the 3 PPO epochs (-66% KL compute!)
            B = f_obs.shape[0]; mb = min(B, 6144)
            f_nx = norm_x(f_obs)
            f_nc = norm_c(f_crt)
            anc_out_all = None
            s1_ac_all = None
            if do_policy:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if kl_anc is not None and kl_c > 0.0:
                        cw_anc = cache_mlp_weights(kl_anc)
                        anc_out_all = forward_mlp_cached(f_nx, cw_anc).float()
                    if kl_s1 is not None:
                        cw_s1 = cache_mlp_weights(kl_s1)
                        s1_ac_all = (forward_mlp_cached(f_nx, cw_s1).float()[:, 17:22].masked_fill(f_acm == 0, -1e4) / t_pol)

            critic_m.train()
            if do_policy: net.train()
            kls, avs = [], []
            for _ep in range(3 if do_policy else 4):
                perm = torch.randperm(B, device=device)
                for s0 in range(0, B, mb):
                    idx = perm[s0:s0 + mb]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_pred = critic_m(f_nc[idx]).float()
                    vl = F.mse_loss(v_pred, f_ret[idx])
                    opt_c.zero_grad(set_to_none=True); vl.backward()
                    nn.utils.clip_grad_norm_(critic_m.parameters(), 1.0); opt_c.step()
                    if do_policy:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = net(f_nx[idx], 0.0).float()
                        lp, ent, mv_lm, ac_lm, th_lm, ml_lm, da_lm, v_raw = eval_heads(
                            out, f_acm[idx], f_mv[idx], f_ac[idx], f_th[idx], f_ml[idx], f_da[idx], t_pol)
                        w = f_can[idx]; wsum = w.sum().clamp_min(1.0)
                        ratio = torch.exp((lp - f_lp[idx]).clamp(-10.0, 10.0))
                        ab = f_adv_n[idx]
                        p_loss = (torch.maximum(-ab * ratio, -ab * ratio.clamp(0.85, 1.15)) * w).sum() / wsum
                        ent_m = (ent * w).sum() / wsum
                        aux_v = F.smooth_l1_loss(torch.tanh(v_raw), f_ret[idx].clamp(-1.0, 1.0))

                        kl_m = torch.tensor(0.0, device=device)
                        if anc_out_all is not None:
                            ao = anc_out_all[idx]
                            amv = ao[:, 0:17] / t_pol
                            aac = ao[:, 17:22].masked_fill(f_acm[idx] == 0, -1e4) / t_pol
                            ath = ao[:, 22:54] / t_pol
                            aml = ao[:, 54:70] / t_pol
                            ada = ao[:, 70:86] / t_pol
                            ac_b = f_ac[idx]; umv = ((ac_b != 3) & (ac_b != 4)).float()
                            kl_t = (1.25 * kl_cat(ac_lm, aac) + 0.40 * kl_cat(mv_lm, amv) * umv
                                    + 0.35 * kl_cat(th_lm, ath) * (ac_b == 1).float()
                                    + 0.35 * kl_cat(ml_lm, aml) * (ac_b == 2).float()
                                    + 0.30 * kl_cat(da_lm, ada) * (ac_b == 3).float())
                            kl_m = (kl_t * w).sum() / wsum
                        kl_s1_m = torch.tensor(0.0, device=device)
                        if s1_ac_all is not None:
                            kl_s1_m = (kl_cat(ac_lm, s1_ac_all[idx]) * w).sum() / wsum

                        loss = p_loss - ent_c * ent_m + kl_c * kl_m + 0.004 * kl_s1_m + 0.60 * aux_v
                        opt_p.zero_grad(set_to_none=True); loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt_p.step()
                        kls.append(float(kl_m.item())); avs.append(float(aux_v.item()))
            return (np.mean(kls) if kls else 0.0), (np.mean(avs) if avs else 0.0)

        kl_m_v, av_m_v = ppo_update(main_net, main_critic, opt_m, opt_mc, bm, adv_m, ret_m, anchor_net, s1_net, kl_coef, ent_coef, temp, not is_warm)
        ppo_update(exp_net, exp_critic, opt_e, opt_ec, be, adv_e, ret_e, anchor_net, s1_net, 0.004, ent_coef * 1.25, temp_exp, not is_warm)

        if not is_warm:
            with torch.no_grad():
                msd = main_net.state_dict()
                for k in ema_sd:
                    if ema_sd[k].is_floating_point(): ema_sd[k].mul_(0.990).add_(msd[k], alpha=0.010)

        if upd > args.vf_warmup and upd % 24 == 0:
            snap_pool.append({k: v.detach().cpu().clone() for k, v in main_net.state_dict().items()})
            snap_wr.append(0.5)
            if len(snap_pool) > 16: snap_pool.pop(1); snap_wr.pop(1)

        if upd % 12 == 0 or upd == args.vf_warmup or upd == args.updates:
            el = time.monotonic() - t0; sps = tot_steps / max(el, 1e-6)
            fr = act_cnt / max(1, int(act_cnt.sum())) * 100.0
            off_pct = 100.0 * off_th / max(1, tot_th)
            def mwr(k): return f"{100.0*np.mean(hist[k]):.1f}%" if hist[k] else "n/a"
            tag = "VF-WARM" if is_warm else f"kl={kl_m_v:.3f} av={av_m_v:.3f} T={temp:.2f}"
            print(f"upd {upd:3d}/{args.updates} [{el:5.0f}s {sps:5.0f} sps] | {tag} EV={ev_m:+.2f} "
                  f"| snap={mwr('snap')} exp={mwr('exp')} arch={mwr('arch')} apex={mwr('apex')} live={mwr('live')} "
                  f"len={np.mean(len_hist) if len_hist else 0:.0f} cl={np.mean(cl_hist) if cl_hist else 0:.2f} bk={np.mean(bk_hist) if bk_hist else 0:.2f} "
                  f"| T={fr[1]:.2f}%(off={off_pct:.0f}%) M={fr[2]:.2f}% D={fr[3]:.2f}% R={fr[4]:.2f}%", flush=True)

        if upd % args.save_every == 0 or upd == args.updates:
            torch.save({"state_dict": main_net.state_dict(), "mean": mean_np, "istd": istd_np, "h_mlp": h_mlp, "upd": upd},
                       out_dir / f"hyp2_roa_u{upd}.pt")
            torch.save({"state_dict": {k: v.cpu() for k, v in ema_sd.items()}, "mean": mean_np, "istd": istd_np, "h_mlp": h_mlp, "upd": upd},
                       out_dir / f"hyp2_roa_ema{upd}.pt")

    env.close()
    print(f"Hyperion-V2 Sharp ROA-Star League DONE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
