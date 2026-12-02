#!/usr/bin/env python3
"""Hyperion-V2 Lossless INT8 19-bit UTF-8 Exporter + Runtime AVX2/Scalar C++17 Engine (D_IN=256, D_OUT=96)."""
from __future__ import annotations

import pathlib, sys
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hyp2_net import OBS_DIM, OUT_DIM, INV_OUTS, PAIR_OUTS, Hyp2RootNet, Hyp2LeafVNet


def encode_utf8_19(raw: bytes) -> str:
    out, buf, bits = [], 0, 0
    for b in raw:
        buf |= (b << bits); bits += 8
        while bits >= 19:
            out.append(chr(0x10000 + (buf & 0x7FFFF)))
            buf >>= 19; bits -= 19
    if bits > 0:
        out.append(chr(0x10000 + (buf & 0x7FFFF)))
    return "".join(out)


def quant_row_i8(W: np.ndarray) -> tuple[bytes, bytes]:
    W = np.ascontiguousarray(W, dtype=np.float32)
    mx = np.maximum(np.max(np.abs(W), axis=1), 1e-8)
    sc = (mx / 127.0).astype(np.float32)
    q = np.clip(np.rint(W / sc[:, None]), -127, 127).astype(np.int8)
    return q.tobytes(), sc.astype(np.float16).tobytes()


def pack_f16(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float16).tobytes()


def serialize_hyp2(root_ckpt: pathlib.Path, leaf_ckpt: pathlib.Path | None = None) -> tuple[bytes, dict]:
    ck = torch.load(root_ckpt, map_location="cpu", weights_only=False)
    h_mlp = int(ck["h_mlp"])
    mean_np = ck["mean"].astype(np.float32)
    istd_np = ck["istd"].astype(np.float32)

    net = Hyp2RootNet(h_mlp=h_mlp).eval()
    net.load_state_dict(ck["state_dict"])

    buf = bytearray()
    buf += pack_f16(mean_np)
    buf += pack_f16(istd_np)

    def add_mat(t: torch.Tensor):
        qb, sb = quant_row_i8(t.detach().cpu().numpy())
        buf.extend(sb); buf.extend(qb)

    def add_vec(t: torch.Tensor):
        buf.extend(pack_f16(t.detach().cpu().numpy()))

    for fc, ln in ((net.fc1, net.ln1), (net.fc2, net.ln2), (net.fc3, net.ln3)):
        add_mat(fc.w_h); add_vec(fc.b_h); add_vec(ln.g_h); add_vec(ln.bt_h)
    add_mat(net.head.wh_inv); add_vec(net.head.bh_inv)
    add_mat(net.head.wh_pair); add_vec(net.head.bh_pair)
    add_mat(net.head.ws_inv); add_mat(net.head.ws_pair)

    has_leaf, h_leaf = 0, 0
    if leaf_ckpt is not None and leaf_ckpt.is_file():
        lck = torch.load(leaf_ckpt, map_location="cpu", weights_only=False)
        h_leaf = int(lck.get("h", 192))
        lv = Hyp2LeafVNet(h_leaf).eval()
        lv.load_state_dict(lck["state_dict"])
        has_leaf = 1
        add_mat(lv.fc1.w_h); add_vec(lv.fc1.b_h); add_vec(lv.ln1.g_h); add_vec(lv.ln1.bt_h)
        add_mat(lv.fc2.w_h); add_vec(lv.fc2.b_h); add_vec(lv.ln2.g_h); add_vec(lv.ln2.bt_h)
        add_mat(lv.wv_h); add_vec(lv.bv); add_mat(lv.ws_v)

    return bytes(buf), {"h_mlp": h_mlp, "has_leaf": has_leaf, "h_leaf": h_leaf, "raw_bytes": len(buf)}


def export_hyp2_weights_hpp(root_ckpt: pathlib.Path, out_hpp: pathlib.Path, leaf_ckpt: pathlib.Path | None = None) -> dict:
    raw, meta = serialize_hyp2(root_ckpt, leaf_ckpt)
    s_u19 = encode_utf8_19(raw)
    inv_str = ", ".join(str(x) for x in INV_OUTS)
    pa_str  = ", ".join(str(a) for a, _ in PAIR_OUTS)
    pb_str  = ", ".join(str(b) for _, b in PAIR_OUTS)

    code = f'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hyp2net {{

constexpr int D_IN     = {OBS_DIM};
constexpr int D_OUT    = {OUT_DIM};
constexpr int H_MLP    = {meta["h_mlp"]};
constexpr int HAS_LEAF = {meta["has_leaf"]};
constexpr int H_LEAF   = {meta["h_leaf"]};
constexpr int N_INV    = {len(INV_OUTS)};
constexpr int N_PAIR   = {len(PAIR_OUTS)};
constexpr size_t RAW_BYTES = {len(raw)};

static constexpr int INV_OUTS[N_INV] = {{{inv_str}}};
static constexpr int PAIR_A[N_PAIR]  = {{{pa_str}}};
static constexpr int PAIR_B[N_PAIR]  = {{{pb_str}}};

static const char PAYLOAD_U19[] = R"WSP({s_u19})WSP";

inline float f16_to_f32(uint16_t h) {{
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out = 0;
    if (e == 0) {{
        if (m == 0) out = s;
        else {{
            e = 127 - 14;
            while ((m & 0x400u) == 0) {{ m <<= 1; --e; }}
            m &= 0x3FFu;
            out = s | (e << 23) | (m << 13);
        }}
    }} else if (e == 31) {{
        out = s | 0x7F800000u | (m << 13);
    }} else {{
        out = s | ((e + 112u) << 23) | (m << 13);
    }}
    float f; std::memcpy(&f, &out, 4); return f;
}}

inline std::vector<uint8_t> decode_u19() {{
    std::vector<uint8_t> raw; raw.reserve(RAW_BYTES + 16);
    const unsigned char* p = reinterpret_cast<const unsigned char*>(PAYLOAD_U19);
    const size_t nbytes = sizeof(PAYLOAD_U19) - 1;
    uint64_t buf = 0; int bits = 0;
    for (size_t i = 0; i + 3 < nbytes; i += 4) {{
        uint32_t cp = ((uint32_t(p[i] & 0x07u) << 18) | (uint32_t(p[i + 1] & 0x3Fu) << 12) |
                       (uint32_t(p[i + 2] & 0x3Fu) << 6) | uint32_t(p[i + 3] & 0x3Fu));
        buf |= (uint64_t(cp - 0x10000u) << bits);
        bits += 19;
        while (bits >= 8 && raw.size() < RAW_BYTES) {{
            raw.push_back(uint8_t(buf & 0xFFu)); buf >>= 8; bits -= 8;
        }}
    }}
    return raw;
}}

struct QMat {{
    int M = 0, K = 0;
    std::vector<int8_t> w;
    std::vector<float> sc;
}};

inline void matvec_scalar(const QMat& q, const float* x, const float* bias, float* y, bool add) {{
    for (int i = 0; i < q.M; ++i) {{
        const int8_t* wi = q.w.data() + size_t(i) * q.K;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0; int j = 0;
        for (; j + 3 < q.K; j += 4) {{
            a0 += float(wi[j]) * x[j]; a1 += float(wi[j+1]) * x[j+1];
            a2 += float(wi[j+2]) * x[j+2]; a3 += float(wi[j+3]) * x[j+3];
        }}
        float acc = (a0 + a1) + (a2 + a3);
        for (; j < q.K; ++j) acc += float(wi[j]) * x[j];
        float v = acc * q.sc[size_t(i)] + (bias ? bias[i] : 0.0f);
        if (add) y[i] += v; else y[i] = v;
    }}
}}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
inline void matvec_avx2_f32(const QMat& q, const float* x, const float* bias, float* y, bool add) {{
    for (int i = 0; i < q.M; ++i) {{
        const int8_t* wi = q.w.data() + size_t(i) * q.K;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 15 < q.K; j += 16) {{
            __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wi + j));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16, 8)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + j), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + j + 8), acc1);
        }}
        __m256 s = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
        __m128 h = _mm_add_ps(lo, hi);
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        float acc = _mm_cvtss_f32(h);
        for (; j < q.K; ++j) acc += float(wi[j]) * x[j];
        float v = acc * q.sc[size_t(i)] + (bias ? bias[i] : 0.0f);
        if (add) y[i] += v; else y[i] = v;
    }}
}}
#endif

struct Engine {{
    bool ready = false, useAvx2 = false;
    float mean[D_IN]{{}}, istd[D_IN]{{}};
    QMat fc1, fc2, fc3, wh_out, ws_out;
    std::vector<float> b1, g1, bt1, b2, g2, bt2, b3, g3, bt3, bh_out;
    QMat l_fc1, l_fc2, l_wv, l_ws;
    std::vector<float> l_b1, l_g1, l_bt1, l_b2, l_g2, l_bt2;
    float l_bv = 0.0f;

    inline void mv(const QMat& q, const float* x, const float* b, float* y, bool add = false) const {{
#if defined(__x86_64__) || defined(_M_X64)
        if (useAvx2) {{ matvec_avx2_f32(q, x, b, y, add); return; }}
#endif
        matvec_scalar(q, x, b, y, add);
    }}

    void init() {{
        if (ready) return;
#if defined(__x86_64__) || defined(_M_X64)
        useAvx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
#endif
        int inPerm[D_IN]; float inSign[D_IN];
        for (int i = 0; i < D_IN; ++i) {{ inPerm[i] = i; inSign[i] = 1.0f; }}
        static constexpr int SGN_DIMS[] = {{5,7,9,11,13,15,50,52,59,61,71,73,85,87,95,98,101,104,107,109}};
        for (int idx : SGN_DIMS) inSign[idx] = -1.0f;
        for (int base = 112; base < 240; base += 16)
            for (int k = 0; k < 16; ++k) inPerm[base + k] = base + ((16 - k) % 16);

        std::vector<uint8_t> raw = decode_u19();
        size_t pos = 0;
        auto rdF16 = [&](float* dst, int n) {{
            for (int i = 0; i < n; ++i) {{
                uint16_t u; std::memcpy(&u, raw.data() + pos, 2); pos += 2;
                dst[i] = f16_to_f32(u);
            }}
        }};
        auto rdQMatRaw = [&](int M, int K, std::vector<int8_t>& w, std::vector<float>& sc) {{
            sc.resize(size_t(M)); rdF16(sc.data(), M);
            w.resize(size_t(M) * size_t(K));
            std::memcpy(w.data(), raw.data() + pos, size_t(M) * size_t(K));
            pos += size_t(M) * size_t(K);
        }};
        auto expandFromObs = [&](int M, int K, QMat& dst, std::vector<float>& bd) {{
            const int Mh = M / 2;
            std::vector<int8_t> wh; std::vector<float> sh;
            rdQMatRaw(Mh, K, wh, sh);
            std::vector<float> bh(static_cast<size_t>(Mh)); rdF16(bh.data(), Mh);
            dst.M = M; dst.K = K; dst.w.resize(size_t(M) * size_t(K)); dst.sc.resize(size_t(M)); bd.resize(size_t(M));
            for (int i = 0; i < Mh; ++i) {{
                dst.sc[2*i] = dst.sc[2*i+1] = sh[i]; bd[2*i] = bd[2*i+1] = bh[i];
                const int8_t* src = wh.data() + size_t(i) * K;
                std::memcpy(dst.w.data() + size_t(2*i) * K, src, size_t(K));
                int8_t* mir = dst.w.data() + size_t(2*i+1) * K;
                for (int j = 0; j < K; ++j) mir[j] = int8_t(int(src[inPerm[j]]) * (inSign[j] < 0.0f ? -1 : 1));
            }}
        }};
        auto expandFromHid = [&](int M, int K, QMat& dst, std::vector<float>& bd) {{
            const int Mh = M / 2;
            std::vector<int8_t> wh; std::vector<float> sh;
            rdQMatRaw(Mh, K, wh, sh);
            std::vector<float> bh(static_cast<size_t>(Mh)); rdF16(bh.data(), Mh);
            dst.M = M; dst.K = K; dst.w.resize(size_t(M) * size_t(K)); dst.sc.resize(size_t(M)); bd.resize(size_t(M));
            for (int i = 0; i < Mh; ++i) {{
                dst.sc[2*i] = dst.sc[2*i+1] = sh[i]; bd[2*i] = bd[2*i+1] = bh[i];
                const int8_t* src = wh.data() + size_t(i) * K;
                std::memcpy(dst.w.data() + size_t(2*i) * K, src, size_t(K));
                int8_t* mir = dst.w.data() + size_t(2*i+1) * K;
                for (int j = 0; j < K; j += 2) {{ mir[j] = src[j+1]; mir[j+1] = src[j]; }}
            }}
        }};
        auto expandLN = [&](int M, std::vector<float>& gd, std::vector<float>& btd) {{
            const int Mh = M / 2;
            std::vector<float> gh(static_cast<size_t>(Mh)), bth(static_cast<size_t>(Mh));
            rdF16(gh.data(), Mh); rdF16(bth.data(), Mh);
            gd.resize(size_t(M)); btd.resize(size_t(M));
            for (int i = 0; i < Mh; ++i) {{ gd[2*i]=gd[2*i+1]=gh[i]; btd[2*i]=btd[2*i+1]=bth[i]; }}
        }};

        rdF16(mean, D_IN); rdF16(istd, D_IN);
        expandFromObs(H_MLP, D_IN, fc1, b1); expandLN(H_MLP, g1, bt1);
        expandFromHid(H_MLP, H_MLP, fc2, b2); expandLN(H_MLP, g2, bt2);
        expandFromHid(H_MLP, H_MLP, fc3, b3); expandLN(H_MLP, g3, bt3);

        std::vector<int8_t> whi, whp, wsi, wsp; std::vector<float> shi, shp, ssi, ssp;
        std::vector<float> bhi(N_INV), bhp(N_PAIR);
        rdQMatRaw(N_INV, H_MLP / 2, whi, shi); rdF16(bhi.data(), N_INV);
        rdQMatRaw(N_PAIR, H_MLP, whp, shp); rdF16(bhp.data(), N_PAIR);
        rdQMatRaw(N_INV, D_IN, wsi, ssi); rdQMatRaw(N_PAIR, D_IN, wsp, ssp);

        wh_out.M = D_OUT; wh_out.K = H_MLP; wh_out.w.assign(size_t(D_OUT)*H_MLP, 0); wh_out.sc.assign(D_OUT, 1.0f);
        ws_out.M = D_OUT; ws_out.K = D_IN;  ws_out.w.assign(size_t(D_OUT)*D_IN, 0);  ws_out.sc.assign(D_OUT, 1.0f);
        bh_out.assign(D_OUT, 0.0f);
        for (int i = 0; i < N_INV; ++i) {{
            int o = INV_OUTS[i]; bh_out[o] = bhi[i]; wh_out.sc[o] = shi[i];
            for (int j = 0; j < H_MLP / 2; ++j) {{
                int8_t v = whi[size_t(i)*(H_MLP/2) + j];
                wh_out.w[size_t(o)*H_MLP + 2*j] = v; wh_out.w[size_t(o)*H_MLP + 2*j + 1] = v;
            }}
            float maxAbs = 1e-8f, tmp[D_IN];
            for (int j = 0; j < D_IN; ++j) {{
                float v0 = float(wsi[size_t(i)*D_IN + j]) * ssi[i];
                float v1 = float(wsi[size_t(i)*D_IN + inPerm[j]]) * ssi[i] * inSign[j];
                tmp[j] = 0.5f * (v0 + v1); maxAbs = std::max(maxAbs, std::fabs(tmp[j]));
            }}
            ws_out.sc[o] = maxAbs / 127.0f; float inv = 127.0f / maxAbs;
            for (int j = 0; j < D_IN; ++j) ws_out.w[size_t(o)*D_IN + j] = int8_t(std::lrintf(tmp[j] * inv));
        }}
        for (int i = 0; i < N_PAIR; ++i) {{
            int oa = PAIR_A[i], ob = PAIR_B[i];
            bh_out[oa] = bh_out[ob] = bhp[i]; wh_out.sc[oa] = wh_out.sc[ob] = shp[i];
            const int8_t* sp = whp.data() + size_t(i) * H_MLP;
            std::memcpy(wh_out.w.data() + size_t(oa)*H_MLP, sp, H_MLP);
            for (int j = 0; j < H_MLP; j += 2) {{
                wh_out.w[size_t(ob)*H_MLP + j] = sp[j+1]; wh_out.w[size_t(ob)*H_MLP + j+1] = sp[j];
            }}
            ws_out.sc[oa] = ws_out.sc[ob] = ssp[i];
            const int8_t* sq = wsp.data() + size_t(i) * D_IN;
            std::memcpy(ws_out.w.data() + size_t(oa)*D_IN, sq, D_IN);
            for (int j = 0; j < D_IN; ++j) ws_out.w[size_t(ob)*D_IN + j] = int8_t(int(sq[inPerm[j]]) * (inSign[j] < 0.0f ? -1 : 1));
        }}

        if (HAS_LEAF) {{
            expandFromObs(H_LEAF, D_IN, l_fc1, l_b1); expandLN(H_LEAF, l_g1, l_bt1);
            expandFromHid(H_LEAF, H_LEAF, l_fc2, l_b2); expandLN(H_LEAF, l_g2, l_bt2);
            std::vector<int8_t> wvh, wsv; std::vector<float> svh, ssv;
            rdQMatRaw(1, H_LEAF / 2, wvh, svh); rdF16(&l_bv, 1); rdQMatRaw(1, D_IN, wsv, ssv);
            l_wv.M = 1; l_wv.K = H_LEAF; l_wv.w.resize(H_LEAF); l_wv.sc = svh;
            for (int j = 0; j < H_LEAF / 2; ++j) l_wv.w[2*j] = l_wv.w[2*j+1] = wvh[j];
            l_ws.M = 1; l_ws.K = D_IN; l_ws.w.resize(D_IN); l_ws.sc.resize(1);
            float maxAbs = 1e-8f, tmp[D_IN];
            for (int j = 0; j < D_IN; ++j) {{
                float v0 = float(wsv[j]) * ssv[0];
                float v1 = float(wsv[inPerm[j]]) * ssv[0] * inSign[j];
                tmp[j] = 0.5f * (v0 + v1); maxAbs = std::max(maxAbs, std::fabs(tmp[j]));
            }}
            l_ws.sc[0] = maxAbs / 127.0f; float inv = 127.0f / maxAbs;
            for (int j = 0; j < D_IN; ++j) l_ws.w[j] = int8_t(std::lrintf(tmp[j] * inv));
        }}
        ready = true;
    }}

    static inline void layernorm(float* x, const float* g, const float* bt, int n) {{
        float m = 0.0f; for (int i = 0; i < n; ++i) m += x[i]; m /= float(n);
        float v = 0.0f; for (int i = 0; i < n; ++i) {{ float d = x[i] - m; v += d * d; }}
        float inv = 1.0f / std::sqrt(v / float(n) + 1e-5f);
        for (int i = 0; i < n; ++i) x[i] = (x[i] - m) * inv * g[i] + bt[i];
    }}
    static inline float silu(float v) {{ return v / (1.0f + std::exp(-v)); }}

    void evalRoot(const float x_raw[D_IN], float out[D_OUT]) const {{
        float xn[D_IN];
        for (int i = 0; i < D_IN; ++i) xn[i] = (x_raw[i] - mean[i]) * istd[i];
        float h1[H_MLP], h2[H_MLP], h3[H_MLP];
        mv(fc1, xn, b1.data(), h1); layernorm(h1, g1.data(), bt1.data(), H_MLP);
        for (int i = 0; i < H_MLP; ++i) h1[i] = silu(h1[i]);
        mv(fc2, h1, b2.data(), h2); layernorm(h2, g2.data(), bt2.data(), H_MLP);
        for (int i = 0; i < H_MLP; ++i) h2[i] = silu(h2[i] + h1[i]);
        mv(fc3, h2, b3.data(), h3); layernorm(h3, g3.data(), bt3.data(), H_MLP);
        for (int i = 0; i < H_MLP; ++i) h3[i] = silu(h3[i] + h2[i]);
        mv(wh_out, h3, bh_out.data(), out, false);
        mv(ws_out, xn, nullptr, out, true);
    }}

    float evalLeafV(const float x_raw[D_IN]) const {{
        if (!HAS_LEAF) return 0.0f;
        float xn[D_IN];
        for (int i = 0; i < D_IN; ++i) xn[i] = (x_raw[i] - mean[i]) * istd[i];
        float h1[H_LEAF > 0 ? H_LEAF : 1], h2[H_LEAF > 0 ? H_LEAF : 1];
        mv(l_fc1, xn, l_b1.data(), h1); layernorm(h1, l_g1.data(), l_bt1.data(), H_LEAF);
        for (int i = 0; i < H_LEAF; ++i) h1[i] = h1[i] > 0.0f ? h1[i] : 0.0f;
        mv(l_fc2, h1, l_b2.data(), h2); layernorm(h2, l_g2.data(), l_bt2.data(), H_LEAF);
        for (int i = 0; i < H_LEAF; ++i) {{ float v = h2[i] + h1[i]; h2[i] = v > 0.0f ? v : 0.0f; }}
        float v = 0.0f;
        mv(l_wv, h2, &l_bv, &v, false);
        mv(l_ws, xn, nullptr, &v, true);
        return std::tanh(v);
    }}
}};

inline Engine& engine() {{ static Engine e; e.init(); return e; }}

}}  // namespace hyp2net
'''
    out_hpp.write_text(code, encoding="utf-8")
    meta["unicode_chars"] = len(code)
    meta["utf8_bytes"] = len(code.encode("utf-8"))
    return meta
