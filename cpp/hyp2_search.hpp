#pragma once
// Hyperion-V2: 100% Rule-Free Conservative piKL-Hedge Simultaneous-Move Equilibrium Search.
// Lessons proved in Pioneer-2 & Pioneer-5:
//   - ALWAYS use isSynced=true on simulated leaves & synced opponent proposals (never stale tr.enHist!)
//   - NEVER freeze the opponent mid-rollout (opponent keeps moving smoothly -> zero hallucinated free snipes!)
//   - Use calibrated conservative KL anchor so piKL-Hedge amplifies real terminal/leaf advantages without over-triggering!

#include "hyp2_obs.hpp"
#include <array>
#include <cmath>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <time.h>
#endif

namespace hyp2 {

inline int64_t cpu_us_now() {
#ifdef _WIN32
    FILETIME ct, et, kt, ut;
    if (!GetThreadTimes(GetCurrentThread(), &ct, &et, &kt, &ut)) return 0;
    ULARGE_INTEGER k, u;
    k.LowPart = kt.dwLowDateTime; k.HighPart = kt.dwHighDateTime;
    u.LowPart = ut.dwLowDateTime; u.HighPart = ut.dwHighDateTime;
    return int64_t((k.QuadPart + u.QuadPart) / 10ULL);
#else
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0;
    return int64_t(ts.tv_sec) * 1000000LL + int64_t(ts.tv_nsec) / 1000LL;
#endif
}

struct SearchConfig {
    int enableSearch = 1;       // 0 = pure Hyp2RootNet, 1 = 1-ply piKL-Hedge
    int horizon = 8;            // exact dart::Game simultaneous rollout horizon (no opponent freeze!)
    int kMe = 8;                // root self candidates
    int kOpp = 5;               // root opponent candidates
    int piklIters = 24;
    double priorTemp = 1.0;
    double piklTau = 0.16;      // conservative KL anchor toward neural prior
    double piklEta = 0.55;
    double leafWeight = 0.85;
    int64_t budgetUs = 3800;    // hard single-core CPU cap well below 10,000 us
    double mixTemp = 0.0;       // 0 = argmax of piKL Nash; >0 = seeded mixed equilibrium sampling (anti-exploiter!)
    double moveTemp = 0.0;      // 0 = pure argmax MOVE; >0 = mild softmax Nash-mix on MOVE only (defeats deterministic lead-search!)
};

struct CandAct { Action act{}; int mvIdx = 0, acIdx = 0; double logPrior = 0.0; };

inline void softmax_masked(const float* logits, const uint8_t* mask, int n, double temp, double* probs, double* logp) {
    double mx = -1e30;
    for (int i = 0; i < n; ++i) { if (mask && !mask[i]) continue; double v = double(logits[i]) / temp; if (v > mx) mx = v; }
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        if (mask && !mask[i]) { probs[i] = 0.0; logp[i] = -30.0; continue; }
        probs[i] = std::exp(double(logits[i]) / temp - mx); s += probs[i];
    }
    double lsum = std::log(std::max(1e-30, s));
    for (int i = 0; i < n; ++i) {
        if (mask && !mask[i]) continue;
        probs[i] /= std::max(1e-30, s); logp[i] = (double(logits[i]) / temp - mx) - lsum;
    }
}

inline int argmax_masked(const float* logits, const uint8_t* mask, int n) {
    int best = 0; float bv = -1e30f;
    for (int i = 0; i < n; ++i) { if (mask && !mask[i]) continue; if (logits[i] > bv) { bv = logits[i]; best = i; } }
    return best;
}

inline int proposeCandidates(const MapGeom& mg, const FrameCtx& ctx, const float out[OUT_DIM],
                             int maxK, double priorTemp, CandAct* cands) {
    double pmv[N_MOVE], lmv[N_MOVE], pac[N_ACT], lac[N_ACT], pth[N_THROW360], lth[N_THROW360], pml[N_MELEE360], lml[N_MELEE360], pda[N_DASH360], lda[N_DASH360];
    const double T = std::max(0.5, priorTemp);
    softmax_masked(out + 0,  ctx.mvMask, N_MOVE,     T, pmv, lmv);
    softmax_masked(out + 17, ctx.acMask, N_ACT,      T, pac, lac);
    softmax_masked(out + 22, nullptr,    N_THROW360, T, pth, lth);
    softmax_masked(out + 54, nullptr,    N_MELEE360, T, pml, lml);
    softmax_masked(out + 70, ctx.daMask, N_DASH360,  T, pda, lda);

    int topMv[3] = {0, -1, -1};
    topMv[0] = argmax_masked(out + 0, ctx.mvMask, N_MOVE);
    for (int r = 1; r < 3; ++r) {
        int bm = -1; float bv = -1e30f;
        for (int m = 0; m < N_MOVE; ++m) {
            if (!ctx.mvMask[m]) continue;
            bool close = false;
            for (int u = 0; u < r; ++u) {
                if (topMv[u] == m) close = true;
                else if (m > 0 && topMv[u] > 0) {
                    int diff = std::abs((m - 1) - (topMv[u] - 1));
                    if (std::min(diff, 16 - diff) < 2) close = true;
                }
            }
            if (!close && out[m] > bv) { bv = out[m]; bm = m; }
        }
        topMv[r] = bm;
    }

    int nc = 0;
    auto push = [&](int mv, int ac, int th, int ml, int da, double lp) {
        if (nc >= maxK || !ctx.acMask[ac]) return;
        Action a = decodeAction(mg, ctx, mv, ac, th, ml, da);
        for (int i = 0; i < nc; ++i) {
            if (cands[i].act.act == a.act &&
                std::abs(cands[i].act.mx - a.mx) <= 80 && std::abs(cands[i].act.my - a.my) <= 80 &&
                std::abs(cands[i].act.ax - a.ax) <= 80 && std::abs(cands[i].act.ay - a.ay) <= 80) return;
        }
        cands[nc++] = {a, mv, ac, lp};
    };

    const int nMvKeep = (maxK >= 7) ? 3 : 2;
    for (int r = 0; r < nMvKeep && topMv[r] >= 0; ++r) push(topMv[r], A_NONE, 0, 0, 0, lac[A_NONE] + lmv[topMv[r]]);
    if (ctx.acMask[A_THROW]) {
        int th1 = argmax_masked(out + 22, nullptr, N_THROW360);
        push(topMv[0], A_THROW, th1, 0, 0, lac[A_THROW] + lth[th1]);
        if (maxK >= 7) {
            int th2 = -1; float bv = -1e30f;
            for (int i = 0; i < N_THROW360; ++i) {
                if (std::min(std::abs(i - th1), N_THROW360 - std::abs(i - th1)) >= 4 && out[22 + i] > bv) { bv = out[22 + i]; th2 = i; }
            }
            if (th2 >= 0) push(topMv[0], A_THROW, th2, 0, 0, lac[A_THROW] + lth[th2]);
        }
    }
    if (ctx.acMask[A_MELEE]) {
        int ml1 = argmax_masked(out + 54, nullptr, N_MELEE360);
        push(topMv[0], A_MELEE, 0, ml1, 0, lac[A_MELEE] + lml[ml1]);
    }
    if (ctx.acMask[A_DASH]) {
        int da1 = argmax_masked(out + 70, ctx.daMask, N_DASH360);
        push(topMv[0], A_DASH, 0, 0, da1, lac[A_DASH] + lda[da1]);
    }
    if (ctx.acMask[A_RECALL]) push(0, A_RECALL, 0, 0, 0, lac[A_RECALL]);
    if (nc == 0) push(topMv[0], A_NONE, 0, 0, 0, 0.0);
    return nc;
}

inline void solve_pikl_hedge(const double* U, int nMe, int nOpp,
                             const double* logP0, const double* logQ0,
                             int iters, double tau, double eta,
                             double* pOut, double* qOut) {
    double lp[12]{}, lq[12]{}, p[12]{}, q[12]{}, avgP[12]{}, avgQ[12]{};
    auto normExp = [](const double* lg, int n, double* pr) {
        double mx = lg[0]; for (int i = 1; i < n; ++i) if (lg[i] > mx) mx = lg[i];
        double s = 0.0; for (int i = 0; i < n; ++i) { pr[i] = std::exp(lg[i] - mx); s += pr[i]; }
        for (int i = 0; i < n; ++i) pr[i] /= std::max(1e-30, s);
    };
    for (int i = 0; i < nMe; ++i) lp[i] = logP0[i];
    for (int j = 0; j < nOpp; ++j) lq[j] = logQ0[j];
    normExp(lp, nMe, p); normExp(lq, nOpp, q);
    const double wKeep = 1.0 / (1.0 + eta * tau), wPrior = (eta * tau) * wKeep, wGrad = eta * wKeep;
    for (int it = 0; it < iters; ++it) {
        double evMe[12]{}, evOpp[12]{};
        for (int i = 0; i < nMe; ++i) { double s = 0.0; for (int j = 0; j < nOpp; ++j) s += U[i * nOpp + j] * q[j]; evMe[i] = s; }
        for (int j = 0; j < nOpp; ++j) { double s = 0.0; for (int i = 0; i < nMe; ++i) s -= U[i * nOpp + j] * p[i]; evOpp[j] = s; }
        for (int i = 0; i < nMe; ++i) lp[i] = wKeep * lp[i] + wPrior * logP0[i] + wGrad * evMe[i];
        for (int j = 0; j < nOpp; ++j) lq[j] = wKeep * lq[j] + wPrior * logQ0[j] + wGrad * evOpp[j];
        normExp(lp, nMe, p); normExp(lq, nOpp, q);
        const double wt = double(it + 1);
        for (int i = 0; i < nMe; ++i) avgP[i] += wt * p[i];
        for (int j = 0; j < nOpp; ++j) avgQ[j] += wt * q[j];
    }
    double sp = 0.0, sq = 0.0;
    for (int i = 0; i < nMe; ++i) sp += avgP[i];
    for (int j = 0; j < nOpp; ++j) sq += avgQ[j];
    for (int i = 0; i < nMe; ++i) pOut[i] = avgP[i] / std::max(1e-30, sp);
    for (int j = 0; j < nOpp; ++j) qOut[j] = avgQ[j] / std::max(1e-30, sq);
}

inline Game buildSyncedBeliefGame(const GameInfo& gi, const Obs& o, const MapGeom& mg,
                                  const Tracker& tr, int seat, int opp, int lag, int particle) {
    Game g(gi, o);
    if (lag <= 0) return g;
    const Player& meCur = o.me(); const Dart& myDCur = o.d[seat];
    g.t = std::max<i64>(0, o.t - lag);
    g.p[seat].unknown = 1;
    if (!o.p[opp].vis) { g.p[opp] = tr.lastEn; g.p[opp].alive = 1; g.p[opp].unknown = 0; }
    Action a[MAXP]{};
    const V2 enV{double(g.p[opp].vx), double(g.p[opp].vy)};
    const V2 toHome = (mg.home - V2{double(g.p[opp].x), double(g.p[opp].y)}).unit();
    for (int s = 0; s < lag; ++s) {
        if (g.p[opp].st == S_RECALL) { a[opp].act = A_RECALL; a[opp].mx = a[opp].my = 0; }
        else {
            a[opp].act = A_NONE;
            V2 d = (particle == 0) ? (enV.len() > 25.0 ? enV.unit() : V2{0, 0}) : toHome;
            a[opp].mx = iround(d.x * 1000.0); a[opp].my = iround(d.y * 1000.0);
        }
        g.step(a);
    }
    g.t = o.t; g.p[seat] = meCur; g.p[seat].unknown = 0; g.d[seat] = myDCur; g.over = false; g.winner = -1;
    if (int(o.t) <= tr.infEnBlockUntil && g.p[opp].st == S_FREE) {
        g.p[opp].st = S_SLASHED; g.p[opp].timer = tr.infEnBlockUntil - int(o.t) + 1;
    }
    return g;
}

template <typename NetEngine>
struct Hyp2Agent {
    SearchConfig cfg;
    MapGeom mg;
    Tracker trMe, trOpp;
    int seat = 0, opp = 1;
    bool inited = false;
    uint64_t rngState = 0x9E3779B97F4A7C15ULL;

    void init(const GameInfo& gi) {
        mg.init(gi.M(), gi.cfg);
        seat = gi.seat; opp = 1 - seat;
        trMe.reset(gi, opp); trOpp.reset(gi, seat);
        auto& eng = NetEngine::engine(); (void)eng;
        rngState = uint64_t(gi.M().nx * 131 + gi.M().ny) * 0xBF58476D1CE4E5B9ULL + uint64_t(seat + 1) * 0x9E3779B97F4A7C15ULL;
        inited = true;
    }

    Action decide(const Obs& o) {
        const int64_t t0 = cpu_us_now();
        if (!inited || o.t == 0) init(info());

        const int now = int(o.t), lag = std::min(now, int(mg.cf.delay));
        const Player& me = o.me(); const Dart& myD = o.d[seat];
        const Player& enRaw = o.p[opp]; const Dart& enD = o.d[opp];
        trMe.update(mg, now, me, myD, enRaw, enD, lag);

        float obsMe[OBS_DIM], outMe[OUT_DIM]{};
        FrameCtx ctxMe{};
        extractObs(mg, trMe, me, myD, enRaw, enD, now, obsMe, ctxMe, false);
        auto& eng = NetEngine::engine();
        eng.evalRoot(obsMe, outMe);

        auto pureAction = [&]() -> Action {
            int mv = argmax_masked(outMe + 0,  ctxMe.mvMask, N_MOVE);
            if (cfg.moveTemp > 0.01 && ctxMe.canMove) {
                double pm[N_MOVE], lm[N_MOVE];
                softmax_masked(outMe + 0, ctxMe.mvMask, N_MOVE, cfg.moveTemp, pm, lm);
                // Only mix when the neural policy itself is uncertain (top-1 prob < 0.80) -> zero degradation on clear dodges!
                if (pm[mv] < 0.80) {
                    rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27;
                    double u = double((rngState * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / double(1ULL << 53));
                    double acc = 0.0;
                    for (int k = 0; k < N_MOVE; ++k) { acc += pm[k]; if (u <= acc) { mv = k; break; } }
                }
            }
            int ac = argmax_masked(outMe + 17, ctxMe.acMask, N_ACT);
            int th = argmax_masked(outMe + 22, nullptr,      N_THROW360);
            int ml = argmax_masked(outMe + 54, nullptr,      N_MELEE360);
            int da = argmax_masked(outMe + 70, ctxMe.daMask, N_DASH360);
            return decodeAction(mg, ctxMe, mv, ac, th, ml, da);
        };

        if (cfg.enableSearch == 0 || !ctxMe.canAct || (cpu_us_now() - t0) > cfg.budgetUs - 700) {
            return pureAction();
        }

        CandAct meCands[12]{};
        int nMe = proposeCandidates(mg, ctxMe, outMe, std::min(10, cfg.kMe), cfg.priorTemp, meCands);
        if (nMe <= 1) return meCands[0].act;

        Game gP0 = buildSyncedBeliefGame(info(), o, mg, trMe, seat, opp, lag, 0);
        Game gP1 = (lag > 0) ? buildSyncedBeliefGame(info(), o, mg, trMe, seat, opp, lag, 1) : gP0;
        const int nPart = (lag > 0) ? 2 : 1;

        Player oppP = gP0.p[opp]; oppP.vis = 1; Dart oppD = gP0.d[opp];
        Player meAsEn = me; meAsEn.vis = 1;
        trOpp.update(mg, now, oppP, oppD, meAsEn, myD, 0);
        float obsOpp[OBS_DIM], outOpp[OUT_DIM]{}; FrameCtx ctxOpp{};
        extractObs(mg, trOpp, oppP, oppD, meAsEn, myD, now, obsOpp, ctxOpp, true);
        eng.evalRoot(obsOpp, outOpp);
        CandAct oppCands[8]{};
        int nOpp = proposeCandidates(mg, ctxOpp, outOpp, std::min(6, cfg.kOpp), cfg.priorTemp, oppCands);

        double U[12 * 8]{};
        const int H = cfg.horizon;
        bool timedOut = false;
        for (int i = 0; i < nMe; ++i) {
            if ((cpu_us_now() - t0) > cfg.budgetUs) { timedOut = true; break; }
            for (int j = 0; j < nOpp; ++j) {
                if ((cpu_us_now() - t0) > cfg.budgetUs) { timedOut = true; break; }
                double valSum = 0.0;
                for (int pi = 0; pi < nPart; ++pi) {
                    Game sim = (pi == 0) ? gP0 : gP1;
                    Action a[MAXP]{}; double termVal = 0.0; bool ended = false;
                    for (int s = 0; s < H; ++s) {
                        if (s == 0) { a[seat] = meCands[i].act; a[opp] = oppCands[j].act; }
                        else {
                            a[seat] = meCands[i].act; if (a[seat].act != A_RECALL || sim.p[seat].st != S_RECALL) a[seat].act = A_NONE;
                            a[opp]  = oppCands[j].act; if (a[opp].act  != A_RECALL || sim.p[opp].st  != S_RECALL) a[opp].act  = A_NONE;
                        }
                        sim.step(a);
                        if (sim.over || !sim.p[seat].alive || !sim.p[opp].alive) {
                            const double disc = std::pow(0.992, double(s));
                            if (sim.p[seat].alive && !sim.p[opp].alive) termVal = +1.0 * disc;
                            else if (!sim.p[seat].alive && sim.p[opp].alive) termVal = -1.0 * disc;
                            else termVal = 0.0;
                            ended = true; break;
                        }
                    }
                    if (!ended) {
                        float obsLeaf[OBS_DIM]; FrameCtx dCtx{};
                        Player lm = sim.p[seat]; lm.vis = 1; Player le = sim.p[opp]; le.vis = 1;
                        extractObs(mg, trMe, lm, sim.d[seat], le, sim.d[opp], int(sim.t), obsLeaf, dCtx, true);
                        termVal = cfg.leafWeight * double(eng.evalLeafV(obsLeaf));
                    }
                    valSum += termVal;
                }
                U[i * nOpp + j] = valSum / double(nPart);
            }
            if (timedOut) break;
        }
        if (timedOut) return pureAction();

        double logP0[12]{}, logQ0[8]{}, pNash[12]{}, qNash[8]{};
        for (int i = 0; i < nMe; ++i) logP0[i] = meCands[i].logPrior;
        for (int j = 0; j < nOpp; ++j) logQ0[j] = oppCands[j].logPrior;
        solve_pikl_hedge(U, nMe, nOpp, logP0, logQ0, cfg.piklIters, cfg.piklTau, cfg.piklEta, pNash, qNash);

        int chosen = 0;
        if (cfg.mixTemp > 0.0) {
            rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27;
            double u = double((rngState * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / double(1ULL << 53));
            double acc = 0.0;
            for (int i = 0; i < nMe; ++i) { acc += pNash[i]; if (u <= acc) { chosen = i; break; } }
        } else {
            double bp = -1.0;
            for (int i = 0; i < nMe; ++i) if (pNash[i] > bp) { bp = pNash[i]; chosen = i; }
        }
        return meCands[chosen].act;
    }
};

}  // namespace hyp2
