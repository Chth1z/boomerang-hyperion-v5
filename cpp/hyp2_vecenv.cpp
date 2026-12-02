// Hyperion-V2 Clean-Room Zero-Shield OpenMP AVX2 Vectorized Environment DLL (ROA-Star Sharp League!)
// Zero hardcoded shields/overrides on Main Agent: ONLY exact dart.hpp engine legality masks!
// 6 Pillars:
//   mode 0: Symmetric Self-Play (both seats driven by Main GPU Policy)
//   mode 1: Sharp (temp=0.25) PFSP Historical Snapshots
//   mode 2: LIVE Learned Best-Response Main Exploiter (ROA-Star / Wang ICML 2023)
//   mode 3: Upgraded 5-Style C++ Top-4 + Precision-Sniper Archetypes (using O(1) BFS + exact block_cos!)
//   mode 4: Our own 100% original +595 Valence-Apex v4
//   mode 5: Our own 100% original +557 live_incumbent / v19 / ZeroNet
// Also supports `henv_collect_leaf` mode for clean post-RL deterministic (col_start=240) LeafVNet dataset generation!

#ifdef _MSC_VER
#include <cstdint>
#include <intrin.h>
struct MsvcI128 {
    int64_t hi; uint64_t lo;
    MsvcI128(int64_t v = 0) : hi(v < 0 ? -1 : 0), lo(uint64_t(v)) {}
    MsvcI128 operator*(int64_t rhs) const {
        MsvcI128 out; out.lo = uint64_t(_mul128(int64_t(lo), rhs, &out.hi)); return out;
    }
    bool operator<=(const MsvcI128& o) const { return hi != o.hi ? hi < o.hi : lo <= o.lo; }
};
#define __int128 MsvcI128
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "hyp2_obs.hpp"
#ifdef HYP2_USE_LEGACY_SPARRERS
#include "apex_v4_sparrer.hpp"
#include "live10_sparrer.hpp"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define HYP2_API extern "C" __declspec(dllexport)
#else
#define HYP2_API extern "C"
#endif

using namespace dart;
using namespace hyp2;

constexpr int CRITIC_EXTRA = 32;
constexpr int CRITIC_DIM   = OBS_DIM + CRITIC_EXTRA; // 288!

namespace {

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed = 1) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return double(next() >> 11) * (1.0 / double(1ULL << 53)); }
    int randint(int n) { return int(next() % uint64_t(n)); }
};

// Upgraded 5-Style C++ Top-4 + Sniper Sparrer using O(1) BFS navigation & exact block_cos / dashSafe physics!
inline Action top5ArchetypeBot(const MapGeom& mg, const Tracker& tr, const Obs& o, int style, FastRng& rng) {
    const Config& cf = mg.cf;
    const int seat = o.seat, opp = 1 - seat, now = int(o.t);
    const int lag = std::min(now, int(cf.delay));
    const Player& me = o.p[seat]; const Dart& myD = o.d[seat];
    const Player& enRaw = o.p[opp]; const Dart& enD = o.d[opp];
    const Player& en = enRaw.vis ? enRaw : tr.lastEn;

    const V2 myPt{double(me.x), double(me.y)}, enPt{double(en.x), double(en.y)}, enV{double(en.vx), double(en.vy)};
    const V2 enEst = enPt + enV * double(lag) * 0.70;
    const double dist = (enEst - myPt).len();
    const V2 ux = (dist > 1e-3) ? (enEst - myPt).unit() : V2{1, 0}, uy = ux.perp();
    const bool armed = (myD.st == D_HAND), freeSt = (me.st == S_FREE);
    const bool los = !mg.hasWall(myPt, enEst, now);
    const PhaseMap& zm = mg.pmap(now);

    Dart simED = enD;
    Seg enSegs[7]{}; V2 enDPts[7]{}; bool enDFly[7]{};
    if (dart_flying(enD.st) || enD.st == D_RISE || (enRaw.vis && enRaw.st == S_THROW)) {
        for (int j = -lag; j < 7; ++j) {
            const double frac = (j < 0) ? double(j + lag + 1) / double(std::max(1, lag)) : 1.0;
            V2 ow = enPt + (enEst - enPt) * frac;
            if (enRaw.vis && enRaw.st == S_THROW && simED.st == D_HAND && (j + lag + 1) == enRaw.timer) {
                simED.st = D_OUT; simED.left = cf.range; simED.age = 0;
                simED.x = iround(ow.x); simED.y = iround(ow.y); simED.vx = enRaw.ax; simED.vy = enRaw.ay;
                continue;
            }
            if (simED.st == D_RISE && (j + lag + 1) == int(enD.left)) { simED.st = D_CALL; simED.left = 0; simED.age = 0; }
            Seg sg = mg.advanceDart(simED, ow, now + j);
            if (j >= 0) { enSegs[j] = sg; enDPts[j] = {double(simED.x), double(simED.y)}; enDFly[j] = sg.on; }
        }
    }

    auto mk = [&](V2 mv, int act = A_NONE, V2 aim = {}) {
        Action a{};
        V2 u = mv.unit(); a.mx = iround(u.x * 1000.0); a.my = iround(u.y * 1000.0);
        a.act = act;
        V2 au = aim.unit(); a.ax = iround(au.x * 1000.0); a.ay = iround(au.y * 1000.0);
        return a;
    };

    auto dashOk = [&](V2 d) -> bool {
        Body db(me); db.st = S_DASH; db.timer = int(cf.dash_pre + cf.dash_t + cf.dash_post);
        db.ax = iround(d.x * 1000.0); db.ay = iround(d.y * 1000.0);
        const int dt = std::min(10, db.timer);
        for (int j = 0; j < dt; ++j) {
            V2 p0 = db.pt();
            if (!mg.advanceBodyIdle(db, now + j)) return false;
            if (j < 7 && enDFly[j] && std::sqrt(segOriginSq(enSegs[j].a - p0, enSegs[j].b - db.pt())) < mg.hitRad + 80.0) return false;
        }
        return mg.isStandable(db.pt(), now + dt);
    };

    auto safeMove = [&](V2 want) -> V2 {
        V2 best{0, 0}; double bs = -1e18;
        const double rv = double(cf.run_v);
        for (int i = 0; i < 16; ++i) {
            const V2 d = ux * mg.dir16[size_t(i)].x + uy * mg.dir16[size_t(i)].y;
            i64 wx = me.x, wy = me.y, wvx = me.vx, wvy = me.vy;
            const i64 tvx = iround(d.x * rv), tvy = iround(d.y * rv);
            double minClr = 3000.0; bool pit = false;
            for (int j = 0; j < 6; ++j) {
                V2 p0{double(wx), double(wy)};
                i64 dvx = tvx - wvx, dvy = tvy - wvy; cap_len(dvx, dvy, cf.acc);
                wvx += dvx; wvy += dvy;
                move_body(mg.pmap(now + j).m(), cf.body_r, wx, wy, wvx, wvy);
                if (cell_of_point(cf, mg.baseM, wx, wy, now + j) == C_PIT) { pit = true; break; }
                if (enDFly[j]) {
                    double c = std::sqrt(segOriginSq(enSegs[j].a - p0, enSegs[j].b - V2{double(wx), double(wy)}));
                    if (c < minClr) minClr = c;
                }
            }
            if (pit) continue;
            int lw = mg.pmap(now + 6).sampleLatest(mg.pmap(now + 6).latestWalk, V2{double(wx), double(wy)});
            double sc = d.dot(want) + (minClr < mg.hitRad + 160.0 ? -18.0 + minClr / 90.0 : 0.0) + (lw >= now + 24 ? 0.5 : -5.0);
            if (sc > bs) { bs = sc; best = d; }
        }
        return best;
    };

    // 1. Lethal close slash / kick / EXACT-TICK ZERO-WHIFF BLOCK (enDPts[0] = dart pos at Step 4 of now+1!)
    const bool dashSlashNow = (me.st == S_DASH && cf.dash_slash != 0 &&
                               me.timer > cf.dash_post && me.timer <= cf.dash_t + cf.dash_post);
    if (freeSt || dashSlashNow) {
        if (dist <= double(cf.slash_reach - 150) && los) return mk(ux, A_MELEE, ux);
        if (armed && cf.block) {
            if (enDFly[0]) {
                V2 dp = enDPts[0];
                if ((dp - myPt).len() <= double(cf.slash_reach - 60) && !mg.hasWall(myPt, dp, now + 1))
                    return mk(safeMove(uy), A_MELEE, (dp - myPt).unit());
            }
            if (enD.st == D_RISE) {
                const int callT = now - lag + int(enD.left) - 1;
                const int fireT = now + int(cf.slash_pre) - 1;
                V2 dp{double(enD.x), double(enD.y)};
                // Model BOTH exact takeoff tick (callT == fireT) AND #2 最弱陪练's tick+1 D_CALL block (callT + 1 == fireT)!
                if ((callT == fireT || callT + 1 == fireT) && (dp - myPt).len() <= double(cf.slash_reach - 40) && !mg.hasWall(myPt, dp, fireT))
                    return mk((dp - myPt).unit(), A_MELEE, (dp - myPt).unit());
            }
        }
    }

    // 2. Full-360° Point-Blank Counter-Clash (Style 1 & 0 punish EVERY mid-range open throw immediately!)
    if (freeSt && armed && (enDFly[1] || enDFly[2] || enDFly[3] || enDFly[4] || enDFly[5])) {
        double bestCw = 0.42; V2 bestAim{};
        for (int i = 0; i < 16; ++i) {
            const V2 d = ux * mg.dir16[size_t(i)].x + uy * mg.dir16[size_t(i)].y;
            if (mg.hasWall(myPt, myPt + d * 450.0, now)) continue;
            V2 p0 = myPt; i64 spd = cf.dart_v;
            const int relT = int(cf.throw_pre);
            for (int ts = relT + 1; ts <= std::min(6, relT + 3); ++ts) {
                V2 p1 = p0 + d * double(spd);
                if (enDFly[ts]) {
                    double sep = std::sqrt(segOriginSq(p0 - enSegs[ts].a, p1 - enSegs[ts].b));
                    if (sep < mg.clashRad + 190.0) {
                        double myDdist = (p1 - myPt).len(), enDdist = (p1 - enEst).len();
                        if (myDdist > mg.hitRad + 120.0 && myDdist < 1650.0 && enDdist > myDdist + 600.0) {
                            double cw = (enDdist - myDdist) / 3000.0;
                            if (cw > bestCw) { bestCw = cw; bestAim = d; }
                        }
                    }
                }
                p0 = p1; spd = std::max(cf.dart_vmin, spd - cf.dart_dec);
            }
        }
        if (bestCw > 0.42 && (style == 1 || style == 0 || rng.uniform() < 0.80))
            return mk(safeMove(bestAim), A_THROW, bestAim);
    }

    // 3. Ruthless Grounded Enemy Dart Camping & 11-Block Loop (Style 0 #2/#5 camper + Style 1 clasher!)
    if (armed && (enD.st == D_GROUND || enD.st == D_RISE) && (style == 0 || style == 1)) {
        V2 edp{double(enD.x), double(enD.y)};
        if (freeSt && los && (en.st == S_STUN || dist < 2450.0)) {
            double trv = dist / (0.86 * double(cf.dart_v));
            V2 aim = (enEst + enV * (trv * 0.65) - myPt).unit();
            if (!mg.hasWall(myPt, myPt + aim * 600.0, now)) return mk(safeMove(uy), A_THROW, aim);
        }
        V2 campPt = edp + (enEst - edp).unit() * 520.0;
        if ((campPt - myPt).len() > 220.0) return mk(safeMove(zm.bfsDir(myPt, campPt)));
        return mk({0, 0});
    }

    // 4. Unarmed recovery (O(1) BFS to own dart + safe dash + Style 4 Bait-Throw->Dash-Kick Block-Punisher!)
    if (!armed) {
        if (me.st == S_RECALL) {
            if (dist < 3200.0 || enDFly[0] || enDFly[1] || ((style == 2 || style == 3) && (now % 8 == 6))) return mk(safeMove(uy), A_NONE);
            return mk({}, A_RECALL);
        }
        // Style 4 (#3 Claude duet Bait-Throw -> Dash-Kick Block Punisher!):
        // The instant enemy blocks our dart or enters S_SLASHED recovery while we have DASH, dash straight onto dart/enemy & kick-stun!
        if (style == 4 && freeSt && me.cd == 0 && myD.st == D_GROUND &&
            (en.st == S_SLASH || en.st == S_SLASHED || now <= tr.infEnBlockUntil) &&
            dist > 1350.0 && dist < 4400.0 && los) {
            V2 mdp{double(myD.x), double(myD.y)};
            V2 rushDir = ((mdp - myPt).len() < 3200.0) ? (mdp - myPt).unit() : ux;
            if (dashOk(rushDir)) return mk(rushDir, A_DASH, rushDir);
        }
        if (myD.st == D_GROUND) {
            V2 mdp{double(myD.x), double(myD.y)};
            double dM = zm.bfsDistMm(myPt, mdp), dE = zm.bfsDistMm(enEst, mdp);
            if (dM < 1850.0 || dM < dE + 600.0) return mk(safeMove(zm.bfsDir(myPt, mdp)));
            if (freeSt && me.cd == 0 && dist > 1450.0 && dist < 3500.0 && los && dashOk(ux)) return mk(ux, A_DASH, ux);
            if ((style == 2 || style == 3) && cf.recall && dist > 3600.0 && rng.uniform() < 0.35) return mk({}, A_RECALL);
            return mk(safeMove(zm.bfsDir(myPt, enEst)));
        }
        return mk(safeMove(zm.bfsCoreDir(myPt).sq() > 0.1 ? zm.bfsCoreDir(myPt) : (mg.home - myPt).unit()));
    }

    // 5. High-Dash Mobility & Face-Rush (Style 2 = Lite0812 high-dash sniper, Style 3 = meow-forge fast tempo!)
    if ((style == 2 || style == 3) && freeSt && me.cd == 0 && los && dist > 1650.0 && dist < 4400.0 && !enDFly[0]) {
        V2 dDir = (style == 3) ? (enEst + enV * 2.5 - myPt).unit()
                               : (ux * 0.45 + uy * (((now / 11) & 1) ? 0.89 : -0.89)).unit();
        if (dashOk(dDir)) return mk(dDir, A_DASH, dDir);
    }

    // 6. Predator-5 Armed Throws:
    //   Style 1 = ZERO-first-throw Counter-Clasher (only fires < 2.6m or vs vuln/unarmed!)
    //   Style 2 = Lite0812-style Multi-Lead Precision Sniper (fires often 2-6.2m with varied lead!)
    //   Style 3 = meow-forge Fast Tempo Sniper-Brawler
    //   Style 0 = Patient Camper-Blocker, Style 4 = Wall/Collapse Sniper
    // Style 4 = #3 Claude duet Bait-Throw -> Dash-Kick Block-Punisher (fires mid-range bait throws when dash ready!)
    if (freeSt && armed && los) {
        bool enVuln = (en.st == S_STUN || en.st == S_SLASHED || en.st == S_KICKED || en.st == S_THROWN || enD.st != D_HAND);
        double maxD = enVuln ? 6200.0 : (style == 2 ? 6200.0 : (style == 4 ? (me.cd == 0 ? 5400.0 : 3200.0) : (style == 3 ? 5200.0 : (style == 1 ? 2550.0 : (now >= cf.col_start + 30 ? 4400.0 : 2800.0)))));
        double pFire = enVuln ? 0.92 : (style == 2 ? 0.82 : (style == 4 ? 0.72 : (style == 3 ? 0.65 : (style == 1 ? 0.40 : 0.32))));
        if (dist < maxD && rng.uniform() < pFire) {
            double trv = dist / (0.86 * double(cf.dart_v));
            double leadK = (style == 2) ? (0.55 + 0.55 * rng.uniform()) : (style == 3 ? (0.70 + 0.30 * rng.uniform()) : 0.65);
            V2 aim = (enEst + enV * (trv * leadK) - myPt).unit();
            if (!mg.hasWall(myPt, myPt + aim * 550.0, now)) return mk(safeMove(uy), A_THROW, aim);
        }
    }

    // 7. O(1) BFS spacing & center control
    if (enDFly[3] && armed && (style == 0 || style == 1)) return mk(safeMove((enDPts[3] - myPt).unit()));
    double pref = (style == 3) ? 2100.0 : (style == 4 ? 4900.0 : (style == 2 ? 4250.0 : (now >= cf.col_start - 30 ? 3200.0 : 4650.0)));
    V2 strafe = uy * (((now / (7 + style * 2)) & 1) ? 1.0 : -1.0);
    V2 cDir = zm.bfsCoreDir(myPt);
    if (cDir.sq() < 0.05) cDir = (mg.home - myPt).unit();
    V2 eDir = los ? ux : zm.bfsDir(myPt, enEst);
    V2 want = strafe * 0.45 + cDir * (style == 3 ? 0.25 : 0.60);
    if (dist > pref + 350.0) want = want + eDir * 0.90;
    else if (dist < pref - 350.0) want = want - ux * 0.75;
    return mk(safeMove(want.unit()));
}

inline void buildCriticExtra(const MapGeom& mg, const Game& g, int seat, const FrameCtx& ctx, float out[CRITIC_EXTRA]) {
    std::memset(out, 0, sizeof(float) * CRITIC_EXTRA);
    const int opp = 1 - seat, now = int(g.t);
    const Config& cf = mg.cf;
    const Player& me = g.p[seat]; const Player& en = g.p[opp];
    const Dart& enD = g.d[opp];
    const V2 myPt{double(me.x), double(me.y)}, enPt{double(en.x), double(en.y)};
    const V2 rel = enPt - myPt;
    const double rv = double(std::max<i64>(1, cf.run_v)), dv = double(std::max<i64>(1, cf.dart_v));
    int k = 0;
    out[k++] = float(clampd(rel.len() / 5000.0, 0.0, 3.0));
    out[k++] = mg.hasWall(myPt, enPt, now) ? 1.0f : 0.0f;
    out[k++] = float(clampd(rel.dot(ctx.ux) / 5000.0, -2.0, 2.0));
    out[k++] = float(clampd(rel.dot(ctx.uy) / 5000.0, -2.0, 2.0));
    const V2 ev{double(en.vx), double(en.vy)};
    out[k++] = float(clampd(ev.dot(ctx.ux) / rv, -3.5, 3.5));
    out[k++] = float(clampd(ev.dot(ctx.uy) / rv, -3.5, 3.5));
    out[k+0] = (en.st == S_FREE) ? 1.0f : 0.0f;
    out[k+1] = (en.st == S_THROW || en.st == S_THROWN) ? 1.0f : 0.0f;
    out[k+2] = (en.st == S_SLASH || en.st == S_SLASHED) ? 1.0f : 0.0f;
    out[k+3] = (en.st == S_KICK || en.st == S_KICKED) ? 1.0f : 0.0f;
    out[k+4] = (en.st == S_DASH) ? 1.0f : 0.0f;
    out[k+5] = (en.st == S_STUN) ? 1.0f : 0.0f;
    out[k+6] = (en.st == S_RECALL) ? 1.0f : 0.0f;
    k += 7;
    out[k++] = float(clampd(double(en.timer) / 12.0, 0.0, 1.5));
    out[k++] = float(double(en.cd) / double(std::max<i64>(1, cf.dash_cd)));
    out[k++] = float(double(en.expose) / double(std::max<i64>(1, cf.expose)));
    out[k+0] = (enD.st == D_HAND) ? 1.0f : 0.0f;
    out[k+1] = (enD.st == D_OUT) ? 1.0f : 0.0f;
    out[k+2] = (enD.st == D_BACK) ? 1.0f : 0.0f;
    out[k+3] = (enD.st == D_GROUND) ? 1.0f : 0.0f;
    out[k+4] = (enD.st == D_RISE) ? 1.0f : 0.0f;
    out[k+5] = (enD.st == D_CALL) ? 1.0f : 0.0f;
    k += 6;
    const V2 edRel = V2{double(enD.x), double(enD.y)} - myPt;
    out[k++] = float(clampd(edRel.dot(ctx.ux) / 5000.0, -2.5, 2.5));
    out[k++] = float(clampd(edRel.dot(ctx.uy) / 5000.0, -2.5, 2.5));
    const V2 edV{double(enD.vx), double(enD.vy)};
    out[k++] = float(clampd(edV.dot(ctx.ux) / dv, -2.0, 2.0));
    out[k++] = float(clampd(edV.dot(ctx.uy) / dv, -2.0, 2.0));
    out[k++] = float(clampd(double(enD.left) / double(std::max<i64>(1, cf.range)), 0.0, 1.5));
    out[k++] = float(g.p[seat].n_block - g.p[opp].n_block) * 0.25f;
    out[k++] = float(g.p[seat].n_clash - g.p[opp].n_clash) * 0.25f;
    out[k++] = float(g.p[seat].kick_hits - g.p[opp].kick_hits) * 0.25f;
    out[k++] = (g.d[seat].st == D_HAND && g.d[opp].st != D_HAND) ? 1.0f : ((g.d[seat].st != D_HAND && g.d[opp].st == D_HAND) ? -1.0f : 0.0f);
    out[k++] = float(double(g.cf.delay) / 8.0);
    (void)k;
}

struct EnvSlot {
    Game g;
    int mapIdx = 0, oppMode = 0, archStyle = 0;
    Tracker trk[2];
    FrameCtx ctx[2];
    FastRng rng;
#ifdef HYP2_USE_LEGACY_SPARRERS
    std::unique_ptr<apex_sparrer::valence::Bot> apexBot;
    std::unique_ptr<live10::Bot> liveBot;
#endif
    GameInfo botInfo;
    bool fastCol = false;
    i64 prevBlk[2]{}, prevCla[2]{}, prevKck[2]{}, prevPck[2]{};
    int lastClashT = -100;
};

struct Hyp2VecEnv {
    int nEnv = 0;
    float fastColProb = 0.15f;
    Config baseCf, fastColCf;
    std::vector<std::shared_ptr<const Map>> maps;
    std::vector<MapGeom> geoms, fastGeoms;
#ifdef HYP2_USE_LEGACY_SPARRERS
    std::vector<apex_sparrer::valence::Bot> apexTemplates[2];
    std::vector<live10::Bot> liveTemplates[2];
#endif
    std::vector<EnvSlot> envs;

    const MapGeom& geomOf(const EnvSlot& e) const { return e.fastCol ? fastGeoms[size_t(e.mapIdx)] : geoms[size_t(e.mapIdx)]; }

    // Strict uniform 6-map sampling (reverted Stage-4 ruins 2x bias!)
    int sampleMapIdx(FastRng& rng) const {
        return rng.randint(int(maps.size()));
    }

    void resetEnv(int idx, int mapIdx, int oppMode, int archStyle, uint64_t seed) {
        EnvSlot& e = envs[size_t(idx)];
        e.mapIdx = mapIdx % int(maps.size());
        e.oppMode = oppMode;
        e.archStyle = archStyle % 5;
        e.fastCol = (e.rng.uniform() < double(fastColProb));
        Config cf = e.fastCol ? fastColCf : baseCf;
        if (oppMode < 4) {
            double u = e.rng.uniform();
            if (u < 0.03) cf.delay = 3;
            else if (u < 0.06) cf.delay = 5;
        }
        e.g = Game(cf, maps[size_t(e.mapIdx)], false, seed);
        GameInfo gi0 = e.g.info_for(0, 10, 1000);
        GameInfo gi1 = e.g.info_for(1, 10, 1000);
        e.trk[0].reset(gi0, 1); e.trk[1].reset(gi1, 0);
#ifdef HYP2_USE_LEGACY_SPARRERS
        e.apexBot.reset(); e.liveBot.reset();
        const int fc = e.fastCol ? 1 : 0;
        if (oppMode == 4) {
            e.botInfo = gi1;
            e.apexBot = std::make_unique<apex_sparrer::valence::Bot>(apexTemplates[fc][size_t(e.mapIdx)]);
            e.apexBot->gi = &e.botInfo; e.apexBot->seat = 1; e.apexBot->opp = 0;
            e.apexBot->z2Tr.resetV2(e.botInfo, 0);
        } else if (oppMode == 5) {
            e.botInfo = gi1;
            e.liveBot = std::make_unique<live10::Bot>(liveTemplates[fc][size_t(e.mapIdx)]);
            e.liveBot->gi = &e.botInfo; e.liveBot->sparrerStyle = archStyle % 3;
            e.liveBot->seat = 1; e.liveBot->opp = 0;
        }
#endif
        for (int s = 0; s < 2; ++s) e.prevBlk[s] = e.prevCla[s] = e.prevKck[s] = e.prevPck[s] = 0;
        e.lastClashT = -100;
    }

    void fillObs(int idx, float* obsOut, float* criticOut, uint8_t* acM, uint8_t* canActOut, bool syncedObs = false) {
        EnvSlot& e = envs[size_t(idx)];
        const MapGeom& mg = geomOf(e);
        const int nSeats = (e.oppMode >= 3) ? 1 : 2;
        for (int s = 0; s < nSeats; ++s) {
            const Obs o = e.g.observe(s);
            const int now = int(o.t), opp = 1 - s;
            const int lag = std::min(now, int(e.g.cf.delay));
            e.trk[s].update(mg, now, o.p[s], o.d[s], o.p[opp], o.d[opp], lag);
            const size_t base = size_t(idx * 2 + s);
            if (syncedObs) {
                Player ep = e.g.p[opp]; ep.vis = 1;
                extractObs(mg, e.trk[s], e.g.p[s], e.g.d[s], ep, e.g.d[opp], now, obsOut + base * OBS_DIM, e.ctx[s], true);
            } else {
                extractObs(mg, e.trk[s], o.p[s], o.d[s], o.p[opp], o.d[opp], now, obsOut + base * OBS_DIM, e.ctx[s], false);
            }
            std::memcpy(criticOut + base * CRITIC_DIM, obsOut + base * OBS_DIM, sizeof(float) * OBS_DIM);
            buildCriticExtra(mg, e.g, s, e.ctx[s], criticOut + base * CRITIC_DIM + OBS_DIM);
            std::memcpy(acM + base * N_ACT, e.ctx[s].acMask, N_ACT);
            canActOut[base] = e.ctx[s].canAct;
        }
        if (nSeats == 1) {
            const size_t base = size_t(idx * 2 + 1);
            std::memset(obsOut + base * OBS_DIM, 0, sizeof(float) * OBS_DIM);
            std::memset(criticOut + base * CRITIC_DIM, 0, sizeof(float) * CRITIC_DIM);
            std::memset(acM + base * N_ACT, 1, N_ACT);
            canActOut[base] = 0;
        }
    }
};

}  // namespace

HYP2_API void* h2env_create(int n_env, const char* maps_dir, uint64_t base_seed, float fast_col_prob) {
    auto* ve = new Hyp2VecEnv();
    ve->nEnv = n_env;
    ve->fastColProb = fast_col_prob;
    ve->baseCf = Config(); ve->baseCf.mode = M_DUEL;
    ve->fastColCf = ve->baseCf; ve->fastColCf.col_start = 80;

    static const char* MAP_NAMES[6] = {"twinlakes", "yinyang", "stonecircle", "skybridge", "ruins", "icefloes"};
    const std::string dir(maps_dir);
    for (int i = 0; i < 6; ++i) {
        std::ifstream ifs(dir + "/" + MAP_NAMES[i] + ".txt");
        if (!ifs) continue;
        std::ostringstream ss; ss << ifs.rdbuf();
        Map m; if (!parse_map(ss.str(), m).empty()) continue;
        auto mptr = std::make_shared<const Map>(std::move(m));
        ve->maps.push_back(mptr);
        MapGeom mg; mg.init(*mptr, ve->baseCf); ve->geoms.push_back(std::move(mg));
        MapGeom fmg; fmg.init(*mptr, ve->fastColCf); ve->fastGeoms.push_back(std::move(fmg));
    }
    if (ve->maps.empty()) { delete ve; return nullptr; }

#ifdef HYP2_USE_LEGACY_SPARRERS
    for (int fc = 0; fc < 2; ++fc) {
        const Config& c = fc ? ve->fastColCf : ve->baseCf;
        ve->apexTemplates[fc].resize(ve->maps.size());
        ve->liveTemplates[fc].resize(ve->maps.size());
        for (size_t mi = 0; mi < ve->maps.size(); ++mi) {
            Game tmpG(c, ve->maps[mi], false, 1);
            GameInfo gi = tmpG.info_for(1, 10, 1000);
            apex_sparrer::apex_tls_info = &gi;
            ve->apexTemplates[fc][mi].init(gi);
            ve->liveTemplates[fc][mi].init(gi);
        }
    }
#endif
    ve->envs.resize(size_t(n_env));
    for (int i = 0; i < n_env; ++i) {
        ve->envs[size_t(i)].rng = FastRng(base_seed + uint64_t(i) * 2654435761ULL + 131ULL);
        ve->resetEnv(i, i % int(ve->maps.size()), 0, i % 5, ve->envs[size_t(i)].rng.next() | 1ULL);
    }
    return ve;
}

HYP2_API void h2env_destroy(void* h) { delete static_cast<Hyp2VecEnv*>(h); }

HYP2_API void h2env_set_modes(void* h, const int8_t* modes) {
    auto* ve = static_cast<Hyp2VecEnv*>(h);
    for (int i = 0; i < ve->nEnv; ++i) ve->envs[size_t(i)].oppMode = modes[i];
}

HYP2_API void h2env_reset_all(void* h, float* obs_out, float* critic_out, uint8_t* ac_mask, uint8_t* can_act) {
    auto* ve = static_cast<Hyp2VecEnv*>(h);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < ve->nEnv; ++i) {
        EnvSlot& e = ve->envs[size_t(i)];
        ve->resetEnv(i, ve->sampleMapIdx(e.rng), e.oppMode, e.rng.randint(5), e.rng.next() | 1ULL);
        ve->fillObs(i, obs_out, critic_out, ac_mask, can_act, false);
    }
}

HYP2_API void h2env_step(void* h,
                         const int32_t* mv_act, const int32_t* ac_act,
                         const int32_t* th_act, const int32_t* ml_act, const int32_t* da_act,
                         float shape_scale,
                         float* obs_out, float* critic_out, uint8_t* ac_mask, uint8_t* can_act,
                         float* rew_out, uint8_t* done_out, int32_t* info_out,
                         float* synced_obs_out) {
    auto* ve = static_cast<Hyp2VecEnv*>(h);
    const int nEnv = ve->nEnv;
    // Schedule heavy legacy modes (ApexV4/Live16) with dynamic(1) so all 20 cores finish with zero tail straggler!
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nEnv; ++i) {
        EnvSlot& e = ve->envs[size_t(i)];
        const MapGeom& mg = ve->geomOf(e);
        Action acts[MAXP]{};
        const int b0 = i * 2 + 0, b1 = i * 2 + 1;
        acts[0] = decodeAction(mg, e.ctx[0], mv_act[b0], ac_act[b0], th_act[b0], ml_act[b0], da_act[b0]);
#ifdef HYP2_USE_LEGACY_SPARRERS
        if (e.oppMode == 3) {
            const Obs o1 = e.g.observe(1);
            const int lag = std::min(int(o1.t), int(e.g.cf.delay));
            e.trk[1].update(mg, int(o1.t), o1.p[1], o1.d[1], o1.p[0], o1.d[0], lag);
            acts[1] = top5ArchetypeBot(mg, e.trk[1], o1, e.archStyle, e.rng);
        } else if (e.oppMode == 4 && e.apexBot) {
            const Obs o1 = e.g.observe(1);
            apex_sparrer::apex_tls_info = &e.botInfo;
            if (o1.t == 0) { Obs o1c = o1; o1c.t = 1; acts[1] = e.apexBot->decide(o1c); }
            else acts[1] = e.apexBot->decide(o1);
        } else if (e.oppMode == 5 && e.liveBot) {
            const Obs o1 = e.g.observe(1);
            if (o1.t == 0) { Obs o1c = o1; o1c.t = 1; acts[1] = e.liveBot->decide(o1c); }
            else acts[1] = e.liveBot->decide(o1);
        } else {
            acts[1] = decodeAction(mg, e.ctx[1], mv_act[b1], ac_act[b1], th_act[b1], ml_act[b1], da_act[b1]);
        }
#else
        if (e.oppMode >= 3) {
            const Obs o1 = e.g.observe(1);
            const int lag = std::min(int(o1.t), int(e.g.cf.delay));
            e.trk[1].update(mg, int(o1.t), o1.p[1], o1.d[1], o1.p[0], o1.d[0], lag);
            acts[1] = top5ArchetypeBot(mg, e.trk[1], o1, (e.archStyle + e.oppMode - 3) % 5, e.rng);
        } else {
            acts[1] = decodeAction(mg, e.ctx[1], mv_act[b1], ac_act[b1], th_act[b1], ml_act[b1], da_act[b1]);
        }
#endif
        e.g.step(acts);

        float r[2] = {0.0f, 0.0f};
        const bool done = e.g.over;
        done_out[i] = done ? 1 : 0;
        if (done) {
            const int w = int(e.g.winner);
            if (w == 0) { r[0] = +1.0f; r[1] = -1.0f; }
            else if (w == 1) { r[0] = -1.0f; r[1] = +1.0f; }
            else { r[0] = -0.15f; r[1] = -0.15f; }
            info_out[i * 4 + 0] = w;
            info_out[i * 4 + 1] = int32_t(e.g.t);
            info_out[i * 4 + 2] = int32_t(e.g.p[0].n_clash);
            info_out[i * 4 + 3] = int32_t(e.g.p[0].n_block + e.g.p[0].kick_hits);
            ve->resetEnv(i, ve->sampleMapIdx(e.rng), e.oppMode, e.rng.randint(5), e.rng.next() | 1ULL);
        } else {
            info_out[i * 4 + 0] = -2; info_out[i * 4 + 1] = 0; info_out[i * 4 + 2] = 0; info_out[i * 4 + 3] = 0;
            if (shape_scale > 1e-6f) {
                if (e.g.p[0].n_clash > e.prevCla[0]) e.lastClashT = int(e.g.t);
                for (int s = 0; s < 2; ++s) {
                    const int op = 1 - s;
                    float sh = 0.0f;
                    // Stronger early BLOCK (+0.08) + QuickPick (+0.09) + KICKHIT (+0.06) micro-signal (decays strictly to 0.0!)
                    if (e.g.p[s].n_block > e.prevBlk[s]) sh += 0.08f;
                    if (e.g.p[op].n_block > e.prevBlk[op]) sh -= 0.08f;
                    if (e.g.p[s].kick_hits > e.prevKck[s]) sh += 0.06f;
                    if (e.g.p[op].kick_hits > e.prevKck[op]) sh -= 0.06f;
                    if (e.g.p[s].n_pick > e.prevPck[s] && int(e.g.t) - e.lastClashT <= 8 && e.g.d[op].st != D_HAND) sh += 0.09f;
                    r[s] += sh * shape_scale;
                }
                for (int s = 0; s < 2; ++s) {
                    e.prevBlk[s] = e.g.p[s].n_block; e.prevCla[s] = e.g.p[s].n_clash;
                    e.prevKck[s] = e.g.p[s].kick_hits; e.prevPck[s] = e.g.p[s].n_pick;
                }
            }
        }
        rew_out[b0] = r[0]; rew_out[b1] = r[1];
        ve->fillObs(i, obs_out, critic_out, ac_mask, can_act, false);
        if (synced_obs_out != nullptr) {
            FrameCtx dCtx{};
            Player ep = e.g.p[1]; ep.vis = 1;
            extractObs(ve->geomOf(e), e.trk[0], e.g.p[0], e.g.d[0], ep, e.g.d[1], int(e.g.t), synced_obs_out + size_t(i) * OBS_DIM, dCtx, true);
        }
    }
}
