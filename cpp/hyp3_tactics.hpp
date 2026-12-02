#pragma once
// Hyperion-V3: Surgical Exact-Physics Micro-Rules + Online In-Match Style Adaptation
// Layered cleanly on top of Hyperion-V2's Z2-Equivariant ResMLP neural core.
//
// Strictly 4 modular, ablation-tested components (all parameter-derived from info().cfg):
//   1. enableExactBlock  : Continuous-aim zero-whiff S_SLASH block (flying darts + D_RISE takeoff)
//   2. enableLethalMelee : Continuous-aim guaranteed lethal S_SLASH / dash_slash + unarmed pit-kick
//   3. enablePitVeto     : Braking-viability pit-suicide veto & suicidal point-blank clash veto
//   4. enableStyleAdapt  : Online in-match opponent adaptation (Anti-Camper, Anti-Clasher, Anti-Search mix)

#include "hyp2_obs.hpp"
#include "hyp2_search.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hyp3 {

using namespace dart;
using namespace hyp2;

struct V3Config {
    int v2Compat          = 0;      // 0 = native V4 (all 5 fixed physics sensors!), 1 = legacy s3_ema600 parity
    int enableExactBlock  = 1;
    int enableLethalMelee = 1;
    int enablePitVeto     = 1;
    int enableClashVeto   = 1;
    int enableStyleAdapt  = 1;
    double baseMoveTemp   = 0.14;   // baseline Nash move mixing on uncertain moves
    double sniperMoveTemp = 0.24;   // boosted Nash move mixing vs lead-snipers / flying darts
    double blockPenaltyK  = 2.2;    // anti-camper recall logit penalty per detected block
    double clashThrowPen  = 1.6;    // anti-counter-clasher mid-range throw patience
    int fakeRecallBait    = 1;      // cancel recall right before block takeoff when camped
};

inline bool isDashMoving(const Config& cf, const Player& p) {
    return p.st == S_DASH && p.timer > cf.dash_post && p.timer <= cf.dash_t + cf.dash_post;
}

// Step a body under deceleration (locked action / slash / kick / throw / recall) for 1 tick using exact dart.hpp physics.
inline bool stepDecelSafe(const MapGeom& mg, Body& b, int t) {
    const Map& m = mg.pmap(t).m();
    i64 dvx = -b.vx, dvy = -b.vy;
    cap_len(dvx, dvy, mg.cf.acc);
    i64 vx = b.vx + dvx, vy = b.vy + dvy;
    move_body(m, mg.cf.body_r, b.x, b.y, vx, vy);
    b.vx = vx; b.vy = vy;
    return cell_of_point(mg.cf, mg.baseM, b.x, b.y, t) != C_PIT;
}

// Simulate our own body executing a melee (S_SLASH or S_KICK) starting on tick `now`.
// Returns false if our body falls into a pit at any tick during pre + post recovery.
// Outputs exact `firePt` (position at Step 4 of fire tick) and `prePts[0..pre-1]` (positions after Step 2 on each pre tick).
inline bool simMeleeRecovery(const MapGeom& mg, const Player& me, int now, int pre, int post,
                             V2& firePt, V2 prePts[6], V2 preStart[6]) {
    Body b(me);
    const int tot = std::max(1, pre + post);
    for (int s = 0; s < tot; ++s) {
        if (s < 6) preStart[s] = b.pt();
        if (!stepDecelSafe(mg, b, now + s)) return false;
        if (s < 6) prePts[s] = b.pt();
        if (s == pre - 1) firePt = b.pt();
    }
    // Also ensure we are NOT stranded on a collapsing tile after melee recovery!
    const int lw = mg.pmap(now + tot).sampleLatest(mg.pmap(now + tot).latestWalk, b.pt());
    if (lw < NEVER_COL && lw < now + tot + 10) return false;
    return true;
}

// Exact braking-viability check: starting from (x, y, vx, vy) at tick tStart, can we survive `nBrake` ticks
// by braking cleanly (zero target velocity or steering toward nearest usable cell)?
inline bool canBrakeSurvive(const MapGeom& mg, i64 x, i64 y, i64 vx, i64 vy, int tStart, int lockTicks) {
    const Config& cf = mg.cf;
    // During any locked ticks we can only decelerate toward 0.
    for (int s = 0; s < lockTicks; ++s) {
        i64 dvx = -vx, dvy = -vy;
        cap_len(dvx, dvy, cf.acc);
        vx += dvx; vy += dvy;
        move_body(mg.pmap(tStart + s).m(), cf.body_r, x, y, vx, vy);
        if (cell_of_point(cf, mg.baseM, x, y, tStart + s) == C_PIT) return false;
    }
    // After lock, check if we can stop or steer into safe floor over next 3 ticks (test stop + opposite-vel + home dir).
    const V2 cur{double(x), double(y)};
    const V2 toCore = mg.pmap(tStart + lockTicks).bfsCoreDir(cur);
    const V2 oppV = (V2{double(vx), double(vy)}.len() > 20.0) ? (V2{-double(vx), -double(vy)}.unit()) : V2{0.0, 0.0};
    const V2 dirs[3] = {{0.0, 0.0}, oppV, toCore};
    for (int di = 0; di < 3; ++di) {
        i64 bx = x, by = y, bvx = vx, bvy = vy;
        const i64 tvx = iround(dirs[di].x * double(cf.run_v));
        const i64 tvy = iround(dirs[di].y * double(cf.run_v));
        bool ok = true;
        for (int s = 0; s < 3; ++s) {
            const int tt = tStart + lockTicks + s;
            i64 dvx = tvx - bvx, dvy = tvy - bvy;
            cap_len(dvx, dvy, cf.acc);
            bvx += dvx; bvy += dvy;
            move_body(mg.pmap(tt).m(), cf.body_r, bx, by, bvx, bvy);
            if (cell_of_point(cf, mg.baseM, bx, by, tt) == C_PIT) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

// Exact dart.hpp self-pit suicide check for a candidate action `a` taken on tick `now`.
// Returns true if the action is provably pit-safe (not self-suicidal).
inline bool isActionPitSafe(const MapGeom& mg, const Player& me, const Dart& myD, int now, const Action& a) {
    const Config& cf = mg.cf;
    const bool freeSt = (me.st == S_FREE);
    const bool dashSlashOk = (cf.dash_slash != 0 && isDashMoving(cf, me));

    // Case A: Starting a new DASH — simulate EVERY tick of committed dash_pre + dash_t + dash_post!
    if (a.act == A_DASH && freeSt && me.cd == 0) {
        i64 ax = 0, ay = 0;
        if (!scale_to(a.ax, a.ay, UNIT, ax, ay)) { ax = 1000; ay = 0; }
        i64 x = me.x, y = me.y, vx = me.vx, vy = me.vy;
        i64 timer = cf.dash_pre + cf.dash_t + cf.dash_post;
        const int tot = int(timer);
        for (int s = 0; s < tot; ++s) {
            const Map& m = mg.pmap(now + s).m();
            const bool moving = (timer > cf.dash_post && timer <= cf.dash_t + cf.dash_post);
            bool dashingAir = false;
            if (moving) {
                i64 nvx = rdiv(ax * cf.dash_v, UNIT), nvy = rdiv(ay * cf.dash_v, UNIT);
                move_body(m, cf.body_r, x, y, nvx, nvy);
                dashingAir = (timer > cf.dash_post + 1);
                if (timer == cf.dash_post + 1) {
                    vx = rdiv(nvx * cf.run_v, imax(1, cf.dash_v));
                    vy = rdiv(nvy * cf.run_v, imax(1, cf.dash_v));
                } else {
                    vx = nvx; vy = nvy;
                }
            } else {
                i64 dvx = -vx, dvy = -vy;
                cap_len(dvx, dvy, cf.acc);
                vx += dvx; vy += dvy;
                move_body(m, cf.body_r, x, y, vx, vy);
            }
            if (!dashingAir && cell_of_point(cf, mg.baseM, x, y, now + s) == C_PIT) return false;
            --timer;
        }
        return canBrakeSurvive(mg, x, y, vx, vy, now + tot, 0);
    }

    // Case B: Starting MELEE — simulate full pre + post lock
    if (a.act == A_MELEE && (freeSt || dashSlashOk)) {
        const bool slash = (myD.st == D_HAND);
        const int pre = int(slash ? cf.slash_pre : cf.kick_pre);
        const int post = int(slash ? cf.slash_post : cf.kick_post);
        V2 fp, pp[6], ps[6];
        return simMeleeRecovery(mg, me, now, pre, post, fp, pp, ps);
    }

    // Case C: Starting THROW — simulate 1 step of throw_move + remaining throw lock
    if (a.act == A_THROW && freeSt && myD.st == D_HAND) {
        i64 x = me.x, y = me.y, vx = me.vx, vy = me.vy;
        i64 tvx = 0, tvy = 0;
        if (cf.throw_move > 0 && (a.mx || a.my)) {
            i64 L = ilen(a.mx, a.my);
            const i64 sp = rdiv(cf.run_v * cf.throw_move * imin(L, 1000), 100 * 1000);
            scale_to(a.mx, a.my, sp, tvx, tvy);
        }
        i64 dvx = tvx - vx, dvy = tvy - vy;
        cap_len(dvx, dvy, cf.acc);
        vx += dvx; vy += dvy;
        move_body(mg.pmap(now).m(), cf.body_r, x, y, vx, vy);
        if (cell_of_point(cf, mg.baseM, x, y, now) == C_PIT) return false;
        return canBrakeSurvive(mg, x, y, vx, vy, now + 1, std::max(0, int(cf.throw_pre + cf.throw_post) - 1));
    }

    // Case D: RECALL — stationary on tick now (can cancel next tick, so only check tick now + 1-tick brake)
    if (a.act == A_RECALL && ((freeSt && myD.st == D_GROUND) || me.st == S_RECALL)) {
        i64 x = me.x, y = me.y, vx = me.vx, vy = me.vy;
        i64 dvx = -vx, dvy = -vy;
        cap_len(dvx, dvy, cf.acc);
        vx += dvx; vy += dvy;
        move_body(mg.pmap(now).m(), cf.body_r, x, y, vx, vy);
        if (cell_of_point(cf, mg.baseM, x, y, now) == C_PIT) return false;
        return canBrakeSurvive(mg, x, y, vx, vy, now + 1, 0);
    }

    // Case E: Normal movement (A_NONE) while S_FREE / movable recovery
    if (freeSt || me.st == S_THROWN || me.st == S_SLASHED || me.st == S_KICKED || me.st == S_THROW) {
        i64 pct = freeSt ? 100 : ((me.st == S_THROW || me.st == S_THROWN) ? cf.throw_move : 0);
        i64 x = me.x, y = me.y, vx = me.vx, vy = me.vy;
        i64 tvx = 0, tvy = 0;
        if (pct > 0 && (a.mx || a.my)) {
            i64 L = ilen(a.mx, a.my);
            const i64 sp = rdiv(cf.run_v * pct * imin(L, 1000), 100 * 1000);
            scale_to(a.mx, a.my, sp, tvx, tvy);
        }
        i64 dvx = tvx - vx, dvy = tvy - vy;
        cap_len(dvx, dvy, cf.acc);
        vx += dvx; vy += dvy;
        move_body(mg.pmap(now).m(), cf.body_r, x, y, vx, vy);
        if (cell_of_point(cf, mg.baseM, x, y, now) == C_PIT) return false;
        return canBrakeSurvive(mg, x, y, vx, vy, now + 1, 0);
    }
    return true;
}

// Simulate enemy dart trajectory under hypothesis `hyp` (0 = constant enSv3, 1 = idle decel, 2 = toward home).
// Outputs: `fireDartPt` (dart position BEFORE Step 5 of tick `now + sPre - 1`),
// `flyingAtFire` (true iff dart_flying at Step 4 pass 1 of fire tick),
// `hitsMeBefore` (true iff dart hits our decelerating body on ticks `0 .. sPre - 2` before slash fires).
inline void simEnemyDartHyp(const MapGeom& mg, const Player& en, bool enVis, const Dart& enD,
                            V2 enSv3, int now, int lag, int sPre, int hyp,
                            const V2 preStart[6], const V2 prePts[6],
                            V2& fireDartPt, bool& flyingAtFire, bool& hitsMeBefore,
                            bool& threatensMeSoon) {
    const Config& cf = mg.cf;
    flyingAtFire = false;
    hitsMeBefore = false;
    threatensMeSoon = false;
    fireDartPt = {double(enD.x), double(enD.y)};

    const bool trackFlight = dart_flying(enD.st) || enD.st == D_RISE || (enVis && en.st == S_THROW);
    if (!trackFlight) return;

    const V2 enPt{double(en.x), double(en.y)};
    Body eb(en);
    V2 enEst = enPt;
    if (lag > 0) {
        if (hyp == 1) {
            for (int s = 0; s < lag; ++s) mg.advanceBodyIdle(eb, now - lag + s);
            enEst = eb.pt();
        } else if (hyp == 2) {
            V2 hd = (mg.home - enPt).unit();
            enEst = enPt + hd * double(cf.run_v * lag) * 0.65;
        } else if (hyp == 3) {
            // Worst-case early-catch hypothesis: enemy sprints straight toward their own dart!
            V2 td = (V2{double(enD.x), double(enD.y)} - enPt).unit();
            enEst = enPt + td * double(cf.run_v * lag);
        } else {
            for (int s = 0; s < lag; ++s) mg.advanceBodyIdle(eb, now - lag + s);
            enEst = (en.st == S_DASH || en.st == S_STUN) ? eb.pt() : (enPt + enSv3 * double(lag) * 0.72);
        }
    }

    Dart simED = enD;
    const int fireJ = sPre - 1;  // j == 0 is tick `now`; fire tick is `now + sPre - 1`
    for (int j = -lag; j <= std::max(fireJ + 3, 5); ++j) {
        const double frac = (j < 0) ? double(j + lag + 1) / double(std::max(1, lag)) : 1.0;
        const V2 ow = enPt + (enEst - enPt) * frac;

        // Step 4 pass 0 transitions (before Step 4 pass 1 slash check and before Step 5 dart move!)
        bool releasedThisTick = false;
        if (enVis && en.st == S_THROW && simED.st == D_HAND && (j + lag + 1) == int(en.timer)) {
            simED.st = D_OUT; simED.left = cf.range; simED.age = 0;
            simED.x = iround(ow.x); simED.y = iround(ow.y);
            simED.vx = en.ax; simED.vy = en.ay;
            releasedThisTick = true;  // fresh[k]=true: dart is D_OUT (blockable in pass 1!) and does NOT move in Step 5
        }
        if (simED.st == D_RISE && (j + lag + 1) == int(enD.left)) {
            simED.st = D_CALL; simED.left = 0; simED.age = 0;
        }

        // Step 4 pass 1 of fire tick: EXACT state seen by S_SLASH block!
        if (j == fireJ) {
            fireDartPt = {double(simED.x), double(simED.y)};
            flyingAtFire = dart_flying(simED.st);
        }

        // Step 5 dart movement
        if (!releasedThisTick) {
            Seg sg = mg.advanceDart(simED, ow, now + j);
            if (sg.on && j >= 0) {
                if (j < fireJ && j < 6) {
                    const double d2 = segOriginSq(sg.a - preStart[j], sg.b - prePts[j]);
                    if (d2 <= (mg.hitRad + 35.0) * (mg.hitRad + 35.0)) hitsMeBefore = true;
                }
                const V2 refP = (j < 6) ? prePts[std::min(j, fireJ)] : prePts[std::min(5, fireJ)];
                const double d2t = segOriginSq(sg.a - refP, sg.b - refP);
                if (d2t <= (mg.hitRad + 420.0) * (mg.hitRad + 420.0)) threatensMeSoon = true;
            }
        }
    }
}

// Compute exact integer-verified block action if a zero-whiff block exists on tick `now`.
// When `onlyEmergencyOrRecall` is true, flying D_OUT/D_BACK darts are blocked ONLY if `needSave` is true
// (i.e. NN walk cannot cleanly dodge or would burn DASH), while D_RISE takeoff & D_CALL returns are always denied!
inline bool tryExactZeroWhiffBlock(const MapGeom& mg, const Tracker& tr,
                                   const Player& me, const Dart& myD,
                                   const Player& enRaw, const Dart& enD,
                                   int now, int lag, int v3InfClashUntil,
                                   bool needSave, Action& outAct) {
    const Config& cf = mg.cf;
    if (!cf.block || myD.st != D_HAND) return false;
    // CRITICAL 0-LAG GUARD: if our own dart just clashed with enemy dart during lag, enD is ALREADY on ground!
    if (now <= tr.infEnUnarmUntil || now <= v3InfClashUntil) return false;
    const bool freeSt = (me.st == S_FREE);
    const bool dashSlashOk = (cf.dash_slash != 0 && isDashMoving(cf, me));
    if (!freeSt && !dashSlashOk) return false;

    const int sPre = int(cf.slash_pre);
    const int sPost = int(cf.slash_post);
    const int fireT = now + sPre - 1;
    V2 meFirePt{}, prePts[6]{}, preStart[6]{};
    if (!simMeleeRecovery(mg, me, now, sPre, sPost, meFirePt, prePts, preStart)) return false;

    const int refT = std::max(0, now - lag);
    const Player& en = enRaw.vis ? enRaw : tr.lastEn;
    V2 enSv3{double(en.vx), double(en.vy)};
    if (enRaw.vis && refT >= 3 && tr.enVis[(refT - 3) & (Tracker::H - 1)]) {
        const Player& e3 = tr.enHist[(refT - 3) & (Tracker::H - 1)];
        enSv3 = {double(en.x - e3.x) / 3.0, double(en.y - e3.y) / 3.0};
    }
    const V2 enEst = V2{double(en.x), double(en.y)} + enSv3 * double(lag) * 0.65;

    // Anti-pit-kick guard: if enemy is close enough to kick us into a pit during recovery, only block threatening darts!
    const bool nearPit = (mg.pmap(fireT).sample(mg.pmap(fireT).room, meFirePt) < 1250.0);
    const bool enCloseKick = ((enEst - meFirePt).len() < double(cf.kick_reach) + double(cf.run_v) * double(sPre + sPost));

    // Case 1B: Exact D_RISE recall takeoff block at grounded position (0-mm spatial uncertainty!)
    if (enD.st == D_RISE) {
        const int callT = now - lag + int(enD.left) - 1;
        if (callT == fireT) {
            const V2 dp{double(enD.x), double(enD.y)};
            const V2 rel = dp - meFirePt;
            const double distD = rel.len();
            if (distD <= double(cf.slash_reach) - 20.0 && !mg.hasWall(meFirePt, dp, fireT)) {
                // Guard against fake-recall cancel bait: make sure enemy can't immediately pick up & slash us if they cancel!
                const double enToD = (enEst - dp).len();
                const double safeEnMargin = double(cf.pick_r) + double(cf.run_v) * double(sPost + (tr.enCancels >= 2 ? 4 : 1));
                if (enToD > safeEnMargin && !(nearPit && enCloseKick)) {
                    const V2 u = (distD > 1e-3) ? rel.unit() : V2{1.0, 0.0};
                    outAct = Action{};
                    outAct.act = A_MELEE;
                    outAct.ax = iround(u.x * 1000.0);
                    outAct.ay = iround(u.y * 1000.0);
                    return true;
                }
            }
        }
        if (callT > fireT) return false;
        // If callT < fireT, dart already lifted off before fireT -> fall through to Case 1A flight-block!
    }

    // Case 1A: Flying enemy dart (D_OUT / D_BACK / D_CALL / S_THROW release / lifted D_RISE) — verify across ALL 4 motion hypotheses!
    if (!dart_flying(enD.st) && enD.st != D_RISE && !(enRaw.vis && en.st == S_THROW)) return false;
    V2 pts[4]{};
    bool anyThreat = false;
    for (int h = 0; h < 4; ++h) {
        bool fly = false, hitBefore = false, threat = false;
        simEnemyDartHyp(mg, en, enRaw.vis != 0, enD, enSv3, now, lag, sPre, h, preStart, prePts,
                        pts[h], fly, hitBefore, threat);
        if (!fly || hitBefore) return false;
        const double d = (pts[h] - meFirePt).len();
        if (d > double(cf.slash_reach) - 40.0) return false;
        if (mg.hasWall(meFirePt, pts[h], fireT)) return false;
        if (threat) anyThreat = true;
    }
    if (nearPit && enCloseKick && !anyThreat) return false;
    // Only commit 8 ticks of S_SLASH lock on a flying dart if:
    //  (a) it is a returning D_CALL / lifted D_RISE (free recall denial!), OR
    //  (b) it actually threatens us AND our NN walk cannot dodge cleanly without burning dash (needSave)!
    if (enD.st != D_CALL && enD.st != D_RISE && !(anyThreat && needSave)) return false;

    const V2 mid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
    const V2 u = ((mid - meFirePt).len() > 1e-3) ? (mid - meFirePt).unit() : V2{1.0, 0.0};
    const i64 ax = iround(u.x * 1000.0), ay = iround(u.y * 1000.0);
    // Verify dart.hpp exact integer block cone across ALL 4 hypotheses (with +15 cos margin!)
    const i64 reqCos = std::min<i64>(995, cf.block_cos + 15);
    for (int h = 0; h < 4; ++h) {
        const i64 dx = iround(pts[h].x - meFirePt.x), dy = iround(pts[h].y - meFirePt.y);
        const i64 dl = ilen(dx, dy);
        if (dl > 0 && (dx * ax + dy * ay) * 1000 < reqCos * dl * UNIT) return false;
    }

    outAct = Action{};
    outAct.act = A_MELEE;
    outAct.ax = ax;
    outAct.ay = ay;
    return true;
}

// Compute exact continuous-aim guaranteed lethal S_SLASH (armed) or guaranteed pit-kick (unarmed).
inline bool tryGuaranteedLethalMelee(const MapGeom& mg, const Tracker& tr,
                                     const Player& me, const Dart& myD,
                                     const Player& enRaw, const Dart& enD,
                                     int now, int lag, Action& outAct) {
    const Config& cf = mg.cf;
    const bool freeSt = (me.st == S_FREE);
    const bool dashSlashOk = (cf.dash_slash != 0 && isDashMoving(cf, me));
    if (!freeSt && !dashSlashOk) return false;
    if (!enRaw.vis && (now - tr.lastSeenTick > 1)) return false;

    const bool armed = (myD.st == D_HAND);
    const int mPre = int(armed ? cf.slash_pre : cf.kick_pre);
    const int mPost = int(armed ? cf.slash_post : cf.kick_post);
    const int fireT = now + mPre - 1;
    V2 meFirePt{}, prePts[6]{}, preStart[6]{};
    if (!simMeleeRecovery(mg, me, now, mPre, mPost, meFirePt, prePts, preStart)) return false;

    const int refT = std::max(0, now - lag);
    const Player& en = enRaw.vis ? enRaw : tr.lastEn;
    V2 enSv3{double(en.vx), double(en.vy)};
    if (enRaw.vis && refT >= 3 && tr.enVis[(refT - 3) & (Tracker::H - 1)]) {
        const Player& e3 = tr.enHist[(refT - 3) & (Tracker::H - 1)];
        enSv3 = {double(en.x - e3.x) / 3.0, double(en.y - e3.y) / 3.0};
    }

    // Check incoming enemy dart threat on ticks 0 .. mPre - 1 (don't trade into a draw if an enemy dart kills us!)
    if (dart_flying(enD.st)) {
        V2 dp{}; bool fly = false, hitBefore = false, threat = false;
        simEnemyDartHyp(mg, en, enRaw.vis != 0, enD, enSv3, now, lag, mPre + 1, 0, preStart, prePts,
                        dp, fly, hitBefore, threat);
        if (hitBefore) return false;
    }

    // Check if enemy is TRULY action-locked through fireT! (NEVER include S_DASH since dash_slash=1 lets armed enemy cancel dash into slash!)
    const bool enLocked = enRaw.vis &&
                          (en.st == S_STUN || en.st == S_RECALL || en.st == S_SLASHED || en.st == S_KICKED) &&
                          (int(en.timer) > lag + mPre - 1);
    Body eb(en);
    for (int s = 0; s < lag + mPre; ++s) mg.advanceBodyIdle(eb, refT + s);
    const V2 enLockPt = eb.pt();

    // Also compute worst-case fleeing position for an unlocked enemy (accelerating directly away from meFirePt)
    V2 enFleePt = enLockPt;
    if (!enLocked) {
        i64 ex = en.x, ey = en.y, evx = en.vx, evy = en.vy;
        const V2 away = (V2{double(en.x), double(en.y)} - meFirePt).unit();
        const i64 tvx = iround(away.x * double(cf.run_v)), tvy = iround(away.y * double(cf.run_v));
        for (int s = 0; s < lag + mPre; ++s) {
            i64 dvx = tvx - evx, dvy = tvy - evy;
            cap_len(dvx, dvy, cf.acc);
            evx += dvx; evy += dvy;
            move_body(mg.pmap(refT + s).m(), cf.body_r, ex, ey, evx, evy);
        }
        enFleePt = {double(ex), double(ey)};
    }
    const V2 enEstPt = enLocked ? enLockPt : (V2{double(en.x), double(en.y)} + enSv3 * double(lag + mPre) * 0.65);

    if (armed) {
        const double reach = double(cf.slash_reach);
        bool guaranteed = false;
        V2 tgt = enEstPt;
        if (enLocked) {
            if ((enLockPt - meFirePt).len() <= reach - 60.0 && !mg.hasWall(meFirePt, enLockPt, fireT)) {
                guaranteed = true; tgt = enLockPt;
            }
        } else {
            // Never rush-slash an unlocked ARMED enemy (hidden lag S_SLASH can out-trade us!); only fire vs UNARMED!
            const bool enNoDash = (int(en.cd) > lag + mPre);
            const double dFlee = (enFleePt - meFirePt).len();
            if (enD.st != D_HAND && enNoDash && dFlee <= reach - 80.0 &&
                !mg.hasWall(meFirePt, enFleePt, fireT) && !mg.hasWall(meFirePt, enEstPt, fireT)) {
                guaranteed = true; tgt = enEstPt;
            }
        }
        if (guaranteed) {
            const V2 u = ((tgt - meFirePt).len() > 1e-3) ? (tgt - meFirePt).unit() : V2{1.0, 0.0};
            outAct = Action{};
            outAct.act = A_MELEE;
            outAct.ax = iround(u.x * 1000.0);
            outAct.ay = iround(u.y * 1000.0);
            return true;
        }
    } else {
        // Unarmed guaranteed pit-kick (only if enemy locked OR unarmed so they can't counter-slash first!)
        const bool kickProt = (en.st == S_STUN || (en.st == S_FREE && en.timer > 0));
        if (kickProt) return false;
        if (!enLocked && enD.st == D_HAND) return false;
        const double reach = double(cf.kick_reach);
        const bool enNoDash = (int(en.cd) > lag + mPre);
        const bool inReach = enLocked
            ? ((enLockPt - meFirePt).len() <= reach - 55.0 && !mg.hasWall(meFirePt, enLockPt, fireT))
            : (enNoDash && (enFleePt - meFirePt).len() <= reach - 65.0 && !mg.hasWall(meFirePt, enEstPt, fireT));
        if (!inReach) return false;

        const V2 tgt = enLocked ? enLockPt : enEstPt;
        const V2 dir = (tgt - meFirePt).unit();
        const V2 perp = dir.perp();
        // Verify pit-slide holds robustly at tgt AND ±180mm lateral offsets
        if (mg.kickSlidesIntoPit(tgt, dir, fireT) &&
            mg.kickSlidesIntoPit(tgt + perp * 180.0, (tgt + perp * 180.0 - meFirePt).unit(), fireT) &&
            mg.kickSlidesIntoPit(tgt - perp * 180.0, (tgt - perp * 180.0 - meFirePt).unit(), fireT)) {
            outAct = Action{};
            outAct.act = A_MELEE;
            outAct.ax = iround(dir.x * 1000.0);
            outAct.ay = iround(dir.y * 1000.0);
            return true;
        }
    }
    return false;
}

// Check if throwing along `a.ax, a.ay` creates a suicidal point-blank clash inside hitRad + 120mm!
inline bool isSuicidalPointBlankClash(const MapGeom& mg, const Tracker& tr,
                                      const Player& me, const Dart& myD,
                                      const Player& enRaw, const Dart& enD,
                                      int now, int lag, const Action& a) {
    if (a.act != A_THROW || myD.st != D_HAND || !dart_flying(enD.st)) return false;
    const Config& cf = mg.cf;
    const V2 dir = V2{double(a.ax), double(a.ay)}.unit();
    if (dir.sq() < 0.1) return false;

    // Predict enemy dart segments for next throw_pre + 3 ticks
    const int refT = std::max(0, now - lag);
    const Player& en = enRaw.vis ? enRaw : tr.lastEn;
    V2 enSv3{double(en.vx), double(en.vy)};
    if (enRaw.vis && refT >= 3 && tr.enVis[(refT - 3) & (Tracker::H - 1)]) {
        const Player& e3 = tr.enHist[(refT - 3) & (Tracker::H - 1)];
        enSv3 = {double(en.x - e3.x) / 3.0, double(en.y - e3.y) / 3.0};
    }
    const V2 enPt{double(en.x), double(en.y)};
    const V2 enEst = enPt + enSv3 * double(lag) * 0.65;
    Dart simED = enD;
    Seg enSegs[7]{};
    bool enFly[7]{};
    for (int j = -lag; j < 7; ++j) {
        const double frac = (j < 0) ? double(j + lag + 1) / double(std::max(1, lag)) : 1.0;
        const V2 ow = enPt + (enEst - enPt) * frac;
        Seg sg = mg.advanceDart(simED, ow, now + j);
        if (j >= 0) { enSegs[j] = sg; enFly[j] = sg.on; }
    }

    // Advance self through throw_pre (using throw_move)
    i64 mx = me.x, my = me.y, mvx = me.vx, mvy = me.vy;
    const int tPre = int(cf.throw_pre);
    for (int j = 0; j < tPre; ++j) {
        const V2 p0{double(mx), double(my)};
        i64 tvx = 0, tvy = 0;
        if (cf.throw_move > 0 && (a.mx || a.my)) {
            i64 L = ilen(a.mx, a.my);
            const i64 sp = rdiv(cf.run_v * cf.throw_move * imin(L, 1000), 100 * 1000);
            scale_to(a.mx, a.my, sp, tvx, tvy);
        }
        i64 dvx = tvx - mvx, dvy = tvy - mvy;
        cap_len(dvx, dvy, cf.acc);
        mvx += dvx; mvy += dvy;
        move_body(mg.pmap(now + j).m(), cf.body_r, mx, my, mvx, mvy);
        if (enFly[j]) {
            const double d2 = segOriginSq(enSegs[j].a - p0, enSegs[j].b - V2{double(mx), double(my)});
            if (d2 <= (mg.hitRad + 40.0) * (mg.hitRad + 40.0)) return true;  // hit during throw windup!
        }
    }

    // Check first flight step (tPre) of our dart: if it clashes within hitRad + 110mm of our body -> suicide!
    const V2 relPt{double(mx), double(my)};
    const V2 d1 = relPt + dir * double(cf.dart_v);
    if (tPre < 7 && enFly[tPre]) {
        const double sep = std::sqrt(segOriginSq(relPt - enSegs[tPre].a, d1 - enSegs[tPre].b));
        if (sep <= mg.clashRad + 60.0) {
            // Check if enemy dart truncated segment still enters our hitRad!
            const double dEnToMe = std::sqrt(segOriginSq(enSegs[tPre].a - relPt, enSegs[tPre].b - relPt));
            if (dEnToMe <= mg.hitRad + 110.0) return true;
        }
    }
    return false;
}

template <typename NetEngine>
struct Hyp3Agent {
    V3Config v3;
    MapGeom mg;
    Tracker trMe;
    int seat = 0, opp = 1;
    bool inited = false;
    uint64_t rngState = 0x9E3779B97F4A7C15ULL;
    // Separate V3 0-lag tracking so V2 neural obs stays 100.00% bit-identical to s3_ema600!
    i64 v3PrevMyDSt = D_HAND;
    i64 v3PrevMyPSt = S_FREE;
    V2  v3PrevMyDP{};
    int v3RecallBlocks = 0;
    int v3InfClashUntil = -1;

    void init(const GameInfo& gi) {
        mg.init(gi.M(), gi.cfg);
        seat = gi.seat; opp = 1 - seat;
        trMe.reset(gi, opp);
        v3PrevMyDSt = D_HAND; v3PrevMyPSt = S_FREE; v3PrevMyDP = {};
        v3RecallBlocks = 0; v3InfClashUntil = -1;
        auto& eng = NetEngine::engine(); (void)eng;
        rngState = uint64_t(gi.M().nx * 131 + gi.M().ny) * 0xBF58476D1CE4E5B9ULL +
                   uint64_t(seat + 1) * 0x9E3779B97F4A7C15ULL +
                   uint64_t(gi.M().at(gi.M().nx / 2, gi.M().ny / 2) + 7) * 0x94D049BB133111EBULL;
        inited = true;
    }

    double nextRand01() {
        rngState ^= rngState >> 12;
        rngState ^= rngState << 25;
        rngState ^= rngState >> 27;
        return double((rngState * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / double(1ULL << 53));
    }

    Action decide(const Obs& o) {
        if (!inited || o.t == 0) init(info());

        const int now = int(o.t);
        const int lag = std::min(now, int(mg.cf.delay));
        const Player& me = o.me();
        const Dart& myD = o.d[seat];
        const Player& enRaw = o.p[opp];
        const Dart& enD = o.d[opp];

        // Update independent 0-lag V3 trackers BEFORE updating trMe
        // Catches BOTH same-tick D_RISE->D_GROUND AND tick+1 D_CALL->D_GROUND recall blocks (e.g. #2 最弱陪练 15-block loop)!
        if ((v3PrevMyDSt == D_RISE && myD.st == D_GROUND && v3PrevMyPSt == S_RECALL && me.st == S_FREE) ||
            (v3PrevMyDSt == D_CALL && myD.st == D_GROUND && mg.cf.recall_wall)) {
            ++v3RecallBlocks;
        } else if (dart_flying(v3PrevMyDSt) && myD.st == D_GROUND) {
            const V2 curD{double(myD.x), double(myD.y)};
            const bool nearWall = circle_hits_wall(mg.pmap(now).m(), mg.cf.dart_r + 140, myD.x, myD.y);
            if (!nearWall && !mg.hasWall(v3PrevMyDP, curD, now)) {
                v3InfClashUntil = now + lag + 2;
            }
        }
        v3PrevMyDSt = myD.st;
        v3PrevMyPSt = me.st;
        v3PrevMyDP = {double(myD.x), double(myD.y)};

        trMe.update(mg, now, me, myD, enRaw, enD, lag, v3.v2Compat != 0);

        // =========================================================================
        // RULE 2 (Safe First): Continuous-Aim Guaranteed Lethal Slash / Pit-Kick
        // (Only fires vs truly locked or unarmed inescapable enemies, with !hitBefore!)
        // =========================================================================
        if (v3.enableLethalMelee) {
            Action killAct{};
            if (tryGuaranteedLethalMelee(mg, trMe, me, myD, enRaw, enD, now, lag, killAct)) {
                return killAct;
            }
        }

        // =========================================================================
        // NEURAL CORE: Hyperion-V2 Z2-Equivariant ResMLP (100% bit-exact v2Compat!)
        // =========================================================================
        float obsMe[OBS_DIM], outMe[OUT_DIM]{};
        FrameCtx ctxMe{};
        extractObs(mg, trMe, me, myD, enRaw, enD, now, obsMe, ctxMe, false, v3.v2Compat != 0);
        auto& eng = NetEngine::engine();
        eng.evalRoot(obsMe, outMe);

        // =========================================================================
        // RULE 1 (Smart Zero-Whiff Block): Deny D_RISE / D_CALL unconditionally;
        // block flying D_OUT / D_BACK when NN's chosen walk cannot dodge cleanly or would burn DASH!
        // =========================================================================
        if (v3.enableExactBlock) {
            const int nnMv = argmax_masked(outMe + 0, ctxMe.mvMask, N_MOVE);
            const int nnAc = argmax_masked(outMe + 17, ctxMe.acMask, N_ACT);
            const bool walkTight = (nnMv == 0) ? true : (obsMe[208 + (nnMv - 1)] < 0.08f);
            const bool needSave = walkTight || (nnAc == A_DASH);
            Action blkAct{};
            if (tryExactZeroWhiffBlock(mg, trMe, me, myD, enRaw, enD, now, lag, v3InfClashUntil, needSave, blkAct)) {
                return blkAct;
            }
        }

        // =========================================================================
        // RULE 4: Online In-Match Opponent Style Adaptation (Soft Trust-Region!)
        // =========================================================================
        double effMoveTemp = 0.0;
        if (v3.enableStyleAdapt) {
            const Config& cf = mg.cf;
            const V2 myDP{double(myD.x), double(myD.y)};
            const double enToMyD = (ctxMe.enEst - myDP).len();
            const int totEnBlocks = trMe.enBlocks + v3RecallBlocks;

            // 4A. Anti-Extreme-Camper: exact 0-lag D_RISE/D_CALL recall-block detector!
            // 1st block -> strong logit suppression; >=2 blocks while enemy still camps myD -> HARD-MASK A_RECALL (0 infinite loops!)
            if (v3RecallBlocks >= 1) {
                const bool enCamping = (enD.st == D_HAND) &&
                                       (enToMyD <= double(cf.slash_reach) + double(cf.run_v) * double(cf.recall_pre));
                if (enCamping && ctxMe.acMask[A_RECALL]) {
                    if (v3RecallBlocks >= 2) {
                        ctxMe.acMask[A_RECALL] = 0;
                    } else {
                        outMe[17 + A_RECALL] -= float(4.5 + v3.blockPenaltyK);
                    }
                }
            }

            // 4B. Anti-Counter-Clasher / Patient Second-Thrower Discipline
            if (v3.clashThrowPen > 0.01) {
                const bool isPassiveClasher = (trMe.enClashes >= 1) ||
                                              (now >= 80 && trMe.enThrows == 0 && trMe.emaDist < 5800.0 && enD.st == D_HAND);
                if (isPassiveClasher && myD.st == D_HAND && enD.st == D_HAND &&
                    enRaw.st == S_FREE && ctxMe.dist > 2800.0 && ctxMe.dist < 5800.0 &&
                    ctxMe.acMask[A_THROW]) {
                    float maxTI = 0.0f;
                    for (int i = 0; i < 16; ++i) if (obsMe[224 + i] > maxTI) maxTI = obsMe[224 + i];
                    const int enLW = mg.pmap(now).sampleLatest(mg.pmap(now).latestWalk, ctxMe.enEst);
                    const bool enColTrapped = (enLW < NEVER_COL && enLW - now < 28);
                    if (maxTI < 0.78f && !enColTrapped) {
                        const float pen = float(trMe.enClashes >= 1 ? v3.clashThrowPen * 1.35 : v3.clashThrowPen * 0.75);
                        outMe[17 + A_THROW] -= pen;
                    }
                }
            }

            // 4C. Anti-Search / Anti-Lead-Sniper Pre-Throw Safe Nash Juke:
            // ONLY mix movement BEFORE opponent throws (when enemy is armed & aiming at mid-range)!
            // The instant a dart is flying (anyEnFly), switch to 100% CRISP deterministic evasion!
            const bool anyEnFly = (obsMe[93] > 0.5f || obsMe[110] > 0.5f);
            const bool preThrowZone = (!anyEnFly && enD.st == D_HAND && ctxMe.dist > 2000.0 && ctxMe.dist < 6800.0);
            const bool isLeadSniper = (trMe.enThrows >= 1 || trMe.enDashes >= 2);
            if (ctxMe.canMove && preThrowZone) {
                effMoveTemp = isLeadSniper ? v3.sniperMoveTemp : v3.baseMoveTemp;
            }
        }

        // Decode primary NN action (with safe move mixing if enabled)
        int mv = argmax_masked(outMe + 0, ctxMe.mvMask, N_MOVE);
        if (effMoveTemp > 0.01 && ctxMe.canMove) {
            uint8_t safeMvMask[N_MOVE]{};
            int nSafe = 0;
            for (int k = 0; k < N_MOVE; ++k) {
                if (!ctxMe.mvMask[k]) continue;
                // Only mix across directions with positive walkSafeClear (never mix into a pit or flying dart!)
                const bool clrOk = (k == 0) ? true : (obsMe[208 + (k - 1)] > 0.08f);
                if (clrOk) { safeMvMask[k] = 1; ++nSafe; }
            }
            if (nSafe >= 2) {
                double pm[N_MOVE], lm[N_MOVE];
                softmax_masked(outMe + 0, safeMvMask, N_MOVE, effMoveTemp, pm, lm);
                if (safeMvMask[mv] && pm[mv] < 0.78) {
                    const double u = nextRand01();
                    double acc = 0.0;
                    for (int k = 0; k < N_MOVE; ++k) {
                        if (!safeMvMask[k]) continue;
                        acc += pm[k];
                        if (u <= acc) { mv = k; break; }
                    }
                }
            }
        }

        int ac = argmax_masked(outMe + 17, ctxMe.acMask, N_ACT);
        int th = argmax_masked(outMe + 22, nullptr,      N_THROW360);
        int ml = argmax_masked(outMe + 54, nullptr,      N_MELEE360);
        int da = argmax_masked(outMe + 70, ctxMe.daMask, N_DASH360);
        Action chosen = decodeAction(mg, ctxMe, mv, ac, th, ml, da);

        // =========================================================================
        // RULE 3B: Suicidal Point-Blank Clash Veto (myDdist <= hitRad + 110mm)
        // =========================================================================
        if (v3.enableClashVeto && chosen.act == A_THROW &&
            isSuicidalPointBlankClash(mg, trMe, me, myD, enRaw, enD, now, lag, chosen)) {
            uint8_t altAc[N_ACT]{};
            for (int i = 0; i < N_ACT; ++i) altAc[i] = ctxMe.acMask[i];
            altAc[A_THROW] = 0;
            ac = argmax_masked(outMe + 17, altAc, N_ACT);
            chosen = decodeAction(mg, ctxMe, mv, ac, th, ml, da);
        }

        // =========================================================================
        // RULE 3A: Zero-Distortion Exact Braking-Viability Pit-Suicide Veto
        // =========================================================================
        if (v3.enablePitVeto && !isActionPitSafe(mg, me, myD, now, chosen)) {
            // 1. If chosen was DASH, first try best pit-safe DASH (if dash was strongly preferred), else best pit-safe walk!
            bool found = false;
            Action bestAlt = chosen;
            float bestScore = -1e30f;

            // Search all legal A_NONE moves (ranked by NN move logit + safe dart clearance)
            for (int k = 0; k < N_MOVE; ++k) {
                if (!ctxMe.mvMask[k]) continue;
                Action cand = decodeAction(mg, ctxMe, k, A_NONE, th, ml, da);
                if (!isActionPitSafe(mg, me, myD, now, cand)) continue;
                float sc = outMe[k] + outMe[17 + A_NONE];
                if (k > 0 && obsMe[208 + (k - 1)] < -0.1f) sc -= 3.0f;  // avoid walking into flying dart
                if (sc > bestScore) { bestScore = sc; bestAlt = cand; found = true; }
            }
            // Also search all legal A_DASH directions (critical when trapped on a collapsing island!)
            if (ctxMe.acMask[A_DASH]) {
                for (int k = 0; k < N_DASH360; ++k) {
                    if (!ctxMe.daMask[k]) continue;
                    Action cand = decodeAction(mg, ctxMe, mv, A_DASH, th, ml, k);
                    if (!isActionPitSafe(mg, me, myD, now, cand)) continue;
                    float sc = outMe[70 + k] + outMe[17 + A_DASH];
                    if (obsMe[144 + k] < -0.1f) sc -= 3.0f;
                    if (sc > bestScore) { bestScore = sc; bestAlt = cand; found = true; }
                }
            }
            if (found) chosen = bestAlt;
        }

        return chosen;
    }
};

}  // namespace hyp3
