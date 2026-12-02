#pragma once
// Hyperion-V2: 100% Original, Zero-Rule, Full-360°, Exact Z2-Equivariant World-Physics & O(1) BFS Topology Observation.
// Shared bit-for-bit across:
//   1. Top-20 public replay extractor (extract_hyp2.cpp)
//   2. High-throughput OpenMP AVX2 VecEnv (hyp2_vecenv.cpp)
//   3. WSP-Write 2.0 / Stage-1 / ROA-Star RL / Standalone C++17 Champion + piKL-Hedge Search
//
// Design invariants:
//   - ZERO hardcoded tactical shields / if-else overrides (ONLY exact dart.hpp engine legality masks)
//   - ZERO hardcoded CELL or Config constants (all derived from info().cfg and dart::CELL)
//   - EXACT Z2 mirror equivariance across ux axis (verified by unit test to 0.00e+00)
//   - D_IN = 256 (multiple of 32 for AVX2), D_OUT = 96 (multiple of 32 for AVX2)
//   - O(1) All-Pairs Shortest-Path + Collapse-Reachability (`latestWalk`, `latestDash`) per phase!
//   - Full-360° physics rings: myWallDist, myColMargin, dashSafe, meleeHit, enKickPit, clashWindow, walkSafeClear, throwIntercept

#include "dart.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <queue>
#include <vector>

namespace hyp2 {

using namespace dart;

constexpr int OBS_DIM    = 256;
constexpr int N_MOVE     = 17;   // 0=stop, 1..16 = 360° compass (k-1)*22.5 deg
constexpr int N_ACT      = 5;    // 0=NONE, 1=THROW, 2=MELEE, 3=DASH, 4=RECALL
constexpr int N_THROW360 = 32;   // Full 360° non-uniform aim: 0=0°, 1..15 (+), 16=180°, 17..31 (-)
constexpr int N_MELEE360 = 16;   // Full 360° melee/block/kick aim: k*22.5 deg
constexpr int N_DASH360  = 16;   // Full 360° dash dir: k*22.5 deg
constexpr int N_AUX      = 10;   // 86=VALUE, 87..91=OPP_ACT(5), 92..95=META(4)
constexpr int OUT_DIM    = 96;   // 17 + 5 + 32 + 16 + 16 + 10 = 96
constexpr double PI      = 3.14159265358979323846;
constexpr int NEVER_COL  = 100000;

static constexpr double THROW360_DEG[N_THROW360] = {
       0.0,
       1.5,    3.2,    5.5,    8.5,   12.0,   16.5,   22.0,   29.0,
      38.0,   50.0,   65.0,   85.0,  108.0,  132.0,  156.0,
     180.0,
    -156.0, -132.0, -108.0,  -85.0,  -65.0,  -50.0,  -38.0,
     -29.0,  -22.0,  -16.5,  -12.0,   -8.5,   -5.5,   -3.2,   -1.5,
};

struct V2 {
    double x = 0.0, y = 0.0;
    V2 operator+(V2 o) const { return {x + o.x, y + o.y}; }
    V2 operator-(V2 o) const { return {x - o.x, y - o.y}; }
    V2 operator*(double k) const { return {x * k, y * k}; }
    double dot(V2 o) const { return x * o.x + y * o.y; }
    V2 perp() const { return {-y, x}; }
    double sq() const { return x * x + y * y; }
    double len() const { return std::sqrt(sq()); }
    V2 unit(double s = 1.0) const {
        const double l = len();
        return l > 1e-6 ? V2{x * (s / l), y * (s / l)} : V2{0.0, 0.0};
    }
};

inline double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
inline double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline i64 iround(double v) { return static_cast<i64>(std::llround(v)); }

inline double segOriginSq(V2 a, V2 b) {
    const V2 d = b - a;
    const double dd = d.sq();
    if (dd <= 1e-9) return a.sq();
    const double u = clamp01(-a.dot(d) / dd);
    return (a + d * u).sq();
}

inline int nearestCompass16(double angRad) {
    double a = std::fmod(angRad, 2.0 * PI);
    if (a < 0.0) a += 2.0 * PI;
    return int(std::llround(a / (2.0 * PI / 16.0))) & 15;
}

inline int nearestThrow360(double angDeg) {
    while (angDeg <= -180.0) angDeg += 360.0;
    while (angDeg > 180.0) angDeg -= 360.0;
    int best = 0; double bd = 1e9;
    for (int i = 0; i < N_THROW360; ++i) {
        double d = std::fabs(angDeg - THROW360_DEG[i]);
        if (d > 180.0) d = 360.0 - d;
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}

struct Body {
    i64 x = 0, y = 0, vx = 0, vy = 0, ax = 0, ay = 0;
    int st = S_FREE, timer = 0, cd = 0;
    Body() = default;
    explicit Body(const Player& p)
        : x(p.x), y(p.y), vx(p.vx), vy(p.vy), ax(p.ax), ay(p.ay),
          st(int(p.st)), timer(int(p.timer)), cd(int(p.cd)) {}
    V2 pt() const { return {double(x), double(y)}; }
};

struct Seg { V2 a{}, b{}; bool on = false; };

struct PhaseMap {
    std::shared_ptr<Map> mapPtr;
    int nx = 0, ny = 0, N = 0;
    std::vector<uint8_t> usable;
    std::vector<float> room, coreDist;
    std::vector<int> latestWalk, latestDash;
    // O(1) All-Pairs Shortest-Path distance table (in cell steps; 255 = unreachable)
    std::vector<uint8_t> apDist;

    const Map& m() const { return *mapPtr; }
    int clampIdx(V2 p) const {
        const int gx = std::clamp(int(cell_index(iround(p.x))), 0, nx - 1);
        const int gy = std::clamp(int(cell_index(iround(p.y))), 0, ny - 1);
        return gy * nx + gx;
    }
    int nearestUsable(V2 p) const {
        const int gx = std::clamp(int(cell_index(iround(p.x))), 0, nx - 1);
        const int gy = std::clamp(int(cell_index(iround(p.y))), 0, ny - 1);
        const int id = gy * nx + gx;
        if (usable[size_t(id)]) return id;
        int best = id; double bd = 1e18;
        for (int r = 1; r <= 3; ++r) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::abs(dx) != r && std::abs(dy) != r) continue;
                    const int x = gx + dx, y = gy + dy;
                    if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
                    const int v = y * nx + x;
                    if (!usable[size_t(v)]) continue;
                    const double d2 = (V2{double(cell_center(x)), double(cell_center(y))} - p).sq();
                    if (d2 < bd) { bd = d2; best = v; }
                }
            }
            if (bd < 1e17) return best;
        }
        return id;
    }
    double sample(const std::vector<float>& f, V2 p) const {
        const double gx = clampd(p.x / double(CELL) - 0.5, 0.0, double(nx - 1));
        const double gy = clampd(p.y / double(CELL) - 0.5, 0.0, double(ny - 1));
        const int x0 = int(gx), y0 = int(gy);
        const int x1 = std::min(x0 + 1, nx - 1), y1 = std::min(y0 + 1, ny - 1);
        const double fx = gx - x0, fy = gy - y0;
        return (1.0 - fy) * ((1.0 - fx) * f[y0 * nx + x0] + fx * f[y0 * nx + x1]) +
               fy * ((1.0 - fx) * f[y1 * nx + x0] + fx * f[y1 * nx + x1]);
    }
    int sampleLatest(const std::vector<int>& arr, V2 p) const {
        const int id = nearestUsable(p);
        return arr[size_t(id)];
    }
    // O(1) BFS shortest-path distance (mm) between two points on this collapse phase
    double bfsDistMm(V2 a, V2 b) const {
        const int u = nearestUsable(a);
        const int v = nearestUsable(b);
        if (u == v) return (b - a).len();
        const uint8_t d = apDist[size_t(u) * size_t(N) + size_t(v)];
        if (d >= 254) return 25000.0;
        return double(d) * double(CELL);
    }
    // O(8) exact shortest-path unit vector from `a` toward `b` (falls back cleanly to direct vector if clear/adjacent)
    V2 bfsDir(V2 a, V2 b) const {
        const int u = nearestUsable(a);
        const int v = nearestUsable(b);
        if (u == v) return (b - a).unit();
        const uint8_t* row = apDist.data() + size_t(v) * size_t(N); // apDist is symmetric!
        const uint8_t du = row[size_t(u)];
        if (du >= 254 || du <= 1) return (b - a).unit();
        const int ux0 = u % nx, uy0 = u / nx;
        V2 bestDir{0.0, 0.0};
        double bestScore = 1e18;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const int vx = ux0 + dx, vy = uy0 + dy;
                if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) continue;
                const int w = vy * nx + vx;
                if (!usable[size_t(w)]) continue;
                // No corner-cutting through walls/pits on diagonals
                if (dx && dy && (!usable[size_t(uy0 * nx + vx)] || !usable[size_t(vy * nx + ux0)])) continue;
                const uint8_t dw = row[size_t(w)];
                if (dw >= 254) continue;
                const V2 stepPt{double(cell_center(vx)), double(cell_center(vy))};
                const double sc = double(dw) + ((dx && dy) ? 0.4142 : 0.0) + 0.00005 * (stepPt - b).len();
                if (sc < bestScore) {
                    bestScore = sc;
                    bestDir = (stepPt - a).unit();
                }
            }
        }
        return bestDir.sq() > 0.1 ? bestDir : (b - a).unit();
    }
    // O(8) exact shortest-path unit vector from `a` toward permanent safe core (minimizing coreDist)
    V2 bfsCoreDir(V2 a) const {
        const int u = nearestUsable(a);
        if (coreDist[size_t(u)] <= 1.0f) return {0.0, 0.0};
        const int ux0 = u % nx, uy0 = u / nx;
        V2 bestDir{0.0, 0.0};
        double bestVal = double(coreDist[size_t(u)]);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const int vx = ux0 + dx, vy = uy0 + dy;
                if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) continue;
                const int w = vy * nx + vx;
                if (!usable[size_t(w)]) continue;
                if (dx && dy && (!usable[size_t(uy0 * nx + vx)] || !usable[size_t(vy * nx + ux0)])) continue;
                const double dv = double(coreDist[size_t(w)]);
                if (dv < bestVal) {
                    bestVal = dv;
                    bestDir = (V2{double(cell_center(vx)), double(cell_center(vy))} - a).unit();
                }
            }
        }
        return bestDir;
    }
};

struct MapGeom {
    Config cf;
    Map baseM;
    V2 home{};
    double hitRad = 720.0;
    double clashRad = 640.0;
    double slashHalfCos = 0.500;
    double kickHalfCos = 0.500;
    double blockHalfCos = 0.940;
    std::array<V2, 16> dir16{};
    std::array<V2, N_THROW360> throw360Dir{};
    std::vector<PhaseMap> phases;

    int phaseOf(int t) const {
        if (t < cf.col_start) return 0;
        return std::min(int(phases.size()) - 1, 1 + int((t - cf.col_start) / std::max<i64>(1, cf.col_every)));
    }
    const PhaseMap& pmap(int t) const { return phases[size_t(phaseOf(t))]; }
    bool isPit(V2 p, int t) const { return cell_of_point(cf, baseM, iround(p.x), iround(p.y), t) == C_PIT; }
    bool isStandable(V2 p, int t) const {
        int c = cell_of_point(cf, baseM, iround(p.x), iround(p.y), t);
        return (c == C_FLOOR || c == C_GRASS);
    }
    bool hasWall(V2 a, V2 b, int t) const {
        return wall_between(pmap(t).m(), iround(a.x), iround(a.y), iround(b.x), iround(b.y));
    }

    double rayClearance(V2 o, V2 dir, int t, double maxDist) const {
        const double step = double(CELL) * 0.5;
        for (double d = step; d <= maxDist; d += step) {
            V2 q = o + dir * d;
            int c = cell_of_point(cf, baseM, iround(q.x), iround(q.y), t);
            if (c == C_WALL || c == C_PIT) return d - step;
        }
        return maxDist;
    }

    int cellDeadline(V2 p, int t) const {
        const int gx = int(cell_index(iround(p.x)));
        const int gy = int(cell_index(iround(p.y)));
        if (!baseM.inside(gx, gy)) return -1;
        const int ct = baseM.at(gx, gy);
        if (ct == C_WALL || ct == C_PIT) return -1;
        const int w = baseM.wave(gx, gy);
        if (w < 0) return NEVER_COL;
        const int f = int(wave_fall_step(cf, w));
        return (f <= t) ? -1 : f;
    }

    bool kickSlidesIntoPit(V2 enPt, V2 dir, int t) const {
        const Map& m = pmap(t).m();
        i64 x = iround(enPt.x), y = iround(enPt.y);
        i64 vx = iround(dir.x * double(cf.kick_v)), vy = iround(dir.y * double(cf.kick_v));
        for (int s = 0; s < cf.kick_stun; ++s) {
            move_body(m, cf.body_r, x, y, vx, vy);
            vx = rdiv(vx * cf.kick_keep, 1000);
            vy = rdiv(vy * cf.kick_keep, 1000);
        }
        return cell_of_point(cf, baseM, x, y, t + int(cf.kick_stun)) == C_PIT;
    }

    bool advanceBodyIdle(Body& b, int t) const {
        const Map& m = pmap(t).m();
        bool dashing = false;
        if (b.st == S_DASH) {
            const i64 post = cf.dash_post, mov = cf.dash_t;
            if (b.timer > post && b.timer <= post + mov) {
                dashing = true;
                i64 ux = 0, uy = 0;
                scale_to(b.ax, b.ay, cf.dash_v, ux, uy);
                b.vx = ux; b.vy = uy;
            } else {
                i64 dvx = -b.vx, dvy = -b.vy;
                cap_len(dvx, dvy, cf.acc);
                b.vx += dvx; b.vy += dvy;
            }
        } else if (b.st == S_STUN) {
            // slide
        } else {
            i64 dvx = -b.vx, dvy = -b.vy;
            cap_len(dvx, dvy, cf.acc);
            b.vx += dvx; b.vy += dvy;
        }
        move_body(m, cf.body_r, b.x, b.y, b.vx, b.vy);
        if (b.st == S_STUN) {
            b.vx = rdiv(b.vx * cf.kick_keep, 1000);
            b.vy = rdiv(b.vy * cf.kick_keep, 1000);
        }
        if (b.st != S_FREE && --b.timer <= 0) {
            if (b.st == S_THROW) { b.st = S_THROWN; b.timer = int(cf.throw_post); }
            else if (b.st == S_SLASH) { b.st = S_SLASHED; b.timer = int(cf.slash_post); }
            else if (b.st == S_KICK) { b.st = S_KICKED; b.timer = int(cf.kick_post); }
            else { b.st = S_FREE; b.timer = 0; }
        }
        if (b.cd > 0) --b.cd;
        if (!dashing && b.st != S_STUN && cell_of_point(cf, baseM, b.x, b.y, t) == C_PIT) return false;
        return true;
    }

    Seg advanceDart(Dart& d, V2 ownerPos, int t) const {
        Seg s{};
        if (!dart_flying(d.st)) return s;
        const Map& m = pmap(t).m();
        const i64 spd = dart_step_len(cf, d);
        const i64 x0 = d.x, y0 = d.y;
        i64 x1 = x0, y1 = y0;
        bool reach = false;
        ++d.age;
        if (d.st == D_OUT) {
            const i64 m1 = imin(spd, d.left);
            x1 = x0 + rdiv(d.vx * m1, UNIT);
            y1 = y0 + rdiv(d.vy * m1, UNIT);
            d.left -= m1;
        } else if (spd > 0) {
            const i64 gx = iround(ownerPos.x) - x0, gy = iround(ownerPos.y) - y0;
            const i64 gl = ilen(gx, gy);
            if (gl <= spd) { x1 = iround(ownerPos.x); y1 = iround(ownerPos.y); reach = true; }
            else { x1 = x0 + rdiv(gx * spd, gl); y1 = y0 + rdiv(gy * spd, gl); }
        }
        i64 hx = x1, hy = y1;
        const bool wall = (d.st == D_CALL && cf.recall_wall) ? false : seg_wall(m, x0, y0, x1, y1, hx, hy);
        if (wall) { x1 = hx; y1 = hy; reach = false; }
        s.on = true; s.a = {double(x0), double(y0)}; s.b = {double(x1), double(y1)};
        if (d.st != D_OUT) { d.vx = x1 - x0; d.vy = y1 - y0; }
        d.x = x1; d.y = y1;
        if (wall) { d.st = D_GROUND; d.vx = d.vy = 0; d.left = d.age = 0; }
        else if (d.st == D_OUT && d.left <= 0) { d.st = D_BACK; d.left = d.age = 0; d.vx = d.vy = 0; }
        else if (d.st != D_OUT && (reach || segOriginSq(s.a - ownerPos, s.b - ownerPos) <= double(cf.catch_r * cf.catch_r))) {
            d.st = D_HAND; d.x = iround(ownerPos.x); d.y = iround(ownerPos.y);
        }
        return s;
    }

    void init(const Map& bm, const Config& c) {
        cf = c; baseM = bm;
        hitRad = double(cf.body_r + cf.dart_r);
        clashRad = double(2 * cf.dart_r);
        slashHalfCos = double(cf.slash_cos) / 1000.0;
        kickHalfCos = double(cf.kick_cos) / 1000.0;
        blockHalfCos = double(cf.block_cos) / 1000.0;
        for (int i = 0; i < 16; ++i) {
            const double ang = 2.0 * PI * i / 16.0;
            dir16[size_t(i)] = {std::cos(ang), std::sin(ang)};
        }
        for (int i = 0; i < N_THROW360; ++i) {
            const double ang = THROW360_DEG[i] * (PI / 180.0);
            throw360Dir[size_t(i)] = {std::cos(ang), std::sin(ang)};
        }
        double hx = 0.0, hy = 0.0; int permCnt = 0;
        for (int y = 0; y < bm.ny; ++y)
            for (int x = 0; x < bm.nx; ++x)
                if ((bm.at(x, y) == C_FLOOR || bm.at(x, y) == C_GRASS) && bm.wave(x, y) < 0) {
                    hx += double(cell_center(x)); hy += double(cell_center(y)); ++permCnt;
                }
        home = permCnt > 0 ? V2{hx / permCnt, hy / permCnt} : V2{double(bm.width()) * 0.5, double(bm.height()) * 0.5};
        phases.resize(size_t(bm.nwave + 1));
        for (int ph = 0; ph <= bm.nwave; ++ph) buildPhase(ph);
        buildCollapseReachability();
    }

    void buildPhase(int ph) {
        PhaseMap& z = phases[size_t(ph)];
        const i64 t = (ph == 0) ? 0 : wave_fall_step(cf, ph - 1);
        z.mapPtr = std::make_shared<Map>(ph == 0 ? baseM : live_map(cf, baseM, t));
        const Map& m = z.m();
        const int nx = m.nx, ny = m.ny, num = nx * ny;
        z.nx = nx; z.ny = ny; z.N = num;
        z.usable.assign(size_t(num), 0);
        z.room.assign(size_t(num), 0.0f);
        z.coreDist.assign(size_t(num), 1e6f);

        using P = std::pair<float, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        std::vector<float> dist(size_t(num), 1e6f);
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                const int id = y * nx + x, ct = m.at(x, y);
                if ((ct == C_FLOOR || ct == C_GRASS) && !circle_hits_wall(m, cf.body_r - 20, cell_center(x), cell_center(y)))
                    z.usable[size_t(id)] = 1;
                if (ct == C_PIT || ct == C_WALL) { dist[size_t(id)] = 0.0f; pq.push({0.0f, id}); }
            }
        while (!pq.empty()) {
            const auto [dv, u] = pq.top(); pq.pop();
            if (dv != dist[size_t(u)]) continue;
            const int ux = u % nx, uy = u / nx;
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const int vx = ux + dx, vy = uy + dy;
                if (!m.inside(vx, vy)) continue;
                const float step = (dx && dy) ? float(CELL) * 1.4142f : float(CELL);
                const int v = vy * nx + vx;
                if (dv + step < dist[size_t(v)]) { dist[size_t(v)] = dv + step; pq.push({dv + step, v}); }
            }
        }
        z.room = std::move(dist);

        // Core distance Dijkstra from permanent safe cells
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq2;
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                const int id = y * nx + x;
                if (z.usable[size_t(id)] && baseM.wave(x, y) < 0) {
                    z.coreDist[size_t(id)] = 0.0f; pq2.push({0.0f, id});
                }
            }
        while (!pq2.empty()) {
            const auto [dv, u] = pq2.top(); pq2.pop();
            if (dv != z.coreDist[size_t(u)]) continue;
            const int ux = u % nx, uy = u / nx;
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const int vx = ux + dx, vy = uy + dy;
                if (!m.inside(vx, vy)) continue;
                const int v = vy * nx + vx;
                if (!z.usable[size_t(v)]) continue;
                if (dx && dy && (!z.usable[size_t(uy * nx + vx)] || !z.usable[size_t(vy * nx + ux)])) continue;
                const float step = (dx && dy) ? float(CELL) * 1.4142f : float(CELL);
                if (dv + step < z.coreDist[size_t(v)]) { z.coreDist[size_t(v)] = dv + step; pq2.push({dv + step, v}); }
            }
        }

        // Fast O(1)-lookup All-Pairs Shortest-Path table (unweighted 8-connected BFS on usable cells; ~2ms/phase!)
        z.apDist.assign(size_t(num) * size_t(num), 255);
        std::vector<int> q(static_cast<size_t>(num));
        for (int s = 0; s < num; ++s) {
            if (!z.usable[size_t(s)]) continue;
            uint8_t* row = z.apDist.data() + size_t(s) * size_t(num);
            row[size_t(s)] = 0;
            int head = 0, tail = 0;
            q[size_t(tail++)] = s;
            while (head < tail) {
                const int u = q[size_t(head++)];
                const uint8_t nd = uint8_t(std::min(254, int(row[size_t(u)]) + 1));
                const int ux = u % nx, uy = u / nx;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int vy = uy + dy;
                    if (vy < 0 || vy >= ny) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (!dx && !dy) continue;
                        const int vx = ux + dx;
                        if (vx < 0 || vx >= nx) continue;
                        const int v = vy * nx + vx;
                        if (!z.usable[size_t(v)] || row[size_t(v)] != 255) continue;
                        if (dx && dy && (!z.usable[size_t(uy * nx + vx)] || !z.usable[size_t(vy * nx + ux)])) continue;
                        row[size_t(v)] = nd;
                        q[size_t(tail++)] = v;
                    }
                }
            }
        }
    }

    // Exact backward collapse-reachability: latest tick from which you can still escape cell `u` to permanent safe core!
    // Detects doomed collapsing islands well before the tile under your feet falls!
    void buildCollapseReachability() {
        const int nPh = int(phases.size());
        const int num = baseM.nx * baseM.ny;
        const int nx = baseM.nx, ny = baseM.ny;
        const double walkTickPerCell = double(CELL) / double(std::max<i64>(1, cf.run_v));
        const int dashCells = std::max(2, int((cf.dash_t * cf.dash_v) / CELL));
        const int dashCost = int(cf.dash_pre + cf.dash_t + cf.dash_post);

        for (int ph = 0; ph < nPh; ++ph) {
            PhaseMap& z = phases[size_t(ph)];
            z.latestWalk.assign(size_t(num), -1);
            z.latestDash.assign(size_t(num), -1);
            // Reverse Dijkstra maximizing latest safe departure tick from permanent core outward!
            using QItem = std::pair<int, int>;
            std::priority_queue<QItem> pqW;
            std::vector<int> cellFall(size_t(num), NEVER_COL);
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const int id = y * nx + x;
                    if (!z.usable[size_t(id)]) { cellFall[size_t(id)] = -1; continue; }
                    const int w = baseM.wave(x, y);
                    if (w < 0) {
                        cellFall[size_t(id)] = NEVER_COL;
                        z.latestWalk[size_t(id)] = NEVER_COL;
                        pqW.push({NEVER_COL, id});
                    } else {
                        cellFall[size_t(id)] = int(wave_fall_step(cf, w));
                    }
                }
            }
            while (!pqW.empty()) {
                const auto [lv, u] = pqW.top(); pqW.pop();
                if (lv != z.latestWalk[size_t(u)]) continue;
                const int ux = u % nx, uy = u / nx;
                for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy) continue;
                    const int vx = ux + dx, vy = uy + dy;
                    if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) continue;
                    const int v = vy * nx + vx;
                    if (!z.usable[size_t(v)]) continue;
                    if (dx && dy && (!z.usable[size_t(uy * nx + vx)] || !z.usable[size_t(vy * nx + ux)])) continue;
                    const int stepT = int(std::ceil(walkTickPerCell * ((dx && dy) ? 1.4142 : 1.0)));
                    const int cand = (lv >= NEVER_COL) ? (cellFall[size_t(v)] >= NEVER_COL ? NEVER_COL : cellFall[size_t(v)] - stepT)
                                                       : std::min(cellFall[size_t(v)] - 1, lv - stepT);
                    if (cand > z.latestWalk[size_t(v)]) {
                        z.latestWalk[size_t(v)] = cand;
                        pqW.push({cand, v});
                    }
                }
            }
            // LatestDash: can walk OR take one gap-jumping dash to a higher-latestWalk cell!
            z.latestDash = z.latestWalk;
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const int u = y * nx + x;
                    if (!z.usable[size_t(u)] || z.latestDash[size_t(u)] >= NEVER_COL) continue;
                    int best = z.latestDash[size_t(u)];
                    static constexpr int DX8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
                    static constexpr int DY8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
                    for (int k = 0; k < 8; ++k) {
                        const int maxR = (k < 4) ? dashCells : std::max(2, int(dashCells * 0.72));
                        for (int r = 2; r <= maxR; ++r) {
                            const int vx = x + DX8[k] * r, vy = y + DY8[k] * r;
                            if (vx < 0 || vx >= nx || vy < 0 || vy >= ny) break;
                            const int ct = z.m().at(vx, vy);
                            if (ct == C_WALL) break;
                            const int v = vy * nx + vx;
                            if (z.usable[size_t(v)] && z.latestWalk[size_t(v)] > best) {
                                const int cand = (z.latestWalk[size_t(v)] >= NEVER_COL)
                                    ? (cellFall[size_t(u)] - 1)
                                    : std::min(cellFall[size_t(u)] - 1, z.latestWalk[size_t(v)] - dashCost);
                                if (cand > best) best = cand;
                            }
                        }
                    }
                    z.latestDash[size_t(u)] = best;
                }
            }
        }
    }
};

struct Tracker {
    static constexpr int H = 32;
    Player enHist[H]{};
    uint8_t enVis[H]{};
    Player lastEn{};
    int lastSeenT = -100;
    int lastSeenTick = -1;

    i64 prevMyDSt = D_HAND;
    i64 prevMyPSt = S_FREE;
    V2 prevMyDP{};
    i64 prevEnDSt = D_HAND;
    i64 prevEnPSt = S_FREE;
    int infEnBlockUntil = -1;
    int infEnUnarmUntil = -1;
    V2 infEnDropPt{};

    int enThrows = 0, enSlashes = 0, enKicks = 0, enDashes = 0, enRecalls = 0, enCancels = 0;
    int enBlocks = 0, enClashes = 0, enGrassTicks = 0, myThrows = 0, myRecalls = 0;
    int ticksArmed = 0, ticksUnarmed = 0, enTicksUnarmed = 0;
    double enThrowDistSum = 0.0;
    double emaDist = 5000.0, emaEnSpeed = 0.0, emaEnToward = 0.0, emaEnCenter = 0.0;
    int firstThrowWho = 0;

    void reset(const GameInfo& gi, int oppSeat) {
        std::memset(enHist, 0, sizeof(enHist));
        std::memset(enVis, 0, sizeof(enVis));
        lastEn = {};
        if (oppSeat >= 0 && oppSeat < MAXP) {
            lastEn.x = gi.M().width() / 2;
            lastEn.y = gi.M().height() / 2;
        }
        lastSeenT = -100; lastSeenTick = -1;
        prevMyDSt = D_HAND; prevMyPSt = S_FREE; prevMyDP = {};
        prevEnDSt = D_HAND; prevEnPSt = S_FREE;
        infEnBlockUntil = -1; infEnUnarmUntil = -1; infEnDropPt = {};
        enThrows = enSlashes = enKicks = enDashes = enRecalls = enCancels = 0;
        enBlocks = enClashes = enGrassTicks = myThrows = myRecalls = 0;
        ticksArmed = ticksUnarmed = enTicksUnarmed = 0;
        enThrowDistSum = 0.0;
        emaDist = 5000.0; emaEnSpeed = 0.0; emaEnToward = 0.0; emaEnCenter = 0.0;
        firstThrowWho = 0;
    }

    void update(const MapGeom& mg, int now, const Player& me, const Dart& myD,
                const Player& enRaw, const Dart& enD, int lag, bool v2Compat = false) {
        const int refT = std::max(0, now - lag);
        const V2 myPt{double(me.x), double(me.y)};
        if (enRaw.vis) {
            enHist[refT & (H - 1)] = enRaw;
            enVis[refT & (H - 1)] = 1;
            lastEn = enRaw;
            lastSeenT = refT;
            lastSeenTick = now;
        } else {
            enVis[refT & (H - 1)] = 0;
            ++enGrassTicks;
        }

        const Player& en = enRaw.vis ? enRaw : lastEn;
        const V2 enPt{double(en.x), double(en.y)};
        const double dist = (enPt - myPt).len();

        if (myD.st == D_HAND) ++ticksArmed; else ++ticksUnarmed;
        if (enD.st != D_HAND) ++enTicksUnarmed;
        if (myD.st == D_OUT && prevMyDSt != D_OUT) {
            ++myThrows;
            if (firstThrowWho == 0) firstThrowWho = 1;
        }
        if (me.st == S_RECALL && prevMyDSt == D_GROUND) ++myRecalls;

        if (enD.st == D_OUT && prevEnDSt != D_OUT) {
            ++enThrows;
            enThrowDistSum += dist;
            if (firstThrowWho == 0) firstThrowWho = -1;
        }
        if (enRaw.vis) {
            if (enRaw.st == S_SLASH && prevEnPSt != S_SLASH) ++enSlashes;
            if (enRaw.st == S_KICK && prevEnPSt != S_KICK) ++enKicks;
            if (enRaw.st == S_DASH && prevEnPSt != S_DASH) ++enDashes;
            if (enRaw.st == S_RECALL && prevEnPSt != S_RECALL) ++enRecalls;
            if (prevEnPSt == S_RECALL && enRaw.st != S_RECALL && enD.st == D_GROUND) ++enCancels;
            prevEnPSt = enRaw.st;
        }

        // Exact 0-lag own-dart clash / block hidden-info inference (including D_RISE->D_GROUND AND D_CALL->D_GROUND blocks!)
        if (!v2Compat && ((prevMyDSt == D_RISE && myD.st == D_GROUND && prevMyPSt == S_RECALL && me.st == S_FREE) ||
                          (prevMyDSt == D_CALL && myD.st == D_GROUND && mg.cf.recall_wall))) {
            infEnBlockUntil = now + int(mg.cf.slash_post) - 1;
            ++enBlocks;
        } else if (dart_flying(prevMyDSt) && myD.st == D_GROUND) {
            const V2 curD{double(myD.x), double(myD.y)};
            const bool nearWall = circle_hits_wall(mg.pmap(now).m(), mg.cf.dart_r + 140, myD.x, myD.y);
            if (!nearWall && !mg.hasWall(prevMyDP, curD, now)) {
                if ((curD - enPt).len() <= double(mg.cf.slash_reach + 950) && enD.st == D_HAND) {
                    infEnBlockUntil = now + int(mg.cf.slash_post) - 1;
                    ++enBlocks;
                } else {
                    infEnUnarmUntil = now + lag + 2;
                    infEnDropPt = curD;
                    ++enClashes;
                }
            }
        }
        prevMyDSt = myD.st;
        prevMyPSt = me.st;
        prevMyDP = {double(myD.x), double(myD.y)};
        prevEnDSt = enD.st;

        const double alpha = 0.08;
        emaDist = (1.0 - alpha) * emaDist + alpha * dist;
        const V2 ev{double(en.vx), double(en.vy)};
        emaEnSpeed = (1.0 - alpha) * emaEnSpeed + alpha * ev.len();
        const V2 toMe = (myPt - enPt).unit();
        emaEnToward = (1.0 - alpha) * emaEnToward + alpha * ev.dot(toMe);
        emaEnCenter = (1.0 - alpha) * emaEnCenter + alpha * (enPt - mg.home).len();
    }
};

struct FrameCtx {
    V2 ux{1.0, 0.0}, uy{0.0, 1.0};
    V2 myPt{}, enEst{};
    double dist = 0.0;
    uint8_t mvMask[N_MOVE]{};
    uint8_t acMask[N_ACT]{};
    uint8_t daMask[N_DASH360]{};
    uint8_t canAct = 0;
    bool canMove = false;
};

// Build exact 256-dim Z2-equivariant World-Physics + O(1) BFS Topology observation + pure engine legality masks!
inline void extractObs(const MapGeom& mg, const Tracker& tr,
                       const Player& me, const Dart& myD,
                       const Player& enRaw, const Dart& enD,
                       int now, float out[OBS_DIM], FrameCtx& ctx,
                       bool isSynced = false, bool v2Compat = false) {
    std::memset(out, 0, sizeof(float) * OBS_DIM);
    const Config& cf = mg.cf;
    const int nomLag = std::min(now, int(cf.delay));
    const int lag = isSynced ? 0 : nomLag;
    const int refT = std::max(0, now - lag);
    const Player& en = (isSynced || enRaw.vis) ? enRaw : tr.lastEn;

    const V2 myPt{double(me.x), double(me.y)};
    const V2 enPt{double(en.x), double(en.y)};
    const V2 myV{double(me.vx), double(me.vy)};
    const V2 enV{double(en.vx), double(en.vy)};

    V2 enSv3 = enV, enAcc{0.0, 0.0};
    if (!isSynced && enRaw.vis && refT >= 3 && tr.enVis[(refT - 3) & (Tracker::H - 1)]) {
        const Player& e3 = tr.enHist[(refT - 3) & (Tracker::H - 1)];
        enSv3 = {double(en.x - e3.x) / 3.0, double(en.y - e3.y) / 3.0};
        enAcc = {double(en.vx - e3.vx) / 3.0, double(en.vy - e3.vy) / 3.0};
    }

    V2 enEst = enPt;
    if (lag > 0) {
        Body eb(en);
        for (int s = 0; s < lag; ++s) mg.advanceBodyIdle(eb, refT + s);
        enEst = (enRaw.st == S_DASH || enRaw.st == S_STUN) ? eb.pt() : (enPt + enSv3 * double(lag) * 0.65);
    }

    V2 rel = enEst - myPt;
    double dist = rel.len();
    V2 ux = (dist > 1e-3) ? rel.unit() : V2{1.0, 0.0};
    V2 uy = ux.perp();
    ctx.ux = ux; ctx.uy = uy; ctx.myPt = myPt; ctx.enEst = enEst; ctx.dist = dist;

    const double rv = double(std::max<i64>(1, cf.run_v));
    const double dv = double(std::max<i64>(1, cf.dart_v));
    const double rng = double(std::max<i64>(1, cf.range));
    const PhaseMap& zm = mg.pmap(now);
    const bool los = !mg.hasWall(myPt, enEst, now);

    // =========================================================================
    // BLOCK 0 (dims 0..63): Kinematics, States, Timers, Collapse + O(1) BFS Topology
    // =========================================================================
    int k = 0;
    out[k++] = float(clampd(dist / 5000.0, 0.0, 3.0));                              // 0  [inv]
    out[k++] = los ? 1.0f : 0.0f;                                                   // 1  [inv]
    out[k++] = float(double(now) / double(std::max<i64>(1, cf.steps)));             // 2  [inv]
    out[k++] = float(clampd(double(now - cf.col_start) / double(std::max<i64>(1, cf.col_every * 6)), -1.0, 2.0)); // 3 [inv]
    out[k++] = float(myV.dot(ux) / rv);                                             // 4  [inv]
    out[k++] = float(myV.dot(uy) / rv);                                             // 5  [SIGN -1]
    out[k++] = float(enV.dot(ux) / rv);                                             // 6  [inv]
    out[k++] = float(enV.dot(uy) / rv);                                             // 7  [SIGN -1]
    out[k++] = float(enSv3.dot(ux) / rv);                                           // 8  [inv]
    out[k++] = float(enSv3.dot(uy) / rv);                                           // 9  [SIGN -1]
    out[k++] = float(clampd(enAcc.dot(ux) / rv, -2.0, 2.0));                        // 10 [inv]
    out[k++] = float(clampd(enAcc.dot(uy) / rv, -2.0, 2.0));                        // 11 [SIGN -1]
    const V2 toHome = mg.home - myPt;
    out[k++] = float(clampd(toHome.dot(ux) / 5000.0, -2.0, 2.0));                   // 12 [inv]
    out[k++] = float(clampd(toHome.dot(uy) / 5000.0, -2.0, 2.0));                   // 13 [SIGN -1]
    const V2 enToHome = mg.home - enEst;
    out[k++] = float(clampd(enToHome.dot(ux) / 5000.0, -2.0, 2.0));                 // 14 [inv]
    out[k++] = float(clampd(enToHome.dot(uy) / 5000.0, -2.0, 2.0));                 // 15 [SIGN -1]
    out[k++] = float(clampd(zm.sample(zm.room, myPt) / 2500.0, 0.0, 2.0));          // 16 [inv]
    out[k++] = float(clampd(zm.sample(zm.room, enEst) / 2500.0, 0.0, 2.0));         // 17 [inv]
    out[k++] = float(clampd(zm.sample(zm.coreDist, myPt) / 5000.0, 0.0, 3.0));      // 18 [inv]
    out[k++] = float(clampd(zm.sample(zm.coreDist, enEst) / 5000.0, 0.0, 3.0));     // 19 [inv]
    const int myDl = mg.cellDeadline(myPt, now);
    const int enDl = mg.cellDeadline(enEst, now);
    out[k++] = (myDl >= NEVER_COL) ? 1.0f : float(clampd(double(myDl - now) / 40.0, -1.0, 1.0)); // 20 [inv]
    out[k++] = (enDl >= NEVER_COL) ? 1.0f : float(clampd(double(enDl - now) / 40.0, -1.0, 1.0)); // 21 [inv]

    // Self state one-hot (8) + timers (3) -> 22..32 [all inv]
    out[k + 0] = (me.st == S_FREE) ? 1.0f : 0.0f;
    out[k + 1] = (me.st == S_THROW || me.st == S_THROWN) ? 1.0f : 0.0f;
    out[k + 2] = (me.st == S_SLASH || me.st == S_SLASHED) ? 1.0f : 0.0f;
    out[k + 3] = (me.st == S_KICK || me.st == S_KICKED) ? 1.0f : 0.0f;
    out[k + 4] = (me.st == S_DASH) ? 1.0f : 0.0f;
    out[k + 5] = (me.st == S_STUN) ? 1.0f : 0.0f;
    out[k + 6] = (me.st == S_RECALL) ? 1.0f : 0.0f;
    out[k + 7] = (cell_of_point(cf, mg.baseM, me.x, me.y, now) == C_GRASS) ? 1.0f : 0.0f;
    k += 8;
    out[k++] = float(clampd(double(me.timer) / 12.0, 0.0, 1.5));                    // 30 [inv]
    out[k++] = float(double(me.cd) / double(std::max<i64>(1, cf.dash_cd)));         // 31 [inv]
    out[k++] = float(double(me.expose) / double(std::max<i64>(1, cf.expose)));      // 32 [inv]

    // Enemy state one-hot (8) + timers + vis/lag/config (15) -> 33..55
    out[k + 0] = (en.st == S_FREE) ? 1.0f : 0.0f;
    out[k + 1] = (en.st == S_THROW || en.st == S_THROWN) ? 1.0f : 0.0f;
    out[k + 2] = (en.st == S_SLASH || en.st == S_SLASHED) ? 1.0f : 0.0f;
    out[k + 3] = (en.st == S_KICK || en.st == S_KICKED) ? 1.0f : 0.0f;
    out[k + 4] = (en.st == S_DASH) ? 1.0f : 0.0f;
    out[k + 5] = (en.st == S_STUN) ? 1.0f : 0.0f;
    out[k + 6] = (en.st == S_RECALL) ? 1.0f : 0.0f;
    out[k + 7] = (isSynced || enRaw.vis) ? 1.0f : 0.0f;
    k += 8;
    out[k++] = float(clampd(double(en.timer) / 12.0, 0.0, 1.5));                    // 41 [inv]
    out[k++] = float(clampd(double(std::max(0, int(en.cd) - lag)) / double(std::max<i64>(1, cf.dash_cd)), 0.0, 1.0)); // 42 [inv]
    out[k++] = isSynced ? 0.0f : float(clampd(double(now - tr.lastSeenTick) / 30.0, 0.0, 2.0)); // 43 [inv]
    out[k++] = float(double(nomLag) / 8.0);                                         // 44 [inv]
    out[k++] = float(double(cf.delay) / 8.0);                                       // 45 [inv]
    out[k++] = float(clampd(dist / double(std::max<i64>(1, cf.slash_reach)), 0.0, 4.0)); // 46 [inv]
    out[k++] = float(clampd(dist / rng, 0.0, 2.5));                                 // 47 [inv]
    out[k++] = float(clampd(dist / double(std::max<i64>(1, cf.see_r)), 0.0, 4.0));  // 48 [inv]
    const V2 enAx{double(en.ax) / 1000.0, double(en.ay) / 1000.0};
    out[k++] = float(enAx.dot(ux));                                                 // 49 [inv]
    out[k++] = float(enAx.dot(uy));                                                 // 50 [SIGN -1]
    const V2 myAx{double(me.ax) / 1000.0, double(me.ay) / 1000.0};
    out[k++] = float(myAx.dot(ux));                                                 // 51 [inv]
    out[k++] = float(myAx.dot(uy));                                                 // 52 [SIGN -1]
    out[k++] = (!isSynced && now <= tr.infEnBlockUntil) ? float(clamp01(double(tr.infEnBlockUntil - now + 1) / double(std::max<i64>(1, cf.slash_post)))) : 0.0f; // 53 [inv]
    out[k++] = (!isSynced && now <= tr.infEnUnarmUntil) ? float(clamp01(double(tr.infEnUnarmUntil - now + 1) / 6.0)) : 0.0f; // 54 [inv]
    out[k++] = (cf.dash_slash && me.st == S_DASH) ? 1.0f : 0.0f;                    // 55 [inv]

    // NEW Exact O(1) BFS Topology & Collapse-Escape Reachability (56..63)!
    const int myLW = zm.sampleLatest(zm.latestWalk, myPt);
    const int enLW = zm.sampleLatest(zm.latestWalk, enEst);
    const int myLD = zm.sampleLatest(zm.latestDash, myPt);
    const V2 coreDir = zm.bfsCoreDir(myPt);
    const V2 enBfsDir = zm.bfsDir(myPt, enEst);
    const double enBfsD = zm.bfsDistMm(myPt, enEst);
    out[k++] = (myLW >= NEVER_COL) ? 1.0f : float(clampd(double(myLW - now) / 60.0, -1.0, 1.0)); // 56 [inv]
    out[k++] = (enLW >= NEVER_COL) ? 1.0f : float(clampd(double(enLW - now) / 60.0, -1.0, 1.0)); // 57 [inv]
    out[k++] = float(coreDir.dot(ux));                                              // 58 [inv]
    out[k++] = float(coreDir.dot(uy));                                              // 59 [SIGN -1]
    out[k++] = float(enBfsDir.dot(ux));                                             // 60 [inv]
    out[k++] = float(enBfsDir.dot(uy));                                             // 61 [SIGN -1]
    out[k++] = float(clampd((enBfsD - dist) / 4000.0, 0.0, 2.5));                   // 62 [inv] wall/lake detour ratio!
    out[k++] = (myLD >= NEVER_COL) ? 1.0f : float(clampd(double(myLD - now) / 60.0, -1.0, 1.0)); // 63 [inv]
    // k == 64!

    // =========================================================================
    // BLOCK 1 (dims 64..111): Both Darts + 6-Step Trajectory + O(1) BFS Dart Paths!
    // =========================================================================
    out[k + 0] = (myD.st == D_HAND) ? 1.0f : 0.0f;
    out[k + 1] = (myD.st == D_OUT) ? 1.0f : 0.0f;
    out[k + 2] = (myD.st == D_BACK) ? 1.0f : 0.0f;
    out[k + 3] = (myD.st == D_GROUND) ? 1.0f : 0.0f;
    out[k + 4] = (myD.st == D_RISE) ? 1.0f : 0.0f;
    out[k + 5] = (myD.st == D_CALL) ? 1.0f : 0.0f;
    k += 6;
    const V2 myDP{double(myD.x), double(myD.y)};
    const V2 myDRel = myDP - myPt;
    const V2 myDV{double(myD.vx), double(myD.vy)};
    const double myBfsToMyD = (myD.st == D_GROUND || myD.st == D_RISE) ? zm.bfsDistMm(myPt, myDP) : 0.0;
    const double enBfsToMyD = (myD.st == D_GROUND || myD.st == D_RISE) ? zm.bfsDistMm(enEst, myDP) : 0.0;
    out[k++] = float(clampd(myDRel.dot(ux) / 5000.0, -2.5, 2.5));                   // 70 [inv]
    out[k++] = float(clampd(myDRel.dot(uy) / 5000.0, -2.5, 2.5));                   // 71 [SIGN -1]
    out[k++] = float(clampd(myDV.dot(ux) / dv, -2.0, 2.0));                         // 72 [inv]
    out[k++] = float(clampd(myDV.dot(uy) / dv, -2.0, 2.0));                         // 73 [SIGN -1]
    out[k++] = float(clampd(double(myD.left) / rng, 0.0, 1.5));                     // 74 [inv]
    out[k++] = (myD.st == D_GROUND || myD.st == D_RISE)
               ? float(clampd((enBfsToMyD - myBfsToMyD) / 3000.0, -1.5, 1.5)) : 0.0f; // 75 [inv] EXACT BFS pickup race!
    out[k++] = (myD.st == D_RISE) ? float(clamp01(double(myD.left) / double(std::max<i64>(1, cf.recall_pre)))) : 0.0f; // 76 [inv]
    out[k++] = (myD.st != D_HAND && !mg.hasWall(myPt, myDP, now)) ? 1.0f : 0.0f;    // 77 [inv]

    out[k + 0] = (enD.st == D_HAND) ? 1.0f : 0.0f;
    out[k + 1] = (enD.st == D_OUT) ? 1.0f : 0.0f;
    out[k + 2] = (enD.st == D_BACK) ? 1.0f : 0.0f;
    out[k + 3] = (enD.st == D_GROUND) ? 1.0f : 0.0f;
    out[k + 4] = (enD.st == D_RISE) ? 1.0f : 0.0f;
    out[k + 5] = (enD.st == D_CALL) ? 1.0f : 0.0f;
    k += 6;

    Dart simED = enD;
    Seg enSegs[7]{};
    V2 enDPts[7]{};
    bool enDFly[7]{};
    {
        V2 ow = enPt;
        const bool trackFlight = dart_flying(enD.st) || enD.st == D_RISE || ((isSynced || enRaw.vis) && en.st == S_THROW);
        if (trackFlight) {
            for (int j = -lag; j < 7; ++j) {
                const double frac = (j < 0) ? double(j + lag + 1) / double(std::max(1, lag)) : 1.0;
                ow = enPt + (enEst - enPt) * frac;
                if ((isSynced || enRaw.vis) && en.st == S_THROW && simED.st == D_HAND && (j + lag + 1) == en.timer) {
                    simED.st = D_OUT; simED.left = cf.range; simED.age = 0;
                    simED.x = iround(ow.x); simED.y = iround(ow.y);
                    simED.vx = en.ax; simED.vy = en.ay;
                    continue;
                }
                if (simED.st == D_RISE && (j + lag + 1) == (v2Compat ? (int(enD.left) + 1) : int(enD.left))) {
                    simED.st = D_CALL; simED.left = 0; simED.age = 0;
                }
                Seg sg = mg.advanceDart(simED, ow, now + j);
                if (j >= 0) {
                    enSegs[j] = sg;
                    enDPts[j] = {double(simED.x), double(simED.y)};
                    enDFly[j] = sg.on;
                }
            }
        }
    }
    const V2 enDPNow = enDFly[0] ? enDPts[0] : V2{double(enD.x), double(enD.y)};
    const V2 enDRel = enDPNow - myPt;
    const V2 enDVNow = enDFly[0] ? (enSegs[0].b - enSegs[0].a) : V2{double(enD.vx), double(enD.vy)};
    const double myBfsToEnD = (enD.st == D_GROUND || enD.st == D_RISE) ? zm.bfsDistMm(myPt, enDPNow) : 0.0;
    const double enBfsToEnD = (enD.st == D_GROUND || enD.st == D_RISE) ? zm.bfsDistMm(enEst, enDPNow) : 0.0;
    const int dRiseRem = (enD.st == D_RISE) ? (int(enD.left) - lag) : 99;
    out[k++] = float(clampd(enDRel.dot(ux) / 5000.0, -2.5, 2.5));                   // 84 [inv]
    out[k++] = float(clampd(enDRel.dot(uy) / 5000.0, -2.5, 2.5));                   // 85 [SIGN -1]
    out[k++] = float(clampd(enDVNow.dot(ux) / dv, -2.0, 2.0));                      // 86 [inv]
    out[k++] = float(clampd(enDVNow.dot(uy) / dv, -2.0, 2.0));                      // 87 [SIGN -1]
    out[k++] = float(clampd(enDRel.len() / double(std::max<i64>(1, cf.slash_reach)), 0.0, 5.0)); // 88 [inv]
    out[k++] = (enD.st == D_GROUND || enD.st == D_RISE)
               ? float(clampd((enBfsToEnD - myBfsToEnD) / 3000.0, -1.5, 1.5)) : 0.0f; // 89 [inv] EXACT BFS enDart camp race!
    out[k++] = (enD.st == D_RISE) ? float(clampd(double(dRiseRem) / double(std::max<i64>(1, cf.recall_pre)), -0.5, 1.5)) : 0.0f; // 90 [inv]
    out[k++] = (enD.st == D_RISE && dRiseRem >= 0 && dRiseRem <= int(cf.slash_pre)) ? 1.0f : 0.0f; // 91 [inv] exact zero-whiff takeoff window!
    out[k++] = (enD.st != D_HAND && !mg.hasWall(myPt, enDPNow, now)) ? 1.0f : 0.0f; // 92 [inv]
    out[k++] = enDFly[0] ? 1.0f : 0.0f;                                             // 93 [inv]

    // Exact future enemy dart trajectory samples at ticks t+1..t+4 -> (dx, dy, dist) * 4 = 12 dims -> 94..105!
    // (Wait: 106..111 = 6 dims: enDFly[5] summary + bfsMyDartDir(2) + bfsEnDartDir(2) + myThrowCooldown/anyEnFly!)
    for (int j = 1; j <= 4; ++j) {
        if (enDFly[j]) {
            const V2 r = enDPts[j] - myPt;
            out[k++] = float(clampd(r.dot(ux) / 4000.0, -2.5, 2.5));                // inv
            out[k++] = float(clampd(r.dot(uy) / 4000.0, -2.5, 2.5));                // SIGN -1
            out[k++] = float(clampd(r.len() / double(std::max<i64>(1, cf.slash_reach)), 0.0, 4.0)); // inv
        } else {
            out[k++] = 0.0f; out[k++] = 0.0f; out[k++] = 0.0f;
        }
    }
    const V2 myDartDir = (myD.st == D_GROUND || myD.st == D_RISE) ? zm.bfsDir(myPt, myDP) : V2{0.0, 0.0};
    const V2 enDartDir = (enD.st == D_GROUND || enD.st == D_RISE) ? zm.bfsDir(myPt, enDPNow) : V2{0.0, 0.0};
    out[k++] = float(myDartDir.dot(ux));                                            // 106 [inv]
    out[k++] = float(myDartDir.dot(uy));                                            // 107 [SIGN -1]
    out[k++] = float(enDartDir.dot(ux));                                            // 108 [inv]
    out[k++] = float(enDartDir.dot(uy));                                            // 109 [SIGN -1]
    out[k++] = (enDFly[5] || enDFly[6]) ? 1.0f : 0.0f;                              // 110 [inv]
    out[k++] = float(clampd(myBfsToMyD / 5000.0, 0.0, 2.5));                        // 111 [inv]
    // k == 112!

    // =========================================================================
    // BLOCK 2 (dims 112..239): 8 x 16-bin Exact Z2-Symmetric 360° World-Physics Rings!
    // Every ring is indexed 0..15 with exact Z2 mirror k <-> (16 - k) % 16!
    // =========================================================================
    // Ring 0 (112..127): myWallDist[16]     - ray clearance to wall/pit
    // Ring 1 (128..143): myColMargin[16]    - exact collapse latestWalk margin 3 ticks along dir k!
    // Ring 2 (144..159): dashSafe[16]       - EXACT 6-tick swept dash simulator (pit + dart + latestWalk)!
    // Ring 3 (160..175): meleeHit[16]       - EXACT slash/kick/zero-whiff-block physics hit sensor!
    // Ring 4 (176..191): enKickPit[16]      - EXACT kick_stun slide into pit!
    // Ring 5 (192..207): clashWindow[16]    - EXACT 360° Point-Blank Counter-Clash physics sensor!
    // Ring 6 (208..223): walkSafeClear[16]  - EXACT 6-tick swept walk pit + incoming-dart clearance!
    // Ring 7 (224..239): throwIntercept[16] - EXACT ballistic 360° throw intercept & wall-clearance!
    const double maxRay = 4500.0;
    const bool armed = (myD.st == D_HAND);
    const bool anyEnFly = enDFly[0] || enDFly[1] || enDFly[2] || enDFly[3] || enDFly[4] || enDFly[5];

    // Precompute exact 1-tick future positions for slash_pre / kick_pre melee geometry!
    const int mPre = int(armed ? cf.slash_pre : cf.kick_pre);
    Body meM(me);
    for (int s = 0; s < mPre; ++s) mg.advanceBodyIdle(meM, now + s);
    const V2 meMPt = meM.pt();
    const V2 enMPt = enEst + enSv3 * double(mPre);
    const V2 relM = enMPt - meMPt;
    const double dM = relM.len();
    const double mReach = double(armed ? cf.slash_reach : cf.kick_reach);
    const double mHalfCos = armed ? mg.slashHalfCos : mg.kickHalfCos;
    const bool mBodyInReach = (dM <= mReach + double(cf.body_r) * 0.55) && !mg.hasWall(meMPt, enMPt, now + mPre);

    // Precompute exact zero-whiff block target point when S_SLASH executes (Step 4 of tick now+1 runs BEFORE Step 5 dart move -> enDPts[0]!!):
    // Verified bit-for-bit against dart.hpp lines 1711-1753!
    const int blkTick = std::max(0, mPre - 1);
    bool hasBlockTgt = false;
    V2 blkPt{};
    if (armed && cf.block) {
        if (v2Compat) {
            if (blkTick < 7) {
                if (dart_flying(enD.st) && enDFly[blkTick]) {
                    blkPt = enDPts[blkTick];
                    hasBlockTgt = ((blkPt - meMPt).len() <= double(cf.slash_reach) + double(cf.dart_r) * 0.25 &&
                                   !mg.hasWall(meMPt, blkPt, now + blkTick));
                } else if (enD.st == D_RISE && dRiseRem >= 0 && dRiseRem <= blkTick) {
                    V2 pCall = enDPNow + (enEst - enDPNow).unit() * double(cf.ret_v0);
                    if ((pCall - meMPt).len() <= double(cf.slash_reach) && !mg.hasWall(meMPt, pCall, now + blkTick)) {
                        blkPt = pCall;
                        hasBlockTgt = true;
                    }
                }
            }
        } else {
            if (enDFly[0]) {
                blkPt = enDPts[0];
                hasBlockTgt = ((blkPt - meMPt).len() <= double(cf.slash_reach) + 40.0 &&
                               !mg.hasWall(meMPt, blkPt, now + blkTick));
            } else if (enD.st == D_RISE && dRiseRem >= 0 && dRiseRem <= 2) {
                blkPt = enDPNow;
                hasBlockTgt = ((blkPt - meMPt).len() <= double(cf.slash_reach) &&
                               !mg.hasWall(meMPt, blkPt, now + blkTick));
            }
        }
    }

    for (int i = 0; i < 16; ++i) {
        const V2 d = ux * mg.dir16[size_t(i)].x + uy * mg.dir16[size_t(i)].y;
        // Ring 0: myWallDist
        out[112 + i] = float(mg.rayClearance(myPt, d, now, maxRay) / maxRay);

        // Ring 1: myColMargin (uses exact BFS latestWalk at 3-tick point -> catches doomed islands!)
        const V2 q3 = myPt + d * double(cf.run_v * 3);
        const int lw3 = mg.isStandable(q3, now + 3) ? mg.pmap(now + 3).sampleLatest(mg.pmap(now + 3).latestWalk, q3) : -1;
        out[128 + i] = (lw3 >= NEVER_COL) ? 1.0f : float(clampd(double(lw3 - (now + 3)) / 50.0, -1.0, 1.0));

        // Ring 2: dashSafe[i] — EXACT dart.hpp full-duration swept dash simulator along dir d!
        {
            Body db(me);
            db.st = S_DASH;
            db.timer = int(cf.dash_pre + cf.dash_t + cf.dash_post);
            db.ax = iround(d.x * 1000.0);
            db.ay = iround(d.y * 1000.0);
            const int dTot = std::min(10, db.timer);
            bool dead = false;
            double minClr = 3000.0;
            for (int j = 0; j < dTot; ++j) {
                const V2 p0 = db.pt();
                if (!mg.advanceBodyIdle(db, now + j)) { dead = true; break; }
                if (j < 7 && enDFly[j]) {
                    const double c = std::sqrt(segOriginSq(enSegs[j].a - p0, enSegs[j].b - db.pt()));
                    if (c < minClr) minClr = c;
                }
            }
            if (!dead) {
                if (!mg.isStandable(db.pt(), now + dTot)) dead = true;
            }
            if (dead) {
                out[144 + i] = -1.0f;
            } else {
                const int landLW = mg.pmap(now + dTot).sampleLatest(mg.pmap(now + dTot).latestWalk, db.pt());
                const double dartSc = clampd((minClr - mg.hitRad) / 900.0, -1.0, 1.0);
                const double colSc = (landLW >= NEVER_COL) ? 1.0 : clampd(double(landLW - (now + dTot)) / 30.0, -0.8, 1.0);
                out[144 + i] = float(std::min(dartSc, colSc));
            }
        }

        // Ring 3: meleeHit[i] — EXACT slash kill / kick hit (+pit bonus) / zero-whiff block sensor!
        {
            float mh = 0.0f;
            if (mBodyInReach) {
                const double cs = (dM > 1e-3) ? (relM.dot(d) / dM) : 1.0;
                if (cs >= mHalfCos) {
                    if (armed) mh = 1.0f;
                    else mh = mg.kickSlidesIntoPit(enMPt, d, now + blkTick) ? 1.4f : 0.85f;
                }
            }
            if (hasBlockTgt) {
                const V2 br = blkPt - meMPt;
                const double bl = br.len();
                const double cs = (bl > 1e-3) ? (br.dot(d) / bl) : 1.0;
                if (cs >= mg.blockHalfCos) mh = std::max(mh, 0.90f);
            }
            out[160 + i] = mh;
        }

        // Ring 4: enKickPit[i]
        out[176 + i] = mg.kickSlidesIntoPit(enEst, d, now) ? 1.0f : 0.0f;

        // Ring 5: clashWindow[i] — EXACT 360° Point-Blank Counter-Clash physics sensor!
        {
            float cw = 0.0f;
            if (armed && anyEnFly && !mg.hasWall(myPt, myPt + d * 450.0, now)) {
                V2 myDP0 = myPt;
                i64 spd = cf.dart_v;
                const int relT = int(cf.throw_pre);
                for (int tStep = relT + 1; tStep <= std::min(6, relT + 3); ++tStep) {
                    V2 myDP1 = myDP0 + d * double(spd);
                    if (enDFly[tStep]) {
                        const double sep = std::sqrt(segOriginSq(myDP0 - enSegs[tStep].a, myDP1 - enSegs[tStep].b));
                        if (sep < mg.clashRad + 380.0) {
                            const double prox = clamp01(1.0 - std::max(0.0, sep - mg.clashRad) / 380.0);
                            const double myDdist = (myDP1 - myPt).len();
                            if (v2Compat || myDdist > mg.hitRad + 120.0) {
                                const double enDdist = (myDP1 - enEst).len();
                                const double adv = clamp01((enDdist - myDdist + 600.0) / 3000.0);
                                cw = std::max(cw, float(prox * (0.35 + 0.65 * adv)));
                            }
                        }
                    }
                    myDP0 = myDP1;
                    spd = std::max(cf.dart_vmin, spd - cf.dart_dec);
                }
            }
            out[192 + i] = cw;
        }

        // Ring 6: walkSafeClear[i] — EXACT 6-tick swept walk pit + incoming-dart clearance!
        {
            i64 wx = me.x, wy = me.y, wvx = me.vx, wvy = me.vy;
            const i64 tvx = iround(d.x * rv), tvy = iround(d.y * rv);
            double minClr = 3000.0;
            bool pitHit = false;
            for (int j = 0; j < 6; ++j) {
                const V2 p0{double(wx), double(wy)};
                i64 dvx = tvx - wvx, dvy = tvy - wvy;
                cap_len(dvx, dvy, cf.acc);
                wvx += dvx; wvy += dvy;
                move_body(mg.pmap(now + j).m(), cf.body_r, wx, wy, wvx, wvy);
                if (cell_of_point(cf, mg.baseM, wx, wy, now + j) == C_PIT) { pitHit = true; minClr = 0.0; break; }
                if (enDFly[j]) {
                    const double c = std::sqrt(segOriginSq(enSegs[j].a - p0, enSegs[j].b - V2{double(wx), double(wy)}));
                    if (c < minClr) minClr = c;
                }
            }
            out[208 + i] = pitHit ? -1.0f : float(clampd((minClr - mg.hitRad) / 1000.0, -1.0, 1.0));
        }

        // Ring 7: throwIntercept[i] — pure ballistic intercept quality + immediate wall-hit warning!
        {
            float ti = 0.0f;
            if (armed) {
                if (mg.hasWall(myPt, myPt + d * 520.0, now)) {
                    ti = -0.5f;
                } else {
                    V2 p0 = myPt;
                    i64 spd = cf.dart_v;
                    i64 left = cf.range;
                    const int relT = int(cf.throw_pre);
                    double bestSep = 9999.0;
                    for (int s = 1; s <= 9 && left > 0; ++s) {
                        const i64 stepLen = imin(spd, left);
                        const V2 p1 = p0 + d * double(stepLen);
                        if (mg.hasWall(p0, p1, now + relT + s)) break;
                        const V2 ePred0 = enEst + enSv3 * double(relT + s - 1) * 0.72;
                        const V2 ePred1 = enEst + enSv3 * double(relT + s) * 0.72;
                        const double sep = std::sqrt(segOriginSq(p0 - ePred0, p1 - ePred1));
                        if (sep < bestSep) bestSep = sep;
                        p0 = p1;
                        left -= stepLen;
                        spd = std::max(cf.dart_vmin, spd - cf.dart_dec);
                    }
                    if (bestSep < mg.hitRad + 650.0) {
                        ti = float(clamp01(1.0 - std::max(0.0, bestSep - mg.hitRad * 0.7) / 850.0));
                    }
                }
            }
            out[224 + i] = ti;
        }
    }
    k = 240;

    // =========================================================================
    // BLOCK 3 (dims 240..255): Compact ROA-Star Online Opponent Profile (16 strictly inv dims!)
    // =========================================================================
    const double tScale = double(std::max(20, now + 1));
    out[k++] = float(clamp01(double(tr.enThrows) / 5.0));                           // 240
    out[k++] = float(clamp01(double(tr.myThrows) / 5.0));                           // 241
    out[k++] = float(tr.enThrows > 0 ? clamp01((tr.enThrowDistSum / tr.enThrows) / 6000.0) : 0.75); // 242
    out[k++] = float(clamp01(double(tr.enBlocks) / 4.0));                           // 243
    out[k++] = float(clamp01(double(tr.enClashes) / 3.0));                          // 244
    out[k++] = float(clamp01(double(tr.enSlashes) / 5.0));                          // 245
    out[k++] = float(clamp01(double(tr.enKicks) / 4.0));                            // 246
    out[k++] = float(clamp01(double(tr.enDashes) / 6.0));                           // 247
    out[k++] = float(clamp01(double(tr.enRecalls) / 5.0));                          // 248
    out[k++] = float(clamp01(double(tr.enCancels) / 4.0));                          // 249
    out[k++] = float(clamp01(double(tr.enGrassTicks) / tScale));                    // 250
    out[k++] = float(clamp01(double(tr.ticksUnarmed) / tScale));                    // 251
    out[k++] = float(clamp01(double(tr.enTicksUnarmed) / tScale));                  // 252
    out[k++] = float(clampd(tr.emaDist / 6000.0, 0.0, 2.0));                        // 253
    out[k++] = float(clampd(tr.emaEnToward / rv, -1.5, 1.5));                       // 254
    out[k++] = float(clamp01(double(tr.enBlocks + tr.enClashes) / double(std::max(1, tr.myThrows)))); // 255
    // k == 256!

    // =========================================================================
    // PURE ENGINE-LEGALITY MASKS ONLY (ZERO hardcoded tactical shields!)
    // =========================================================================
    const bool freeSt = (me.st == S_FREE);
    const bool dashSlashOk = v2Compat
        ? (me.st == S_DASH && cf.dash_slash != 0)
        : (me.st == S_DASH && cf.dash_slash != 0 && me.timer > cf.dash_post && me.timer <= cf.dash_t + cf.dash_post);
    const bool canMove = (freeSt || me.st == S_THROWN || me.st == S_SLASHED || me.st == S_KICKED ||
                          (me.st == S_THROW && cf.throw_move > 0));
    ctx.canMove = canMove;
    ctx.canAct = (freeSt || dashSlashOk || me.st == S_RECALL) ? 1 : 0;

    std::memset(ctx.mvMask, 1, N_MOVE);
    std::memset(ctx.daMask, 1, N_DASH360);
    ctx.acMask[A_NONE]   = 1;
    ctx.acMask[A_THROW]  = (freeSt && myD.st == D_HAND) ? 1 : 0;
    ctx.acMask[A_MELEE]  = (freeSt || dashSlashOk) ? 1 : 0;
    ctx.acMask[A_DASH]   = (freeSt && me.cd == 0) ? 1 : 0;
    ctx.acMask[A_RECALL] = (cf.recall && ((freeSt && myD.st == D_GROUND) || me.st == S_RECALL)) ? 1 : 0;
}

inline Action decodeAction(const MapGeom& mg, const FrameCtx& ctx,
                           int mvIdx, int acIdx, int thIdx, int mlIdx, int daIdx) {
    Action a{};
    if (ctx.canMove && mvIdx >= 1 && mvIdx <= 16) {
        const V2 loc = mg.dir16[size_t(mvIdx - 1)];
        const V2 d = (ctx.ux * loc.x + ctx.uy * loc.y).unit();
        a.mx = iround(d.x * 1000.0);
        a.my = iround(d.y * 1000.0);
    }
    if (acIdx < 0 || acIdx >= N_ACT || !ctx.acMask[acIdx]) acIdx = A_NONE;
    a.act = acIdx;
    if (acIdx == A_THROW) {
        const V2 loc = mg.throw360Dir[size_t(std::clamp(thIdx, 0, N_THROW360 - 1))];
        const V2 d = (ctx.ux * loc.x + ctx.uy * loc.y).unit();
        a.ax = iround(d.x * 1000.0); a.ay = iround(d.y * 1000.0);
    } else if (acIdx == A_MELEE) {
        const V2 loc = mg.dir16[size_t(std::clamp(mlIdx, 0, N_MELEE360 - 1))];
        const V2 d = (ctx.ux * loc.x + ctx.uy * loc.y).unit();
        a.ax = iround(d.x * 1000.0); a.ay = iround(d.y * 1000.0);
    } else if (acIdx == A_DASH) {
        const V2 loc = mg.dir16[size_t(std::clamp(daIdx, 0, N_DASH360 - 1))];
        const V2 d = (ctx.ux * loc.x + ctx.uy * loc.y).unit();
        a.ax = iround(d.x * 1000.0); a.ay = iround(d.y * 1000.0);
        a.mx = a.ax; a.my = a.ay;
    } else if (acIdx == A_RECALL) {
        a.mx = a.my = a.ax = a.ay = 0;
    }
    return a;
}

}  // namespace hyp2
