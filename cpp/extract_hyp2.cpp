// Hyperion Stage-1 Dataset Extractor: 571 Unique Top-20 Public Replays -> 224-d Full-360° Sequences!
// Extracts strictly contiguous per-episode sequences for Recurrent GRU BPTT + calibrated Value & Opp-Act supervision.
#include "hyp2_obs.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace dart;
using namespace hyp2;
namespace fs = std::filesystem;

#pragma pack(push, 1)
struct SampleRec {
    float x[OBS_DIM];      // 224-d exact Z2 observation
    uint8_t ac_mask[5];    // pure engine-legal action mask
    int16_t move_bin;      // 0..16 (-1 if cannot move)
    int16_t act_bin;       // 0..4
    int16_t throw_bin;     // 0..31 (-1 unless act==A_THROW)
    int16_t melee_bin;     // 0..15 (-1 unless act==A_MELEE)
    int16_t dash_bin;      // 0..15 (-1 unless act==A_DASH)
    int16_t opp_act_bin;   // 0..4 (opponent's actual action at tick t, for ROA-Star aux head!)
    float pol_w;           // policy importance weight (rating-calibrated, 0 for low-Elo losers)
    float y_val;           // discounted outcome in [-1, +1]
    float y_win;           // raw game outcome in {-1, 0, +1}
    int32_t ep_id;         // contiguous episode ID (for exact GRU sequence batching!)
    int32_t step_idx;      // 0..T-1 within episode
};
#pragma pack(pop)

// Rating tier weight strictly from public leaderboard names (Top-1..4 highest, Top-5..12 strong, rest medium)
static float botTierWeight(const std::string& s) {
    if (s.find("meow-forge") != std::string::npos ||                                        // #1 (+833)
        s.find("Claude Dots") != std::string::npos ||                                       // #1 Claude Dots (+769)
        s.find("\xe6\x9c\x80\xe5\xbc\xb1\xe9\x99\xaa\xe7\xbb\x83") != std::string::npos || // 最弱陪练 (#2, +746)
        s.find("Amakira") != std::string::npos ||                                           // Amakira-u2 (#3, +729)
        s.find("Claude duet") != std::string::npos ||                                       // #4 (+764)
        s.find("\xe4\xb8\x89\xe5\xae\xb6\xe5\xa7\x93\xe7\x82\x89") != std::string::npos ||  // 三家姓炉 (#4, +711)
        s.find("\xe6\x88\x91\xe5\xb7\xb2\xe5\x90\xaf\xe5\x8a\xa8") != std::string::npos ||  // 我已启动 (#5, +705)
        s.find("doubao_promax") != std::string::npos ||                                     // #6 (+686)
        s.find("Lite0812") != std::string::npos)                                            // Lite0812 (#8, +664)
        return 2.2f;
    if (s.find("ggbb") != std::string::npos ||                                              // #7 (+648)
        s.find("purrstar") != std::string::npos ||                                          // #8 (+642)
        s.find("\xe4\xb8\x89\xe5\xae\xb6\xe5\xa7\x93\xe7\x82\x89") != std::string::npos ||  // 三家姓炉 (#9, +632)
        s.find("Chth1z") != std::string::npos ||                                            // #10 (+629, our own v2!)
        s.find("pacholigoooo") != std::string::npos ||                                      // #11
        s.find("Emiya0126") != std::string::npos ||                                         // #12
        s.find("Neon-RL") != std::string::npos ||                                           // #13
        s.find("NeonZero") != std::string::npos)                                            // #14
        return 1.30f;
    return 0.70f;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: extract_hyperion <maps_dir> <out.bin> <replay_dir1> [replay_dir2 ...]\n";
        return 1;
    }
    const fs::path mapsDir = argv[1];
    const fs::path outBin = argv[2];

    Config defCf;
    std::map<std::string, std::unique_ptr<MapGeom>> mapCache;
    for (const auto& e : fs::directory_iterator(mapsDir)) {
        if (e.path().extension() != ".txt") continue;
        std::ifstream mfs(e.path()); std::ostringstream mss; mss << mfs.rdbuf();
        Map m;
        if (!parse_map(mss.str(), m).empty()) continue;
        auto mg = std::make_unique<MapGeom>();
        mg->init(m, defCf);
        mapCache[m.name] = std::move(mg);
    }

    // Collect deduplicated replay files by match stem (m_xxx)
    std::map<std::string, fs::path> uniqueFiles;
    for (int ai = 3; ai < argc; ++ai) {
        fs::path rdir = argv[ai];
        if (!fs::exists(rdir)) continue;
        for (const auto& e : fs::recursive_directory_iterator(rdir)) {
            if (!e.is_regular_file() || e.path().extension() != ".txt") continue;
            std::string stem = e.path().stem().string();
            if (stem.rfind("m_", 0) != 0) continue;
            uniqueFiles.emplace(stem, e.path());
        }
    }

    fs::create_directories(outBin.parent_path());
    std::ofstream ofs(outBin, std::ios::binary);
    if (!ofs) { std::cerr << "Cannot open " << outBin << "\n"; return 1; }

    struct Frame { int t; Player p[2]; Dart d[2]; i64 vism[2]; Action act[2]; bool hasAct = false; };
    int32_t epId = 0;
    size_t nGames = 0, nSamples = 0;
    size_t actCnt[5] = {}, offAxisThrows = 0, totalThrows = 0;

    for (const auto& [stem, fp] : uniqueFiles) {
        std::ifstream ifs(fp); if (!ifs) continue;
        std::string line, mapName, seatName[2];
        int winner = -2, endSteps = 0;
        std::vector<Frame> frames; frames.reserve(450);

        while (std::getline(ifs, line)) {
            if (line.rfind("MAPNAME ", 0) == 0) {
                mapName = line.substr(8);
                while (!mapName.empty() && (mapName.back() == '\r' || mapName.back() == ' ')) mapName.pop_back();
            } else if (line.rfind("PLAYER ", 0) == 0) {
                std::istringstream iss(line); std::string tag; int s = -1, tm = 0; std::string nm;
                iss >> tag >> s >> tm;
                std::getline(iss, nm);
                while (!nm.empty() && (nm.front() == ' ' || nm.front() == '\t')) nm.erase(nm.begin());
                while (!nm.empty() && (nm.back() == '\r' || nm.back() == ' ')) nm.pop_back();
                if (s == 0 || s == 1) seatName[s] = nm;
            } else if (line.rfind("S ", 0) == 0) {
                for (char& ch : line) if (ch == '|') ch = ' ';
                std::istringstream iss(line); char tag; Frame fr{};
                iss >> tag >> fr.t;
                for (int k = 0; k < 2; ++k) {
                    i64 face, deadt, cause, killer, msg, kills;
                    iss >> fr.p[k].alive >> fr.p[k].x >> fr.p[k].y >> fr.p[k].vx >> fr.p[k].vy >> face
                        >> fr.p[k].st >> fr.p[k].timer >> fr.p[k].ax >> fr.p[k].ay >> fr.p[k].cd >> fr.p[k].expose
                        >> kills >> msg >> fr.vism[k] >> deadt >> cause >> killer;
                }
                for (int k = 0; k < 2; ++k)
                    iss >> fr.d[k].st >> fr.d[k].x >> fr.d[k].y >> fr.d[k].vx >> fr.d[k].vy >> fr.d[k].left >> fr.d[k].age;
                if (fr.p[0].alive && fr.p[1].alive) frames.push_back(fr);
            } else if (line.rfind("A ", 0) == 0) {
                for (char& ch : line) if (ch == '|') ch = ' ';
                std::istringstream iss(line); char tag; int tt = -1;
                iss >> tag >> tt;
                if (!frames.empty() && frames.back().t == tt) {
                    for (int k = 0; k < 2; ++k)
                        iss >> frames.back().act[k].mx >> frames.back().act[k].my
                            >> frames.back().act[k].act >> frames.back().act[k].ax
                            >> frames.back().act[k].ay >> frames.back().act[k].msg;
                    frames.back().hasAct = true;
                }
            } else if (line.rfind("END ", 0) == 0) {
                std::istringstream iss(line); std::string tag; iss >> tag >> endSteps >> winner;
            }
        }

        if (frames.size() < 15 || winner < -1 || winner > 1) continue;
        auto it = mapCache.find(mapName);
        if (it == mapCache.end()) continue;
        const MapGeom& mg = *(it->second);
        GameInfo gi{}; gi.cfg = defCf; gi.map = std::make_shared<Map>(mg.baseM);

        ++nGames;
        const int T = int(frames.size());
        const int lagCfg = int(defCf.delay);

        // Extract BOTH seats as separate contiguous episodes (so Value head is 100% balanced 50/50 W/L!)
        for (int seat = 0; seat < 2; ++seat) {
            const int opp = 1 - seat;
            const float tierW = botTierWeight(seatName[seat]);
            const bool isWin = (winner == seat);
            const bool isDraw = (winner == -1);
            const float yWin = isWin ? 1.0f : (isDraw ? 0.0f : -1.0f);
            // Policy weight: Top-4 always taught (even on losses at 0.8x!), winners boosted 1.35x, lower-tier losers only for Value/Aux (pol_w=0.15)
            float basePolW = tierW * (isWin ? 1.35f : (tierW >= 1.9f ? 0.85f : (isDraw ? 0.65f : 0.15f)));

            Tracker tr;
            tr.reset(gi, opp);
            int curEp = epId++;

            for (int fi = 0; fi < T; ++fi) {
                const Frame& cur = frames[size_t(fi)];
                const int now = cur.t;
                const int lag = std::min(now, lagCfg);
                const int refIdx = std::max(0, fi - lag);
                const Frame& lagged = frames[size_t(refIdx)];

                Player me = cur.p[seat]; me.vis = 1;
                Dart myD = cur.d[seat];
                Player en = lagged.p[opp];
                Dart enD = lagged.d[opp];
                // Exact visibility from replay vismask at lagged tick
                const bool oppVis = ((lagged.vism[opp] >> seat) & 1) != 0;
                en.vis = oppVis ? 1 : 0;

                tr.update(mg, now, me, myD, en, enD, lag);
                if (!cur.hasAct) continue;

                SampleRec rec{};
                FrameCtx ctx{};
                extractObs(mg, tr, me, myD, en, enD, now, rec.x, ctx);
                std::memcpy(rec.ac_mask, ctx.acMask, 5);

                const Action& a = cur.act[seat];
                const Action& oa = cur.act[opp];
                int actBin = (a.act >= 0 && a.act < N_ACT && ctx.acMask[a.act]) ? int(a.act) : A_NONE;
                int oppActBin = (oa.act >= 0 && oa.act < N_ACT) ? int(oa.act) : A_NONE;

                // Encode move bin
                int mvBin = -1;
                if (ctx.canMove) {
                    if (a.mx == 0 && a.my == 0) mvBin = 0;
                    else {
                        V2 mv{double(a.mx), double(a.my)};
                        double lx = mv.dot(ctx.ux), ly = mv.dot(ctx.uy);
                        mvBin = 1 + nearestCompass16(std::atan2(ly, lx));
                    }
                }
                int thBin = -1, mlBin = -1, daBin = -1;
                if (actBin == A_THROW && (a.ax != 0 || a.ay != 0)) {
                    V2 av{double(a.ax), double(a.ay)};
                    double deg = std::atan2(av.dot(ctx.uy), av.dot(ctx.ux)) * (180.0 / PI);
                    thBin = nearestThrow360(deg);
                    ++totalThrows;
                    if (std::fabs(deg) > 60.0) ++offAxisThrows;
                } else if (actBin == A_MELEE && (a.ax != 0 || a.ay != 0)) {
                    V2 av{double(a.ax), double(a.ay)};
                    mlBin = nearestCompass16(std::atan2(av.dot(ctx.uy), av.dot(ctx.ux)));
                } else if (actBin == A_DASH && (a.ax != 0 || a.ay != 0)) {
                    V2 av{double(a.ax), double(a.ay)};
                    daBin = nearestCompass16(std::atan2(av.dot(ctx.uy), av.dot(ctx.ux)));
                }

                rec.move_bin = int16_t(mvBin);
                rec.act_bin = int16_t(actBin);
                rec.throw_bin = int16_t(thBin);
                rec.melee_bin = int16_t(mlBin);
                rec.dash_bin = int16_t(daBin);
                rec.opp_act_bin = int16_t(oppActBin);
                rec.pol_w = basePolW;
                // Smoothly discounted outcome target for crisp Value calibration (gamma = 0.994)
                rec.y_val = yWin * float(std::pow(0.994, double(std::max(0, endSteps - now))));
                rec.y_win = yWin;
                rec.ep_id = curEp;
                rec.step_idx = fi;

                ofs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
                ++nSamples;
                ++actCnt[actBin];
            }
        }
    }

    std::printf("Extracted %zu unique Top-20 games -> %d episodes, %zu frames (%zu bytes/rec)\n",
                nGames, epId, nSamples, sizeof(SampleRec));
    std::printf("Actions: NONE=%zu THROW=%zu (off-axis >60deg: %zu = %.1f%%!) MELEE=%zu DASH=%zu RECALL=%zu\n",
                actCnt[0], actCnt[1], offAxisThrows, 100.0 * offAxisThrows / std::max<size_t>(1, totalThrows),
                actCnt[2], actCnt[3], actCnt[4]);
    return 0;
}
