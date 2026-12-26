// dqikfire (26.12, scratch/dqi_kfire; copy of medal_track/dqisim_dbg.cpp): --watch TIDS.tsv --khist OUT.tsv records, for
// each watched Toffoli-like gate (index among CCX/CCZ/CSWAP, first column of the TSV after a header line), how often it
// fires (CCX: both controls 1 on an active shot; CCZ: all three 1) by the shot's error weight k.
// dqisim_dbg (scratch copy of tools/dqisim.cpp, 25.12): adds mode "one" that tracks the last writes of one lane.
// dqisim: bit-parallel classical simulator for DQI kmx circuits (values and phase), with per-Toffoli statistics.
//
// Every shot is a computational basis state, so the circuit acts classically: qubit values, classical bits and the
// phase bit are simulated exactly, 64 shots per machine word and W words per pass.  HMR q b draws a uniform bit b,
// flips the phase by q*b and resets q.  Gates under `if bN` or inside PUSH_CONDITION act only where the condition holds;
// executed Toffoli-like gates (CCX, CCZ, CSWAP) are counted per shot, as the official simulator does.
//
// Shots come from the same distribution as verifiers/dqi (error weight k with probability w_k^2, k uniform positions,
// uniform nonzero values, uniform MBUC words), or from a file written by tools/dqi_shots.py (official sampler).
//
//   g++ -O3 -march=native -std=c++17 -pthread -o dqisim tools/dqisim.cpp
//   dqisim compile circuit.kmx circuit.ops                      parse once into a binary op file
//   dqisim run circuit.ops tables.bin SHOTS SEED [opts]          sample SHOTS shots (multiple of 1024)
//   dqisim file circuit.ops tables.bin shots.bin [opts]          use pre-drawn shots
//     opts: --threads N   --stress (k uniform in 0..35)   --stats out.bin (per-Toffoli implication counts)
//     stats.bin: u64 n, u64 shots, then n x 6 u64.  CCX a b t: active, a~b, b~a, ab, t!=ab, t.
//                CCZ a b c: active, ab~c, ac~b, bc~a, abc, 0.
//           --fails out.txt (shot index, k of failed shots)
//
// tables.bin (tools/dqi_shots.py tables): int32 m, n, degree, kmax; float64 weight_probs[kmax+1];
//   int32 antilog[order], log[order+1].
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using namespace std;
typedef uint64_t u64;

enum : uint8_t { X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_ };
struct Op { uint8_t code, cond; uint16_t pad; uint32_t a, b, c, cb; };
static_assert(sizeof(Op) == 20, "op size");

struct Circ {
    vector<Op> ops;
    uint32_t nq = 0, nb = 0;
    vector<vector<uint32_t>> S, E;   // syndrome qubits, MBUC bits, little-endian
};

static uint32_t num(const string& t) { return (uint32_t)strtoul(t.c_str() + 1, nullptr, 10); }

static void compile(const char* in, const char* out) {
    ifstream f(in);
    string line;
    Circ c;
    map<uint32_t, string> rname;
    map<uint32_t, vector<uint32_t>> rq, rb;
    static const map<string, uint8_t> codes = {{"X", X_}, {"CX", CX_}, {"CCX", CCX_}, {"Z", Z_}, {"CZ", CZ_},
        {"CCZ", CCZ_}, {"SWAP", SWAP_}, {"CSWAP", CSWAP_}, {"R", R_}, {"HMR", HMR_}, {"BIT_INVERT", BINV_},
        {"BIT_STORE0", BS0_}, {"BIT_STORE1", BS1_}, {"NEG", NEG_}, {"PUSH_CONDITION", PUSH_}, {"POP_CONDITION", POP_}};
    vector<string> tk;
    size_t lines = 0;
    while (getline(f, line)) {
        lines++;
        tk.clear();
        istringstream ss(line);
        string t;
        while (ss >> t) tk.push_back(t);
        if (tk.empty()) continue;
        if (tk[0] == "REGISTER") {
            string nm = line.substr(line.find('"') + 1);
            nm = nm.substr(0, nm.find('"'));
            rname[num(tk[1])] = nm;
            continue;
        }
        if (tk[0] == "APPEND_TO_REGISTER") {
            uint32_t r = num(tk[2]);
            if (tk[1][0] == 'q') rq[r].push_back(num(tk[1])); else rb[r].push_back(num(tk[1]));
            if (tk[1][0] == 'q') c.nq = max(c.nq, num(tk[1]) + 1); else c.nb = max(c.nb, num(tk[1]) + 1);
            continue;
        }
        auto it = codes.find(tk[0]);
        if (it == codes.end()) { fprintf(stderr, "unknown op at line %zu: %s\n", lines, line.c_str()); exit(2); }
        Op o{};
        o.code = it->second;
        vector<uint32_t> args;
        for (size_t i = 1; i < tk.size(); i++) {
            if (tk[i] == "if") { o.cond = 1; o.cb = num(tk[i + 1]); c.nb = max(c.nb, o.cb + 1); break; }
            uint32_t v = num(tk[i]);
            if (tk[i][0] == 'q') c.nq = max(c.nq, v + 1);
            else if (tk[i][0] == 'b') c.nb = max(c.nb, v + 1);
            else { fprintf(stderr, "bad operand at line %zu: %s\n", lines, line.c_str()); exit(2); }
            args.push_back(v);
        }
        if (args.size() > 0) o.a = args[0];
        if (args.size() > 1) o.b = args[1];
        if (args.size() > 2) o.c = args[2];
        c.ops.push_back(o);
    }
    for (auto& [r, nm] : rname) {
        if (nm[0] == 'S') { size_t i = stoul(nm.substr(1)); if (c.S.size() <= i) c.S.resize(i + 1); c.S[i] = rq[r]; }
        else if (nm[0] == 'E') { size_t i = stoul(nm.substr(1)); if (c.E.size() <= i) c.E.resize(i + 1); c.E[i] = rb[r]; }
    }
    FILE* g = fopen(out, "wb");
    uint64_t n = c.ops.size();
    uint32_t ns = c.S.size(), ne = c.E.size();
    fwrite(&n, 8, 1, g); fwrite(&c.nq, 4, 1, g); fwrite(&c.nb, 4, 1, g); fwrite(&ns, 4, 1, g); fwrite(&ne, 4, 1, g);
    for (auto& v : c.S) { uint32_t k = v.size(); fwrite(&k, 4, 1, g); fwrite(v.data(), 4, k, g); }
    for (auto& v : c.E) { uint32_t k = v.size(); fwrite(&k, 4, 1, g); fwrite(v.data(), 4, k, g); }
    fwrite(c.ops.data(), sizeof(Op), n, g);
    fclose(g);
    size_t tof = 0;
    for (auto& o : c.ops) tof += (o.code == CCX_ || o.code == CCZ_ || o.code == CSWAP_);
    printf("compiled %zu lines: %llu ops, %u qubits, %u bits, %u S, %u E, %zu Toffoli-like\n", lines,
           (unsigned long long)n, c.nq, c.nb, ns, ne, tof);
}

static Circ load(const char* path) {
    Circ c;
    FILE* g = fopen(path, "rb");
    if (!g) { perror(path); exit(2); }
    uint64_t n; uint32_t ns, ne;
    if (fread(&n, 8, 1, g) != 1 || fread(&c.nq, 4, 1, g) != 1 || fread(&c.nb, 4, 1, g) != 1 ||
        fread(&ns, 4, 1, g) != 1 || fread(&ne, 4, 1, g) != 1) { fprintf(stderr, "bad ops file\n"); exit(2); }
    auto rd = [&](vector<vector<uint32_t>>& R, uint32_t cnt) {
        R.resize(cnt);
        for (auto& v : R) { uint32_t k; if (fread(&k, 4, 1, g) != 1) exit(2); v.resize(k); if (fread(v.data(), 4, k, g) != k) exit(2); }
    };
    rd(c.S, ns); rd(c.E, ne);
    c.ops.resize(n);
    if (fread(c.ops.data(), sizeof(Op), n, g) != n) { fprintf(stderr, "short ops file\n"); exit(2); }
    fclose(g);
    return c;
}

struct Tables { int m, n, degree, kmax; vector<double> wp; vector<int> antilog, logt; };
static Tables load_tables(const char* path) {
    Tables t;
    FILE* g = fopen(path, "rb");
    if (!g) { perror(path); exit(2); }
    int hdr[4];
    if (fread(hdr, 4, 4, g) != 4) exit(2);
    t.m = hdr[0]; t.n = hdr[1]; t.degree = hdr[2]; t.kmax = hdr[3];
    t.wp.resize(t.kmax + 1);
    if (fread(t.wp.data(), 8, t.kmax + 1, g) != (size_t)t.kmax + 1) exit(2);
    int order = (1 << t.degree) - 1;
    t.antilog.resize(order); t.logt.resize(order + 1);
    if (fread(t.antilog.data(), 4, order, g) != (size_t)order || fread(t.logt.data(), 4, order + 1, g) != (size_t)order + 1) exit(2);
    fclose(g);
    return t;
}

// One shot: syndromes (n), MBUC words (m), expected phase, error weight.
struct Shot { vector<uint16_t> syn, mbuc; uint8_t phase; uint8_t k; };

struct Rng {  // xoshiro256**
    u64 s[4];
    explicit Rng(u64 seed) { for (auto& x : s) { seed += 0x9E3779B97F4A7C15ull; u64 z = seed; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; x = z ^ (z >> 31); } }
    static u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    u64 next() { u64 r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (u64)n) >> 32); }
};

static void draw(const Tables& t, Rng& r, bool stress, Shot& s) {
    int order = (1 << t.degree) - 1;
    int k;
    if (stress) k = (int)r.below(t.kmax + 1);
    else {
        double u = r.uni(), acc = 0; k = t.kmax;
        for (int i = 0; i <= t.kmax; i++) { acc += t.wp[i]; if (u < acc) { k = i; break; } }
    }
    s.k = (uint8_t)k;
    s.mbuc.resize(t.m);
    for (auto& x : s.mbuc) x = (uint16_t)r.below(order + 1);
    s.syn.assign(t.n, 0);
    int pos[64], val[64];
    for (int i = 0; i < k; i++) {
        for (;;) { int p = (int)r.below(t.m); bool dup = false; for (int j = 0; j < i; j++) dup |= pos[j] == p; if (!dup) { pos[i] = p; break; } }
        val[i] = 1 + (int)r.below(order);
    }
    int par = 0;
    for (int i = 0; i < k; i++) {
        par ^= __builtin_popcount(val[i] & s.mbuc[pos[i]]) & 1;
        for (int row = 1; row <= t.n; row++)
            s.syn[row - 1] ^= (uint16_t)t.antilog[(t.logt[val[i]] + (long)row * pos[i]) % order];
    }
    s.phase = (uint8_t)par;
}

constexpr int W = 16;  // words per pass: 1,024 shots
static int TRACK = -1;                       // lane to track, -1 = none
static vector<vector<long long>> HIST;       // per qubit: op indices where the tracked lane changed (last 24)
static vector<long long> CHANGES;            // per qubit: number of changes
static vector<pair<long long, uint32_t>> UNIQ;
struct CczRec { long long op; uint32_t a, b, c; uint8_t va, vb, vc, act; };
static vector<CczRec> CCZS;  // every CCZ op: the tracked lane's control values  // ops after which a written wire is nonzero only in the tracked lane
constexpr int SW = 6;  // stats words per Toffoli-like op
static vector<int> WIDX; static int NW = 0;
struct Result {
    u64 shots = 0, toffoli = 0, val_err = 0, ph_err = 0;
    vector<u64> fail_by_k = vector<u64>(64), shots_by_k = vector<u64>(64);
    vector<u64> stats;  // per Toffoli-like op: active, then pattern counts
    vector<u64> opcount;  // executed (active-shot) count per op code, with --opcounts
    vector<pair<u64, int>> fails;
    vector<u64> khist;  // NW x 64
};

static void simulate(const Circ& c, const vector<Shot>& shots, u64 base_index, u64 seed, bool want_stats, Result& res, vector<u64>& qv, vector<u64>& bv) {
    const int nshots = (int)shots.size();  // <= 64*W
    std::fill(qv.begin(), qv.end(), 0); std::fill(bv.begin(), bv.end(), 0);
    auto setbit = [&](vector<u64>& v, uint32_t idx, int s) { v[(size_t)idx * W + (s >> 6)] |= 1ull << (s & 63); };
    for (int s = 0; s < nshots; s++) {
        for (size_t i = 0; i < c.S.size(); i++) for (size_t j = 0; j < c.S[i].size(); j++) if (shots[s].syn[i] >> j & 1) setbit(qv, c.S[i][j], s);
        for (size_t i = 0; i < c.E.size(); i++) for (size_t j = 0; j < c.E[i].size(); j++) if (shots[s].mbuc[i] >> j & 1) setbit(bv, c.E[i][j], s);
    }
    u64 valid[W];
    for (int w = 0; w < W; w++) { int lo = w * 64; valid[w] = nshots >= lo + 64 ? ~0ull : nshots <= lo ? 0 : ((1ull << (nshots - lo)) - 1); }
    u64 ph[W] = {0}, cur[W];
    memcpy(cur, valid, sizeof cur);
    vector<u64> stack;
    Rng rng(seed);
    u64 tcount = 0;
    size_t tid = 0;
    u64* st = want_stats ? res.stats.data() : nullptr;
    int lk[64 * W]; for (int s = 0; s < 64 * W; s++) lk[s] = s < nshots ? shots[s].k : 0;
    auto khadd = [&](size_t t, const u64* m) { int wi = WIDX[t]; for (int w = 0; w < W; w++) { u64 x = m[w]; while (x) { int b = __builtin_ctzll(x); x &= x - 1; res.khist[(size_t)wi * 64 + lk[w * 64 + b]]++; } } };
    if (TRACK >= 0) { HIST.assign(c.nq, {}); CHANGES.assign(c.nq, 0); UNIQ.clear(); CCZS.clear(); }
    const int tw = TRACK >= 0 ? TRACK >> 6 : 0; const u64 tb = TRACK >= 0 ? 1ull << (TRACK & 63) : 0;
    for (size_t oi = 0; oi < c.ops.size(); oi++) {
        const Op& o = c.ops[oi];
        u64 act[W];
        uint32_t tq0 = UINT32_MAX, tq1 = UINT32_MAX; bool before0 = false, before1 = false;
        if (TRACK >= 0) {
            switch (o.code) { case X_: case R_: case HMR_: tq0 = o.a; break; case CX_: tq0 = o.b; break; case CCX_: tq0 = o.c; break;
                case SWAP_: tq0 = o.a; tq1 = o.b; break; case CSWAP_: tq0 = o.b; tq1 = o.c; break; default: break; }
            if (tq0 != UINT32_MAX) before0 = qv[(size_t)tq0 * W + tw] & tb;
            if (tq1 != UINT32_MAX) before1 = qv[(size_t)tq1 * W + tw] & tb;
        }
        if (o.code == PUSH_) {
            stack.insert(stack.end(), cur, cur + W);
            const u64* cb = &bv[(size_t)o.cb * W];
            for (int w = 0; w < W; w++) cur[w] &= o.cond ? cb[w] : ~0ull;
            continue;
        }
        if (o.code == POP_) { memcpy(cur, &stack[stack.size() - W], sizeof cur); stack.resize(stack.size() - W); continue; }
        if (o.cond) { const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = cur[w] & cb[w]; }
        else memcpy(act, cur, sizeof act);
        if (TRACK >= 0 && o.code == CCZ_) {
            auto bit = [&](uint32_t q) -> uint8_t { return (qv[(size_t)q * W + tw] & tb) ? 1 : 0; };
            CCZS.push_back({(long long)oi, o.a, o.b, o.c, bit(o.a), bit(o.b), bit(o.c), (uint8_t)((act[tw] & tb) ? 1 : 0)});
        }
        if (res.opcount.size()) for (int w = 0; w < W; w++) res.opcount[o.code] += __builtin_popcountll(act[w]);
        u64* A = &qv[(size_t)o.a * W];
        switch (o.code) {
        case X_: for (int w = 0; w < W; w++) A[w] ^= act[w]; break;
        case CX_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & A[w]; break; }
        case CCX_: {
            u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
            if (st) {
                u64* s5 = st + tid * SW;
                for (int w = 0; w < W; w++) {
                    u64 a = act[w] & A[w], b = act[w] & B[w];
                    s5[0] += __builtin_popcountll(act[w]); s5[1] += __builtin_popcountll(a & ~b);
                    s5[2] += __builtin_popcountll(b & ~a); s5[3] += __builtin_popcountll(a & b);
                    s5[4] += __builtin_popcountll(act[w] & (C[w] ^ (A[w] & B[w])));  // target != a&b: not an uncompute
                    s5[5] += __builtin_popcountll(act[w] & C[w]);                    // target set before the gate
                }
            }
            if (NW && WIDX[tid] >= 0) { u64 m[W]; for (int w = 0; w < W; w++) m[w] = act[w] & A[w] & B[w]; khadd(tid, m); }
            for (int w = 0; w < W; w++) { C[w] ^= act[w] & A[w] & B[w]; tcount += __builtin_popcountll(act[w]); }
            tid++; break;
        }
        case Z_: for (int w = 0; w < W; w++) ph[w] ^= act[w] & A[w]; break;
        case CZ_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) ph[w] ^= act[w] & A[w] & B[w]; break; }
        case CCZ_: {
            u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
            if (st) {
                u64* s5 = st + tid * SW;
                for (int w = 0; w < W; w++) {
                    u64 a = act[w] & A[w], b = B[w], cc = C[w];
                    s5[0] += __builtin_popcountll(act[w]); s5[1] += __builtin_popcountll(a & b & ~cc);
                    s5[2] += __builtin_popcountll(a & cc & ~b); s5[3] += __builtin_popcountll(act[w] & b & cc & ~A[w]);
                    s5[4] += __builtin_popcountll(a & b & cc);
                }
            }
            if (NW && WIDX[tid] >= 0) { u64 m[W]; for (int w = 0; w < W; w++) m[w] = act[w] & A[w] & B[w] & C[w]; khadd(tid, m); }
            for (int w = 0; w < W; w++) { ph[w] ^= act[w] & A[w] & B[w] & C[w]; tcount += __builtin_popcountll(act[w]); }
            tid++; break;
        }
        case SWAP_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 t = (A[w] ^ B[w]) & act[w]; A[w] ^= t; B[w] ^= t; } break; }
        case CSWAP_: {
            u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
            for (int w = 0; w < W; w++) { u64 t = (B[w] ^ C[w]) & act[w] & A[w]; B[w] ^= t; C[w] ^= t; tcount += __builtin_popcountll(act[w]); }
            tid++; break;
        }
        case R_: for (int w = 0; w < W; w++) { ph[w] ^= act[w] & A[w] & rng.next(); A[w] &= ~act[w]; } break;  // a reset of a 1 randomises the phase (official simulator)
        case HMR_: {
            u64* Bb = &bv[(size_t)o.b * W];
            for (int w = 0; w < W; w++) { u64 r = rng.next(); ph[w] ^= act[w] & A[w] & r; Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); A[w] &= ~act[w]; }
            break;
        }
        case BINV_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
        case BS0_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
        case BS1_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
        case NEG_: for (int w = 0; w < W; w++) ph[w] ^= act[w]; break;
        }
        if (TRACK >= 0) {
            auto note = [&](uint32_t q, bool before) {
                bool after = qv[(size_t)q * W + tw] & tb;
                if (after && UNIQ.size() < 400) {
                    bool others = false; const u64* v = &qv[(size_t)q * W];
                    for (int w = 0; w < W && !others; w++) others = (w == tw ? (v[w] & ~tb) : v[w]) != 0;
                    if (!others) UNIQ.push_back({(long long)oi, q});
                }
                if (after != before) { CHANGES[q]++; auto& h = HIST[q]; h.push_back((long long)oi * 2 + after); if (h.size() > 24) h.erase(h.begin()); }
            };
            if (tq0 != UINT32_MAX) note(tq0, before0);
            if (tq1 != UINT32_MAX) note(tq1, before1);
        }
    }
    // check: syndromes restored, every other qubit zero, phase as expected
    vector<char> isS(c.nq, 0);
    for (auto& v : c.S) for (auto q : v) isS[q] = 1;
    u64 bad[W] = {0};
    for (uint32_t q = 0; q < c.nq; q++) if (!isS[q]) for (int w = 0; w < W; w++) bad[w] |= qv[(size_t)q * W + w];
    for (int s = 0; s < nshots; s++) {
        int w = s >> 6; u64 bit = 1ull << (s & 63);
        bool ve = bad[w] & bit;
        for (size_t i = 0; i < c.S.size() && !ve; i++)
            for (size_t j = 0; j < c.S[i].size(); j++) {
                bool v = qv[(size_t)c.S[i][j] * W + w] & bit;
                if (v != (bool)(shots[s].syn[i] >> j & 1)) { ve = true; break; }
            }
        bool pe = !ve && (((ph[w] & bit) != 0) != (bool)shots[s].phase);
        res.shots_by_k[shots[s].k]++;
        if (ve || pe) { res.fail_by_k[shots[s].k]++; res.fails.push_back({base_index + s, shots[s].k}); }
        res.val_err += ve; res.ph_err += pe;
    }
    res.shots += nshots; res.toffoli += tcount;
}

static void run_one(const Circ& c, const Tables& t, u64 seed, u64 index, bool stress) {
    const u64 per = 64 * W; u64 blk = index / per; int lane = (int)(index % per);
    vector<Shot> shots(per);
    Rng r(seed * 1000003ull + blk); for (auto& s : shots) draw(t, r, stress, s);
    Result res; vector<u64> qv((size_t)c.nq * W), bv((size_t)c.nb * W);
    TRACK = lane;
    simulate(c, shots, blk * per, seed * 7919ull + blk * 104729ull + 17, false, res, qv, bv);
    printf("shot %llu (block %llu lane %d) k %d: block value_errors %llu phase_errors %llu\n", (unsigned long long)index,
           (unsigned long long)blk, lane, shots[lane].k, (unsigned long long)res.val_err, (unsigned long long)res.ph_err);
    bool failed = false; for (auto& f : res.fails) failed |= f.first == index;
    printf("tracked shot failed: %s\n", failed ? "YES" : "no");
    vector<char> isS(c.nq, 0); for (auto& v : c.S) for (auto q : v) isS[q] = 1;
    int nd = 0;
    for (uint32_t q = 0; q < c.nq; q++) {
        bool v = qv[(size_t)q * W + (lane >> 6)] & (1ull << (lane & 63));
        bool want = false;
        if (isS[q]) { for (size_t i = 0; i < c.S.size(); i++) for (size_t j = 0; j < c.S[i].size(); j++) if (c.S[i][j] == q) want = shots[lane].syn[i] >> j & 1; }
        if (v != want) {
            nd++;
            printf("  dirty q%u (%s) changes %lld last:", q, isS[q] ? "S" : "anc", CHANGES[q]);
            for (auto h : HIST[q]) printf(" %lld%s", h / 2, h & 1 ? "+" : "-");
            printf("\n");
        }
    }
    printf("dirty qubits: %d\n", nd);
    { FILE* g = fopen("ccz_trace.tsv", "w"); for (auto& r : CCZS) fprintf(g, "%lld\t%u\t%u\t%u\t%d\t%d\t%d\t%d\n", r.op, r.a, r.b, r.c, r.va, r.vb, r.vc, r.act); fclose(g);
      printf("CCZ ops traced: %zu (ccz_trace.tsv)\n", CCZS.size()); }
    printf("unique-nonzero writes (wire nonzero only in this lane): %zu (first 60):", UNIQ.size());
    for (size_t i = 0; i < UNIQ.size() && i < 60; i++) printf(" %lld:q%u", UNIQ[i].first, UNIQ[i].second);
    printf("\n");
}

int main(int argc, char** argv) {
    if (argc >= 6 && !strcmp(argv[1], "one")) {
        Circ c = load(argv[2]); Tables t = load_tables(argv[3]);
        bool stress = argc >= 7 && !strcmp(argv[6], "--stress");
        run_one(c, t, strtoull(argv[4], nullptr, 10), strtoull(argv[5], nullptr, 10), stress);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "compile")) { compile(argv[2], argv[3]); return 0; }
    if (argc < 5) { fprintf(stderr, "usage: see header\n"); return 2; }
    string mode = argv[1];
    Circ c = load(argv[2]);
    Tables t = load_tables(argv[3]);
    int threads = 14; bool stress = false, opcounts = false; const char* stats_out = nullptr; const char* fails_out = nullptr;
    const char* watch_in = nullptr; const char* khist_out = nullptr; vector<long long> wlist;
    u64 nshots = 0, seed = 1;
    vector<Shot> filed;
    int ai = 5;
    if (mode == "run") { nshots = strtoull(argv[4], nullptr, 10); seed = strtoull(argv[5], nullptr, 10); ai = 6; }
    else if (mode == "file") {
        FILE* g = fopen(argv[4], "rb");
        int32_t n; if (fread(&n, 4, 1, g) != 1) return 2;
        filed.resize(n);
        for (auto& s : filed) { s.syn.resize(t.n); if (fread(s.syn.data(), 2, t.n, g) != (size_t)t.n) return 2; }
        for (auto& s : filed) { s.mbuc.resize(t.m); if (fread(s.mbuc.data(), 2, t.m, g) != (size_t)t.m) return 2; }
        for (auto& s : filed) { if (fread(&s.phase, 1, 1, g) != 1) return 2; }
        for (auto& s : filed) { if (fread(&s.k, 1, 1, g) != 1) return 2; }
        fclose(g);
        nshots = filed.size();
    } else { fprintf(stderr, "unknown mode\n"); return 2; }
    for (int i = ai; i < argc; i++) {
        string a = argv[i];
        if (a == "--threads") threads = atoi(argv[++i]);
        else if (a == "--stress") stress = true;
        else if (a == "--stats") stats_out = argv[++i];
        else if (a == "--fails") fails_out = argv[++i];
        else if (a == "--seed") seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--opcounts") opcounts = true;
        else if (a == "--watch") watch_in = argv[++i];
        else if (a == "--khist") khist_out = argv[++i];
    }
    size_t ntof = 0;
    for (auto& o : c.ops) ntof += (o.code == CCX_ || o.code == CCZ_ || o.code == CSWAP_);
    if (watch_in) {
        WIDX.assign(ntof, -1); ifstream f(watch_in); string line; getline(f, line);
        while (getline(f, line)) { if (line.empty()) continue; long long t = atoll(line.c_str()); if (t >= 0 && (size_t)t < ntof && WIDX[t] < 0) { WIDX[t] = NW++; wlist.push_back(t); } }
        fprintf(stderr, "watching %d gates\n", NW);
    }
    const u64 per = 64 * W, nblocks = (nshots + per - 1) / per;
    atomic<u64> next{0};
    vector<Result> res(threads);
    for (auto& r : res) { if (stats_out) r.stats.assign(ntof * SW, 0); if (opcounts) r.opcount.assign(16, 0); r.khist.assign((size_t)NW * 64, 0); }
    auto worker = [&](int id) {
        vector<u64> qv((size_t)c.nq * W), bv((size_t)c.nb * W);
        vector<Shot> shots;
        for (;;) {
            u64 blk = next++;
            if (blk >= nblocks) break;
            u64 lo = blk * per, hi = min(nshots, lo + per);
            shots.resize(hi - lo);
            if (mode == "file") for (u64 s = lo; s < hi; s++) shots[s - lo] = filed[s];
            else { Rng r(seed * 1000003ull + blk); for (auto& s : shots) draw(t, r, stress, s); }
            simulate(c, shots, lo, seed * 7919ull + blk * 104729ull + 17, stats_out != nullptr, res[id], qv, bv);
        }
    };
    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(worker, i);
    for (auto& x : th) x.join();
    Result tot;
    if (stats_out) tot.stats.assign(ntof * SW, 0);
    for (auto& r : res) {
        tot.shots += r.shots; tot.toffoli += r.toffoli; tot.val_err += r.val_err; tot.ph_err += r.ph_err;
        for (int k = 0; k < 64; k++) { tot.fail_by_k[k] += r.fail_by_k[k]; tot.shots_by_k[k] += r.shots_by_k[k]; }
        for (size_t i = 0; i < r.stats.size(); i++) tot.stats[i] += r.stats[i];
        tot.fails.insert(tot.fails.end(), r.fails.begin(), r.fails.end());
    }
    printf("shots %llu  value_errors %llu  phase_errors %llu  mean_toffoli %.4f\n", (unsigned long long)tot.shots,
           (unsigned long long)tot.val_err, (unsigned long long)tot.ph_err, (double)tot.toffoli / tot.shots);
    if (opcounts) {
        static const char* names[16] = {"X", "CX", "CCX", "Z", "CZ", "CCZ", "SWAP", "CSWAP", "R", "HMR", "BIT_INVERT",
                                        "BIT_STORE0", "BIT_STORE1", "NEG", "PUSH", "POP"};
        vector<u64> oc(16, 0);
        for (auto& r : res) for (int i = 0; i < 16; i++) oc[i] += r.opcount[i];
        printf("per-shot op counts:");
        for (int i = 0; i < 14; i++) printf(" %s=%.3f", names[i], (double)oc[i] / tot.shots);
        printf("\n");
    }
    printf("failures by k:");
    for (int k = 0; k < 64; k++) if (tot.fail_by_k[k]) printf(" k%d:%llu/%llu", k, (unsigned long long)tot.fail_by_k[k], (unsigned long long)tot.shots_by_k[k]);
    printf("\n");
    if (stats_out) {
        FILE* g = fopen(stats_out, "wb");
        uint64_t n = ntof; fwrite(&n, 8, 1, g); fwrite(&tot.shots, 8, 1, g); fwrite(tot.stats.data(), 8, tot.stats.size(), g); fclose(g);
    }
    if (khist_out) {
        vector<u64> kh((size_t)NW * 64, 0); for (auto& r : res) for (size_t i = 0; i < kh.size(); i++) kh[i] += r.khist[i];
        FILE* g = fopen(khist_out, "w"); fprintf(g, "tid\ttotal\tmax_k\tmin_k\thist(k:count)\n");
        for (int wi = 0; wi < NW; wi++) { u64 tot2 = 0; int mx = -1, mn = 99; for (int k = 0; k < 64; k++) if (kh[(size_t)wi * 64 + k]) { tot2 += kh[(size_t)wi * 64 + k]; mx = k; if (mn == 99) mn = k; }
            fprintf(g, "%lld\t%llu\t%d\t%d\t", wlist[wi], (unsigned long long)tot2, mx, mn == 99 ? -1 : mn);
            for (int k = 0; k < 64; k++) if (kh[(size_t)wi * 64 + k]) fprintf(g, " %d:%llu", k, (unsigned long long)kh[(size_t)wi * 64 + k]);
            fprintf(g, "\n"); }
        fclose(g);
    }
    if (fails_out) {
        sort(tot.fails.begin(), tot.fails.end());
        FILE* g = fopen(fails_out, "w");
        for (auto& [i, k] : tot.fails) fprintf(g, "%llu %d\n", (unsigned long long)i, k);
        fclose(g);
    }
    return 0;
}
