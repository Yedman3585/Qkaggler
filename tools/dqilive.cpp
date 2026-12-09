// (shared code copied from dqisim.cpp)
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


// ---------------------------------------------------------------------------------------------------------------
// Optional snapshots: `dqilive circuit.ops tables.bin SEED PREFIX LO HI STEP` also writes the full qubit state (all shots)
// after every STEP-th op in [LO, HI) to PREFIX.snap: per snapshot u64 op index, then nq x W u64 words.
// dqilive: qubit liveness of a DQI circuit.  A qubit is live after an op when it is 1 in at least one of the
// simulated shots (2,048: 1,536 from the verifier distribution, 512 with k uniform in 0..35).  This is a lower bound
// on the qubits in use.  Writes
//   PREFIX.count  uint16 per op: live qubits after the op
//   PREFIX.iv     uint32 triples (qubit, first op after which it is live, first op after which it is dead again)
// and prints the check of the run (syndromes restored, ancillas clean, phase).
//
//   g++ -O3 -march=native -std=c++17 -o dqilive tools/dqilive.cpp
//   dqilive circuit.ops tables.bin SEED PREFIX
constexpr int W = 32;

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: dqilive circuit.ops tables.bin SEED PREFIX\n"); return 2; }
    Circ c = load(argv[1]);
    Tables t = load_tables(argv[2]);
    u64 seed = strtoull(argv[3], nullptr, 10);
    string prefix = argv[4];
    u64 snap_lo = argc > 7 ? strtoull(argv[5], nullptr, 10) : 0, snap_hi = argc > 7 ? strtoull(argv[6], nullptr, 10) : 0;
    u64 snap_step = argc > 7 ? strtoull(argv[7], nullptr, 10) : 0;
    FILE* fs = snap_step ? fopen((prefix + ".snap").c_str(), "wb") : nullptr;
    const int nshots = 64 * W;
    vector<Shot> shots(nshots);
    { Rng r(seed); for (int s = 0; s < nshots; s++) draw(t, r, s >= 1536, shots[s]); }
    vector<u64> qv((size_t)c.nq * W, 0), bv((size_t)c.nb * W, 0);
    auto setbit = [&](vector<u64>& v, uint32_t idx, int s) { v[(size_t)idx * W + (s >> 6)] |= 1ull << (s & 63); };
    for (int s = 0; s < nshots; s++) {
        for (size_t i = 0; i < c.S.size(); i++) for (size_t j = 0; j < c.S[i].size(); j++) if (shots[s].syn[i] >> j & 1) setbit(qv, c.S[i][j], s);
        for (size_t i = 0; i < c.E.size(); i++) for (size_t j = 0; j < c.E[i].size(); j++) if (shots[s].mbuc[i] >> j & 1) setbit(bv, c.E[i][j], s);
    }
    vector<char> live(c.nq, 0);
    vector<uint32_t> since(c.nq, 0);
    uint32_t nlive = 0;
    auto isnz = [&](uint32_t q) { const u64* A = &qv[(size_t)q * W]; u64 o = 0; for (int w = 0; w < W; w++) o |= A[w]; return o != 0; };
    for (uint32_t q = 0; q < c.nq; q++) if (isnz(q)) { live[q] = 1; nlive++; }
    FILE* fc = fopen((prefix + ".count").c_str(), "wb");
    FILE* fi = fopen((prefix + ".iv").c_str(), "wb");
    vector<uint16_t> cbuf; cbuf.reserve(1 << 20);
    auto upd = [&](uint32_t q, uint32_t i) {
        bool nz = isnz(q);
        if (nz && !live[q]) { live[q] = 1; since[q] = i; nlive++; }
        else if (!nz && live[q]) { live[q] = 0; nlive--; uint32_t rec[3] = {q, since[q], i}; fwrite(rec, 4, 3, fi); }
    };
    u64 ph[W] = {0}, cur[W];
    for (int w = 0; w < W; w++) cur[w] = ~0ull;
    vector<u64> stack;
    Rng rng(seed * 7919ull + 17);
    u64 tcount = 0;
    uint32_t peak = nlive; u64 peak_at = 0;
    for (size_t i = 0; i < c.ops.size(); i++) {
        const Op& o = c.ops[i];
        u64 act[W];
        if (o.code == PUSH_) {
            stack.insert(stack.end(), cur, cur + W);
            const u64* cb = &bv[(size_t)o.cb * W];
            for (int w = 0; w < W; w++) cur[w] &= o.cond ? cb[w] : ~0ull;
        } else if (o.code == POP_) { memcpy(cur, &stack[stack.size() - W], sizeof cur); stack.resize(stack.size() - W); }
        else {
            if (o.cond) { const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = cur[w] & cb[w]; }
            else memcpy(act, cur, sizeof act);
            u64* A = &qv[(size_t)o.a * W];
            switch (o.code) {
            case X_: for (int w = 0; w < W; w++) A[w] ^= act[w]; upd(o.a, i); break;
            case CX_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & A[w]; upd(o.b, i); break; }
            case CCX_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
                for (int w = 0; w < W; w++) { C[w] ^= act[w] & A[w] & B[w]; tcount += __builtin_popcountll(act[w]); } upd(o.c, i); break; }
            case Z_: for (int w = 0; w < W; w++) ph[w] ^= act[w] & A[w]; break;
            case CZ_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) ph[w] ^= act[w] & A[w] & B[w]; break; }
            case CCZ_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
                for (int w = 0; w < W; w++) { ph[w] ^= act[w] & A[w] & B[w] & C[w]; tcount += __builtin_popcountll(act[w]); } break; }
            case SWAP_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 x = (A[w] ^ B[w]) & act[w]; A[w] ^= x; B[w] ^= x; } upd(o.a, i); upd(o.b, i); break; }
            case CSWAP_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
                for (int w = 0; w < W; w++) { u64 x = (B[w] ^ C[w]) & act[w] & A[w]; B[w] ^= x; C[w] ^= x; tcount += __builtin_popcountll(act[w]); } upd(o.b, i); upd(o.c, i); break; }
            case R_: for (int w = 0; w < W; w++) { ph[w] ^= act[w] & A[w] & rng.next(); A[w] &= ~act[w]; } upd(o.a, i); break;
            case HMR_: { u64* Bb = &bv[(size_t)o.b * W];
                for (int w = 0; w < W; w++) { u64 r = rng.next(); ph[w] ^= act[w] & A[w] & r; Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); A[w] &= ~act[w]; } upd(o.a, i); break; }
            case BINV_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
            case BS0_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
            case BS1_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
            case NEG_: for (int w = 0; w < W; w++) ph[w] ^= act[w]; break;
            }
        }
        if (fs && i >= snap_lo && i < snap_hi && (i - snap_lo) % snap_step == 0) {
            u64 idx = i; fwrite(&idx, 8, 1, fs); fwrite(qv.data(), 8, qv.size(), fs);
        }
        if (nlive > peak) { peak = nlive; peak_at = i; }
        cbuf.push_back((uint16_t)nlive);
        if (cbuf.size() == cbuf.capacity()) { fwrite(cbuf.data(), 2, cbuf.size(), fc); cbuf.clear(); }
    }
    fwrite(cbuf.data(), 2, cbuf.size(), fc); fclose(fc);
    for (uint32_t q = 0; q < c.nq; q++) if (live[q]) { uint32_t rec[3] = {q, since[q], (uint32_t)c.ops.size()}; fwrite(rec, 4, 3, fi); }
    fclose(fi);
    if (fs) fclose(fs);
    vector<char> isS(c.nq, 0);
    for (auto& v : c.S) for (auto q : v) isS[q] = 1;
    int ve = 0, pe = 0;
    for (int s = 0; s < nshots; s++) {
        int w = s >> 6; u64 bit = 1ull << (s & 63);
        bool bad = false;
        for (uint32_t q = 0; q < c.nq && !bad; q++) if (!isS[q] && (qv[(size_t)q * W + w] & bit)) bad = true;
        for (size_t i = 0; i < c.S.size() && !bad; i++)
            for (size_t j = 0; j < c.S[i].size(); j++)
                if (((qv[(size_t)c.S[i][j] * W + w] & bit) != 0) != (bool)(shots[s].syn[i] >> j & 1)) { bad = true; break; }
        ve += bad; pe += !bad && (((ph[w] & bit) != 0) != (bool)shots[s].phase);
    }
    printf("ops %zu qubits %u  peak live %u at op %llu  shots %d value_errors %d phase_errors %d mean_toffoli %.2f\n",
           c.ops.size(), c.nq, peak, (unsigned long long)peak_at, nshots, ve, pe, (double)tcount / nshots);
    return 0;
}
