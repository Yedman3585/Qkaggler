// dqi_dupscan (scratch, 25.12; shares the parser and shot sampler of tools/dqisim.cpp): finds Toffoli-like gates whose
// product is already held by a live wire (affine in its controls) or was computed earlier by a pure-compute CCX.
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


#include <unordered_map>
constexpr int W = 16;  // 1,024 shots, one block
static inline u64 mix(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x; }
static inline u64 hv(const u64* v) { u64 h = 0x1234567ull; for (int w = 0; w < W; w++) h = mix(h ^ (v[w] + 0x9E3779B97F4A7C15ull * (w + 1))); return h; }
static inline bool isz(const u64* v) { u64 o = 0; for (int w = 0; w < W; w++) o |= v[w]; return !o; }
static inline bool eq(const u64* a, const u64* b) { for (int w = 0; w < W; w++) if (a[w] != b[w]) return false; return true; }

struct Hist { size_t op; uint32_t t; uint32_t slot; };
struct Use { long long op = -1; uint32_t nread = 0, nphase1 = 0, nphase2 = 0, nphase3 = 0, nmeas = 0; bool uncond = true; };

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: dqi_dupscan circuit.ops tables.bin SEED out_prefix [--stress] [--block B]\n"); return 2; }
    Circ c = load(argv[1]); Tables t = load_tables(argv[2]);
    u64 seed = strtoull(argv[3], nullptr, 10); string pre = argv[4];
    bool stress = false; u64 blk = 0; vector<u64> dumpops; size_t dpos = 0;
    for (int i = 5; i < argc; i++) { string a = argv[i]; if (a == "--stress") stress = true; else if (a == "--block") blk = strtoull(argv[++i], nullptr, 10);
        else if (a == "--dump") { FILE* g = fopen(argv[++i], "r"); unsigned long long x; while (fscanf(g, "%llu", &x) == 1) dumpops.push_back(x); fclose(g); sort(dumpops.begin(), dumpops.end()); } }
    const int nshots = 64 * W;
    vector<Shot> shots(nshots);
    { Rng r(seed * 1000003ull + blk); for (auto& s : shots) draw(t, r, stress, s); }
    vector<u64> qv((size_t)c.nq * W, 0), bv((size_t)c.nb * W, 0);
    auto setbit = [&](vector<u64>& v, uint32_t idx, int s) { v[(size_t)idx * W + (s >> 6)] |= 1ull << (s & 63); };
    for (int s = 0; s < nshots; s++) {
        for (size_t i = 0; i < c.S.size(); i++) for (size_t j = 0; j < c.S[i].size(); j++) if (shots[s].syn[i] >> j & 1) setbit(qv, c.S[i][j], s);
        for (size_t i = 0; i < c.E.size(); i++) for (size_t j = 0; j < c.E[i].size(); j++) if (shots[s].mbuc[i] >> j & 1) setbit(bv, c.E[i][j], s);
    }
    u64 ones[W]; for (int w = 0; w < W; w++) ones[w] = ~0ull;
    u64 cur[W]; memcpy(cur, ones, sizeof cur);
    vector<u64> stack;
    Rng rng(seed * 7919ull + blk * 104729ull + 17);
    // live map: value hash -> qubits holding it (nonzero values only)
    unordered_map<u64, vector<uint32_t>> qmap; qmap.reserve(4096);
    vector<u64> qh(c.nq, 0); vector<char> nz(c.nq, 0);
    long live = 0;
    auto qins = [&](uint32_t q) {
        const u64* v = &qv[(size_t)q * W];
        nz[q] = !isz(v);
        if (nz[q]) { qh[q] = hv(v); qmap[qh[q]].push_back(q); live++; }
    };
    auto qdel = [&](uint32_t q) {
        if (!nz[q]) return;
        auto it = qmap.find(qh[q]);
        auto& vec = it->second; for (size_t i = 0; i < vec.size(); i++) if (vec[i] == q) { vec[i] = vec.back(); vec.pop_back(); break; }
        if (vec.empty()) qmap.erase(it);
        live--; nz[q] = 0;
    };
    for (uint32_t q = 0; q < c.nq; q++) qins(q);
    // history: product hash -> latest pure-compute CCX
    unordered_map<u64, Hist> hmap; hmap.reserve(1 << 22);
    vector<u64> hvec; hvec.reserve((size_t)W << 22);
    FILE* fl = fopen((pre + ".live.u16").c_str(), "wb");
    FILE* fc = fopen((pre + ".cand.tsv").c_str(), "w");
    FILE* fd = dumpops.empty() ? nullptr : fopen((pre + ".dump").c_str(), "wb");
    fprintf(fc, "kind\top\tcode\ta\tb\tc\tactive\tvariant\tpair\tsrc\tsrc_op\n");
    vector<uint16_t> lbuf; lbuf.reserve(1 << 20);
    vector<Use> use(c.nq);
    FILE* fu = fopen((pre + ".uses.tsv").c_str(), "w");
    fprintf(fu, "op\tt\tend_op\tend_code\treads\tZ\tCZ\tCCZ\tHMR\n");
    u64 ndead = 0, nzonly = 0;
    auto endrec = [&](uint32_t q, size_t oi, int code) {
        Use& u = use[q]; if (u.op < 0) return;
        if (u.nread == 0) { fprintf(fu, "%lld\t%u\t%zu\t%d\t%u\t%u\t%u\t%u\t%u\n", u.op, q, oi, code, u.nread, u.nphase1, u.nphase2, u.nphase3, u.nmeas);
            if (u.nphase1 + u.nphase2 + u.nphase3 == 0) ndead++; else if (u.nphase2 + u.nphase3 == 0) nzonly++; }
        u.op = -1;
    };
    u64 ntl = 0; double wtl = 0, wl = 0, wh = 0, wdeg = 0; u64 nl = 0, nh = 0, ndeg = 0;
    u64 tmp[W], U[W], V[W];
    const char* cname[16] = {"X","CX","CCX","Z","CZ","CCZ","SWAP","CSWAP","R","HMR","BINV","BS0","BS1","NEG","PUSH","POP"};
    for (size_t oi = 0; oi < c.ops.size(); oi++) {
        const Op& o = c.ops[oi];
        if (o.code == PUSH_) { stack.insert(stack.end(), cur, cur + W); const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) cur[w] &= o.cond ? cb[w] : ~0ull; lbuf.push_back((uint16_t)live); continue; }
        if (o.code == POP_) { memcpy(cur, &stack[stack.size() - W], sizeof cur); stack.resize(stack.size() - W); lbuf.push_back((uint16_t)live); continue; }
        u64 act[W];
        if (o.cond) { const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = cur[w] & cb[w]; } else memcpy(act, cur, sizeof act);
        u64* A = &qv[(size_t)o.a * W];
        bool tof = o.code == CCX_ || o.code == CCZ_ || o.code == CSWAP_;
        if (tof) {
            int na = 0; for (int w = 0; w < W; w++) na += __builtin_popcountll(act[w]);
            if (na) {
                double wgt = na / (double)nshots; ntl++; wtl += wgt;
                u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
                // pairs: CCX (a,b) ; CSWAP (a, b^c) ; CCZ (a,b),(a,c),(b,c)
                int npair = o.code == CCZ_ ? 3 : 1;
                bool found = false;
                for (int p = 0; p < npair && !found; p++) {
                    const u64 *X1, *X2; u64 bc[W];
                    if (o.code == CSWAP_) { for (int w = 0; w < W; w++) bc[w] = B[w] ^ C[w]; X1 = A; X2 = bc; }
                    else if (p == 0) { X1 = A; X2 = B; } else if (p == 1) { X1 = A; X2 = C; } else { X1 = B; X2 = C; }
                    for (int w = 0; w < W; w++) U[w] = X1[w] & X2[w];
                    if (isz(U)) continue;
                    // degenerate: product affine in controls on all shots (x1 implies x2 etc.)
                    for (int var = 0; var < 8 && !found; var++) {
                        for (int w = 0; w < W; w++) V[w] = U[w] ^ ((var & 1) ? ones[w] : 0) ^ ((var & 2) ? X1[w] : 0) ^ ((var & 4) ? X2[w] : 0);
                        if (isz(V)) { found = true; ndeg++; wdeg += wgt; fprintf(fc, "D\t%zu\t%s\t%u\t%u\t%u\t%.6f\t%d\t%d\t-\t-\n", oi, cname[o.code], o.a, o.b, o.c, wgt, var, p); break; }
                        u64 h = hv(V);
                        auto it = qmap.find(h);
                        if (it != qmap.end()) for (uint32_t q : it->second) {
                            if (o.code == CCX_ && q == o.c) continue;
                            if (eq(&qv[(size_t)q * W], V)) { found = true; nl++; wl += wgt; fprintf(fc, "L\t%zu\t%s\t%u\t%u\t%u\t%.6f\t%d\t%d\tq%u\t-\n", oi, cname[o.code], o.a, o.b, o.c, wgt, var, p, q); break; }
                        }
                        if (found) break;
                        auto ih = hmap.find(h);
                        if (ih != hmap.end() && eq(&hvec[(size_t)ih->second.slot * W], V)) {
                            found = true; nh++; wh += wgt;
                            fprintf(fc, "H\t%zu\t%s\t%u\t%u\t%u\t%.6f\t%d\t%d\tq%u\t%zu\n", oi, cname[o.code], o.a, o.b, o.c, wgt, var, p, ih->second.t, ih->second.op);
                        }
                    }
                }
                // record pure computes (unconditional, target zero before)
                if (o.code == CCX_ && na == nshots && isz(C)) {
                    for (int w = 0; w < W; w++) U[w] = A[w] & B[w];
                    if (!isz(U)) {
                        u64 h = hv(U);
                        auto ih = hmap.find(h);
                        if (ih != hmap.end()) { ih->second.op = oi; ih->second.t = o.c; memcpy(&hvec[(size_t)ih->second.slot * W], U, sizeof U); }
                        else { uint32_t slot = hvec.size() / W; hvec.insert(hvec.end(), U, U + W); hmap[h] = Hist{oi, o.c, slot}; }
                    }
                }
            }
        }
        // usage bookkeeping for wires written by a pure-compute CCX
        switch (o.code) {
        case X_: case R_: endrec(o.a, oi, o.code); break;
        case HMR_: if (use[o.a].op >= 0) { use[o.a].nmeas++; } endrec(o.a, oi, o.code); break;
        case CX_: if (use[o.a].op >= 0) use[o.a].nread++; endrec(o.b, oi, o.code); break;
        case CCX_: if (use[o.a].op >= 0) use[o.a].nread++; if (use[o.b].op >= 0) use[o.b].nread++; endrec(o.c, oi, o.code); break;
        case SWAP_: endrec(o.a, oi, o.code); endrec(o.b, oi, o.code); break;
        case CSWAP_: if (use[o.a].op >= 0) use[o.a].nread++; endrec(o.b, oi, o.code); endrec(o.c, oi, o.code); break;
        case Z_: if (use[o.a].op >= 0) use[o.a].nphase1++; break;
        case CZ_: if (use[o.a].op >= 0) use[o.a].nphase2++; if (use[o.b].op >= 0) use[o.b].nphase2++; break;
        case CCZ_: if (use[o.a].op >= 0) use[o.a].nphase3++; if (use[o.b].op >= 0) use[o.b].nphase3++; if (use[o.c].op >= 0) use[o.c].nphase3++; break;
        default: break;
        }
        if (o.code == CCX_ && !o.cond && isz(&qv[(size_t)o.c * W])) { bool full = true; for (int w = 0; w < W; w++) full &= cur[w] == ~0ull; if (full) { use[o.c] = Use(); use[o.c].op = (long long)oi; } }
        // apply the op (as dqisim), tracking changed qubits
        uint32_t ch0 = UINT32_MAX, ch1 = UINT32_MAX;
        switch (o.code) { case X_: case R_: case HMR_: ch0 = o.a; break; case CX_: ch0 = o.b; break; case CCX_: ch0 = o.c; break;
            case SWAP_: ch0 = o.a; ch1 = o.b; break; case CSWAP_: ch0 = o.b; ch1 = o.c; break; default: break; }
        if (ch0 != UINT32_MAX) qdel(ch0);
        if (ch1 != UINT32_MAX) qdel(ch1);
        switch (o.code) {
        case X_: for (int w = 0; w < W; w++) A[w] ^= act[w]; break;
        case CX_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & A[w]; break; }
        case CCX_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) C[w] ^= act[w] & A[w] & B[w]; break; }
        case SWAP_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 x = (A[w] ^ B[w]) & act[w]; A[w] ^= x; B[w] ^= x; } break; }
        case CSWAP_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) { u64 x = (B[w] ^ C[w]) & act[w] & A[w]; B[w] ^= x; C[w] ^= x; } break; }
        case R_: for (int w = 0; w < W; w++) A[w] &= ~act[w]; break;
        case HMR_: { u64* Bb = &bv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 r = rng.next(); Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); A[w] &= ~act[w]; } break; }
        case BINV_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
        case BS0_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
        case BS1_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
        default: break;  // Z, CZ, CCZ, NEG: phase only (not tracked here)
        }
        if (ch0 != UINT32_MAX) qins(ch0);
        if (ch1 != UINT32_MAX && ch1 != ch0) qins(ch1);
        lbuf.push_back((uint16_t)live);
        while (fd && dpos < dumpops.size() && dumpops[dpos] <= oi) { fwrite(qv.data(), 8, qv.size(), fd); dpos++; }
        if (lbuf.size() >= (1u << 20)) { fwrite(lbuf.data(), 2, lbuf.size(), fl); lbuf.clear(); }
    }
    fwrite(lbuf.data(), 2, lbuf.size(), fl); fclose(fl); fclose(fc); if (fd) fclose(fd);
    printf("ops %zu nq %u: executed Toffoli-like %llu (weight %.2f per shot)\n", c.ops.size(), c.nq, (unsigned long long)ntl, wtl);
    printf("degenerate (affine in own controls): %llu ops, weight %.2f\n", (unsigned long long)ndeg, wdeg);
    printf("live-redundant (product affine-equal to a live wire): %llu ops, weight %.2f\n", (unsigned long long)nl, wl);
    printf("history (product of an earlier pure-compute CCX, not live): %llu ops, weight %.2f\n", (unsigned long long)nh, wh);
    printf("history map %zu products\n", hmap.size());
    fclose(fu);
    printf("pure-compute CCX never read before the next write: %llu with no use at all, %llu used only by Z\n", (unsigned long long)ndead, (unsigned long long)nzonly);
    return 0;
}
