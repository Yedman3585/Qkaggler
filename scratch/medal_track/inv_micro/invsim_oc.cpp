// invsim_oc (scratch copy of tools/invsim.cpp, 25.12): adds --opcount FILE = executed shots per op (u64 each).
// invsim: bit-parallel exact simulator of the invsqrt benchmark over every input x, with the verifier's cost formula.
//
// Every shot is a basis state |x>|0>, so qubit values, classical bits and the half-turn phase bit are simulated
// exactly, 64 inputs per machine word.  Z_POW angles add to a per-shot 64-bit phase in units of 2^-64 turns.
// HMR q b draws a uniform bit b, flips the phase by q*b and resets q; R resets q and flips the phase at random if
// q was 1.  Executed Toffoli-like gates (CCX, CCZ, CSWAP), T-like and rotation Z_POWs are counted per shot like
// km.Simulator.  The check and cost follow verifiers/invsqrt/verify_submission_invsqrt.py.
//
//   g++ -O3 -march=native -std=c++17 -pthread -o invsim tools/invsim.cpp
//   python tools/invsim_compile.py circuit.kmx circuit.iops
//   python tools/invsim_ref.py ref.bin                          target and tol for every x (once)
//   invsim circuit.iops ref.bin [--reps R] [--seed S] [--threads N] [--dump out.bin]
//
// --dump writes, for the first repetition: u64 max_x, u32 n_rot, then for every rotation-class Z_POW (in circuit
// order) the bitmask over x of (executed and qubit = 1), (max_x+63)/64 u64 each; then the phase of every x
// without those rotations (u64 units), and the angle (u64 units) of each rotation.  Inputs whose phase without
// rotations differs between repetitions are counted as "nondeterministic".
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
using namespace std;
typedef uint64_t u64;

enum : uint8_t { X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_, ZPOW_ };
#pragma pack(push, 1)
struct Op { uint8_t code, cond, zc, pad; uint32_t a, b, c, cb; u64 ang; };
#pragma pack(pop)
static_assert(sizeof(Op) == 28, "op size");

struct Circ { vector<Op> ops; uint32_t nq, nb; vector<uint32_t> xq; };

static Circ load(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    Circ c; u64 n; uint32_t w;
    if (fread(&n, 8, 1, f) != 1 || fread(&c.nq, 4, 1, f) != 1 || fread(&c.nb, 4, 1, f) != 1 || fread(&w, 4, 1, f) != 1) exit(2);
    c.xq.resize(w); if (fread(c.xq.data(), 4, w, f) != w) exit(2);
    c.ops.resize(n); if (fread(c.ops.data(), sizeof(Op), n, f) != n) exit(2);
    fclose(f);
    return c;
}

struct Rng {
    u64 s[4];
    static u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit Rng(u64 seed) { for (int i = 0; i < 4; i++) { seed += 0x9e3779b97f4a7c15ull; u64 z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; s[i] = z ^ (z >> 31); } }
    u64 next() { u64 r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
};

constexpr int W = 8;   // words per block: 512 inputs

static vector<u64> g_nz; static vector<u64> g_one; static int g_track = 0;
static vector<u64> g_oc; static int g_opc = 0;
struct Acc {
    double tof = 0, tl = 0, rot = 0; u64 shots = 0;
    u64 min_margin = ~0ull, min_margin_x = 0; double worst = -1; u64 worst_x = 0;
    u64 fails = 0, first_fail = 0, value_errs = 0, nondet = 0;
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: invsim circuit.iops ref.bin [--reps R] [--seed S] [--threads N] [--dump out]\n"); return 2; }
    Circ c = load(argv[1]);
    int reps = 1, threads = 14; u64 seed = 1; const char* dump = nullptr;
    const char* live_out = nullptr; const char* oc_out = nullptr;
    for (int i = 3; i < argc; i++) {
        if (string(argv[i]) == "--live") { live_out = argv[++i]; g_track = 1; continue; }
        if (string(argv[i]) == "--opcount") { oc_out = argv[++i]; g_opc = 1; continue; }
        string a = argv[i];
        if (a == "--reps") reps = atoi(argv[++i]);
        else if (a == "--seed") seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--threads") threads = atoi(argv[++i]);
        else if (a == "--dump") dump = argv[++i];
    }
    FILE* rf = fopen(argv[2], "rb"); if (!rf) { perror(argv[2]); return 2; }
    u64 max_x; if (fread(&max_x, 8, 1, rf) != 1) return 2;
    vector<u64> target(max_x), tol(max_x);
    if (fread(target.data(), 8, max_x, rf) != max_x || fread(tol.data(), 8, max_x, rf) != max_x) return 2;
    fclose(rf);

    vector<uint32_t> rot_ops;
    for (size_t i = 0; i < c.ops.size(); i++) if (c.ops[i].code == ZPOW_ && c.ops[i].zc == 2) rot_ops.push_back(i);
    vector<int> rot_index(c.ops.size(), -1);
    for (size_t r = 0; r < rot_ops.size(); r++) rot_index[rot_ops[r]] = r;
    const u64 nwx = (max_x + 63) / 64;
    vector<u64> rot_bits(dump ? rot_ops.size() * nwx : 0), base_phase(max_x, 0);
    vector<char> base_set(max_x, 0);
    vector<char> isx(c.nq, 0); for (auto q : c.xq) isx[q] = 1;

    const u64 per_block = 64ull * W;
    const u64 nblocks = (max_x + per_block - 1) / per_block;
    atomic<u64> next_block{0};
    mutex mu;
    Acc total;
    auto worker = [&](int tid) {
        vector<u64> qv((size_t)c.nq * W), bv((size_t)c.nb * W), stack;
        vector<u64> acc(per_block), racc(per_block);
        Acc A;
        vector<u64> oc(g_opc ? c.ops.size() : 0, 0);
        vector<u64> nz(g_track ? c.ops.size() * 2 : 0, 0), one(g_track ? c.ops.size() * 2 : 0, 0);   // per op: bit j = target j nonzero / not-one somewhere
        for (;;) {
            u64 blk = next_block++;
            if (blk >= nblocks * reps) break;
            u64 rep = blk / nblocks, b0 = (blk % nblocks) * per_block;   // inputs x = b0+1 .. b0+per_block
            Rng rng(seed * 0x2545F4914F6CDD1Dull + blk * 0x9E3779B97F4A7C15ull + 12345);
            fill(qv.begin(), qv.end(), 0); fill(bv.begin(), bv.end(), 0); fill(acc.begin(), acc.end(), 0); fill(racc.begin(), racc.end(), 0);
            u64 valid[W], ph[W] = {0}, cur[W];
            for (int w = 0; w < W; w++) {
                u64 lo = b0 + 64ull * w;
                valid[w] = lo + 64 <= max_x ? ~0ull : lo >= max_x ? 0 : ((1ull << (max_x - lo)) - 1);
            }
            for (int s = 0; s < (int)per_block; s++) {
                u64 x = b0 + s + 1; if (x > max_x) break;
                for (size_t i = 0; i < c.xq.size(); i++) if (x >> i & 1) qv[(size_t)c.xq[i] * W + (s >> 6)] |= 1ull << (s & 63);
            }
            memcpy(cur, valid, sizeof cur);
            stack.clear();
            for (size_t oi = 0; oi < c.ops.size(); oi++) {
                const Op& o = c.ops[oi];
                if (o.code == PUSH_) { stack.insert(stack.end(), cur, cur + W); const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) cur[w] &= o.cond ? cb[w] : ~0ull; continue; }
                if (o.code == POP_) { memcpy(cur, &stack[stack.size() - W], sizeof cur); stack.resize(stack.size() - W); continue; }
                u64 act[W];
                if (o.cond) { const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = cur[w] & cb[w]; }
                else memcpy(act, cur, sizeof act);
                u64* Aq = &qv[(size_t)o.a * W];
                if (g_opc) { u64 na = 0; for (int w = 0; w < W; w++) na += __builtin_popcountll(act[w]); oc[oi] += na; }
                switch (o.code) {
                case X_: for (int w = 0; w < W; w++) Aq[w] ^= act[w]; break;
                case CX_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & Aq[w]; break; }
                case CCX_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) { C[w] ^= act[w] & Aq[w] & B[w]; A.tof += __builtin_popcountll(act[w]); } break; }
                case Z_: for (int w = 0; w < W; w++) ph[w] ^= act[w] & Aq[w]; break;
                case CZ_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) ph[w] ^= act[w] & Aq[w] & B[w]; break; }
                case CCZ_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) { ph[w] ^= act[w] & Aq[w] & B[w] & C[w]; A.tof += __builtin_popcountll(act[w]); } break; }
                case SWAP_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 t = (Aq[w] ^ B[w]) & act[w]; Aq[w] ^= t; B[w] ^= t; } break; }
                case CSWAP_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) { u64 t = (B[w] ^ C[w]) & act[w] & Aq[w]; B[w] ^= t; C[w] ^= t; A.tof += __builtin_popcountll(act[w]); } break; }
                case R_: for (int w = 0; w < W; w++) { ph[w] ^= act[w] & Aq[w] & rng.next(); Aq[w] &= ~act[w]; } break;
                case HMR_: { u64* Bb = &bv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 r = rng.next(); ph[w] ^= act[w] & Aq[w] & r; Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); Aq[w] &= ~act[w]; } break; }
                case BINV_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
                case BS0_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
                case BS1_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
                case NEG_: for (int w = 0; w < W; w++) ph[w] ^= act[w]; break;
                case ZPOW_: {
                    int ri = rot_index[oi];
                    for (int w = 0; w < W; w++) {
                        int na = __builtin_popcountll(act[w]);
                        if (o.zc == 1) A.tl += na; else if (o.zc == 2) A.rot += na;
                        u64 m = act[w] & Aq[w];
                        if (ri >= 0 && dump && rep == 0 && m) {
                            u64 gx = b0 + 64ull * w;      // bit s of word w is x = gx + s + 1, index x-1 = gx + s
                            // scatter m into rot_bits at bit offset gx (gx is a multiple of 64)
                            rot_bits[(size_t)ri * nwx + gx / 64] |= m;
                        }
                        while (m) { int s = __builtin_ctzll(m); m &= m - 1; (ri >= 0 ? racc : acc)[w * 64 + s] += o.ang; }
                    }
                    break;
                }
                }
                if (g_track) {
                    uint32_t tq[2]; int nt = 0;
                    switch (o.code) { case X_: case R_: case HMR_: tq[nt++] = o.a; break; case CX_: tq[nt++] = o.b; break; case CCX_: tq[nt++] = o.c; break;
                        case SWAP_: tq[nt++] = o.a; tq[nt++] = o.b; break; case CSWAP_: tq[nt++] = o.b; tq[nt++] = o.c; break; default: break; }
                    for (int t = 0; t < nt; t++) {
                        const u64* V = &qv[(size_t)tq[t] * W]; u64 orv = 0, notone = 0;
                        for (int w = 0; w < W; w++) { orv |= V[w] & valid[w]; notone |= ~V[w] & valid[w]; }
                        if (orv) nz[oi * 2 + t] = 1;
                        if (notone) one[oi * 2 + t] = 1;
                    }
                }
            }
            // checks
            u64 bad[W] = {0};
            for (uint32_t q = 0; q < c.nq; q++) if (!isx[q]) for (int w = 0; w < W; w++) bad[w] |= qv[(size_t)q * W + w];
            for (int s = 0; s < (int)per_block; s++) {
                u64 x = b0 + s + 1; if (x > max_x) break;
                int w = s >> 6; u64 bit = 1ull << (s & 63);
                bool ve = bad[w] & bit;
                for (size_t i = 0; i < c.xq.size() && !ve; i++) if (((qv[(size_t)c.xq[i] * W + w] & bit) != 0) != (bool)(x >> i & 1)) ve = true;
                if (ve) { A.value_errs++; continue; }
                u64 base = acc[s] + ((ph[w] & bit) ? (1ull << 63) : 0);
                u64 theta = base + racc[s];
                if (rep == 0) { base_phase[x - 1] = base; base_set[x - 1] = 1; }
                else if (base_set[x - 1] && base_phase[x - 1] != base) A.nondet++;
                int64_t err = (int64_t)(theta - target[x - 1]);
                u64 used = err < 0 ? (u64)(-(err + 1)) + 1 : (u64)err;
                u64 al = tol[x - 1];
                if (used > al) { if (!A.fails || x < A.first_fail) A.first_fail = x; A.fails++; continue; }
                u64 mg = al - used;
                if (mg < A.min_margin) { A.min_margin = mg; A.min_margin_x = x; }
                double ratio = al ? (double)used / (double)al : 0;
                if (ratio > A.worst || (ratio == A.worst && x < A.worst_x)) { A.worst = ratio; A.worst_x = x; }
            }
            for (int w = 0; w < W; w++) A.shots += __builtin_popcountll(valid[w]);
        }
        { lock_guard<mutex> g2(mu); for (size_t i = 0; i < nz.size(); i++) { g_nz[i] |= nz[i]; g_one[i] |= one[i]; } }
        { lock_guard<mutex> g3(mu); for (size_t i = 0; i < oc.size(); i++) g_oc[i] += oc[i]; }
        lock_guard<mutex> g(mu);
        total.tof += A.tof; total.tl += A.tl; total.rot += A.rot; total.shots += A.shots;
        if (A.min_margin < total.min_margin) { total.min_margin = A.min_margin; total.min_margin_x = A.min_margin_x; }
        if (A.worst > total.worst) { total.worst = A.worst; total.worst_x = A.worst_x; }
        total.value_errs += A.value_errs; total.nondet += A.nondet;
        if (A.fails) { if (!total.fails || A.first_fail < total.first_fail) total.first_fail = A.first_fail; total.fails += A.fails; }
    };
    g_oc.assign(g_opc ? c.ops.size() : 0, 0);
    g_nz.assign(g_track ? c.ops.size() * 2 : 0, 0); g_one.assign(g_track ? c.ops.size() * 2 : 0, 0);
    vector<thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back(worker, t);
    for (auto& t : th) t.join();

    double sh = total.shots;
    double tof = total.tof / sh, tl = total.tl / sh, nrot = total.rot / sh;
    double eps = nrot > 0 ? M_PI * (double)total.min_margin / 18446744073709551616.0 / nrot : 0;
    double tcount = tl + (nrot > 0 ? nrot * (0.56 * log2(1 / eps) + 5.3) : 0);
    double C = tof + tcount / 4;
    printf("shots %.0f  value_errors %llu  phase_fails %llu (first x %llu)  nondeterministic %llu\n", sh,
           (unsigned long long)total.value_errs, (unsigned long long)total.fails, (unsigned long long)total.first_fail,
           (unsigned long long)total.nondet);
    printf("toffoli %.6f  t_like %.6f  rotations %.6f  min_margin %llu units (x=%llu)  eps %.6e\n", tof, tl, nrot,
           (unsigned long long)total.min_margin, (unsigned long long)total.min_margin_x, eps);
    printf("worst |err|/tol %.10f at x=%llu   C %.6f   score(Q=%u) %.4f\n", total.worst, (unsigned long long)total.worst_x,
           C, c.nq, c.nq * C);
    if (oc_out) { FILE* g = fopen(oc_out, "wb"); fwrite(g_oc.data(), 8, g_oc.size(), g); fclose(g); }
    if (live_out) {
        FILE* g = fopen(live_out, "wb");
        for (size_t i = 0; i < g_nz.size(); i++) { uint8_t b = (uint8_t)(g_nz[i] | (g_one[i] << 1)); fwrite(&b, 1, 1, g); }
        fclose(g);
    }
    if (dump) {
        FILE* g = fopen(dump, "wb");
        uint32_t nr = rot_ops.size();
        fwrite(&max_x, 8, 1, g); fwrite(&nr, 4, 1, g);
        fwrite(rot_bits.data(), 8, rot_bits.size(), g);
        fwrite(base_phase.data(), 8, max_x, g);
        for (auto oi : rot_ops) fwrite(&c.ops[oi].ang, 8, 1, g);
        fclose(g);
    }
    return 0;
}
