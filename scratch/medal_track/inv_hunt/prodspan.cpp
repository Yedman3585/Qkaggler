// prodspan (inv_hunt, 26.12): for every CCX / CCZ / CSWAP, is the product it uses a parity of live wires
// (on the rows where the gate acts)?  Then the gate is Clifford there.  Tests:
//   CCX a b t : P  = a&b        in span(1, wires \ t)          -> CCX = CX fan-in
//               N  = t ^ a&b    in span(1, wires \ t)          -> HMR t (+CZ a b, Z l fix-up) + CX fan-in
//   CCZ a b c : ab / ac / bc / abc in span(1, wires)            -> CZ / Z on a parity
//   CSWAP c a b: c&(a^b)        in span(1, wires \ {a,b})
// Sample = RNG blocks 0..NB0-1 and R random blocks; hits are re-checked on all x (same RNG as invsim).
//   prodspan circ.iops max_x [--blocks0 N] [--rand R] [--seed S]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
using namespace std;
typedef uint64_t u64;
enum : uint8_t { X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_, ZPOW_ };
#pragma pack(push, 1)
struct Op { uint8_t code, cond, zc, pad; uint32_t a, b, c, cb; u64 ang; };
#pragma pack(pop)
struct Circ { vector<Op> ops; uint32_t nq, nb; vector<uint32_t> xq; };
static Circ load(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    Circ c; u64 n; uint32_t w;
    if (fread(&n, 8, 1, f) != 1 || fread(&c.nq, 4, 1, f) != 1 || fread(&c.nb, 4, 1, f) != 1 || fread(&w, 4, 1, f) != 1) exit(2);
    c.xq.resize(w); if (fread(c.xq.data(), 4, w, f) != w) exit(2);
    c.ops.resize(n); if (fread(c.ops.data(), sizeof(Op), n, f) != n) exit(2);
    fclose(f); return c;
}
struct Rng {
    u64 s[4];
    static u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit Rng(u64 seed) { for (int i = 0; i < 4; i++) { seed += 0x9e3779b97f4a7c15ull; u64 z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; s[i] = z ^ (z >> 31); } }
    u64 next() { u64 r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
};
constexpr int W = 8;
struct Blk { vector<u64> q, b; vector<u64> stack; array<u64, W> cur, valid; Rng rng; Blk(u64 s) : rng(s) {} };
static void step(const Op& o, Blk& K, u64* act) {
    auto& Q = K.q; auto& Bv = K.b; auto& cu = K.cur;
    if (o.code == PUSH_) { K.stack.insert(K.stack.end(), cu.begin(), cu.end()); const u64* cb = &Bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) cu[w] &= o.cond ? cb[w] : ~0ull; return; }
    if (o.code == POP_) { for (int w = 0; w < W; w++) cu[w] = K.stack[K.stack.size() - W + w]; K.stack.resize(K.stack.size() - W); return; }
    u64* Aq = &Q[(size_t)o.a * W];
    switch (o.code) {
    case X_: for (int w = 0; w < W; w++) Aq[w] ^= act[w]; break;
    case CX_: { u64* B = &Q[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & Aq[w]; break; }
    case CCX_: { u64* B = &Q[(size_t)o.b * W]; u64* C = &Q[(size_t)o.c * W]; for (int w = 0; w < W; w++) C[w] ^= act[w] & Aq[w] & B[w]; break; }
    case SWAP_: { u64* B = &Q[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 t = (Aq[w] ^ B[w]) & act[w]; Aq[w] ^= t; B[w] ^= t; } break; }
    case CSWAP_: { u64* B = &Q[(size_t)o.b * W]; u64* C = &Q[(size_t)o.c * W]; for (int w = 0; w < W; w++) { u64 t = (B[w] ^ C[w]) & act[w] & Aq[w]; B[w] ^= t; C[w] ^= t; } break; }
    case R_: for (int w = 0; w < W; w++) { K.rng.next(); Aq[w] &= ~act[w]; } break;
    case HMR_: { u64* Bb = &Bv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 r = K.rng.next(); Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); Aq[w] &= ~act[w]; } break; }
    case BINV_: { u64* Bb = &Bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
    case BS0_: { u64* Bb = &Bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
    case BS1_: { u64* Bb = &Bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
    default: break;
    }
}
static void get_act(const Op& o, Blk& K, u64* act) {
    if (o.cond) { const u64* cb = &K.b[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = K.cur[w] & cb[w]; } else for (int w = 0; w < W; w++) act[w] = K.cur[w];
}
// tests: kind 0 P(ccx), 1 N(ccx), 2 ab, 3 ac, 4 bc, 5 abc, 6 cswap
static const char* KN[] = {"P", "N", "ab", "ac", "bc", "abc", "sw"};
static inline u64 testcol(const Op& o, int kind, const vector<u64>& Q, int w) {
    u64 a = Q[(size_t)o.a * W + w], b = Q[(size_t)o.b * W + w], c = (o.code == CCX_ || o.code == CCZ_ || o.code == CSWAP_) ? Q[(size_t)o.c * W + w] : 0;
    switch (kind) { case 0: return a & b; case 1: return c ^ (a & b); case 2: return a & b; case 3: return a & c; case 4: return b & c; case 5: return a & b & c; case 6: return a & (b ^ c); }
    return 0;
}
static inline u64 exclmask(const Op& o, int kind) {
    if (kind <= 1) return 1ull << o.c;
    if (kind == 6) return (1ull << o.b) | (1ull << o.c);
    return 0;
}
static vector<int> kinds(const Op& o) {
    if (o.code == CCX_) return {0, 1};
    if (o.code == CCZ_) return {2, 3, 4, 5};
    if (o.code == CSWAP_) return {6};
    return {};
}
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 2; }
    Circ c = load(argv[1]);
    u64 max_x = strtoull(argv[2], nullptr, 10);
    int nb0 = 4, nr = 12; u64 seed = 1;
    for (int i = 3; i < argc; i++) { string a = argv[i]; if (a == "--blocks0") nb0 = atoi(argv[++i]); else if (a == "--rand") nr = atoi(argv[++i]); else if (a == "--seed") seed = strtoull(argv[++i], nullptr, 10); }
    const u64 per_block = 64ull * W, nblocks = (max_x + per_block - 1) / per_block;
    auto mk = [&](u64 blk) {
        Blk K(seed * 0x2545F4914F6CDD1Dull + blk * 0x9E3779B97F4A7C15ull + 12345);
        K.q.assign((size_t)c.nq * W, 0); K.b.assign((size_t)c.nb * W, 0);
        u64 b0 = blk * per_block;
        for (int w = 0; w < W; w++) { u64 lo = b0 + 64ull * w; K.valid[w] = lo + 64 <= max_x ? ~0ull : lo >= max_x ? 0 : ((1ull << (max_x - lo)) - 1); }
        for (int s = 0; s < (int)per_block; s++) { u64 x = b0 + s + 1; if (x > max_x) break;
            for (size_t i = 0; i < c.xq.size(); i++) if (x >> i & 1) K.q[(size_t)c.xq[i] * W + (s >> 6)] |= 1ull << (s & 63); }
        K.cur = K.valid; return K;
    };
    vector<u64> blocks; for (int i = 0; i < nb0; i++) blocks.push_back(i);
    { u64 z = 12345; for (int i = 0; i < nr; i++) { z = z * 6364136223846793005ull + 1442695040888963407ull; blocks.push_back(nb0 + (z >> 20) % (nblocks - nb0)); } }
    vector<Blk> S; for (u64 b : blocks) S.push_back(mk(b));
    size_t nops = c.ops.size();
    struct Hit { size_t op; int kind; u64 z; int rank; size_t nrows; };
    vector<Hit> hits; size_t ntests = 0;
    vector<u64> rows; rows.reserve(per_block * S.size());
    for (size_t oi = 0; oi < nops; oi++) {
        const Op& o = c.ops[oi];
        auto ks = kinds(o);
        for (int kind : ks) {
            u64 ex = exclmask(o, kind);
            rows.clear();
            for (auto& K : S) { u64 act[W]; get_act(o, K, act);
                for (int w = 0; w < W; w++) { u64 m = act[w]; if (!m) continue; u64 tc = testcol(o, kind, K.q, w);
                    while (m) { int s = __builtin_ctzll(m); m &= m - 1; u64 r = 1ull << 36;
                        for (uint32_t q = 0; q < c.nq; q++) if (K.q[(size_t)q * W + w] >> s & 1) r |= 1ull << q;
                        r &= ~ex; if (tc >> s & 1) r |= 1ull << 37; rows.push_back(r); } } }
            ntests++;
            if (rows.empty()) { hits.push_back({oi, kind, 0, 0, 0}); continue; }
            sort(rows.begin(), rows.end()); rows.erase(unique(rows.begin(), rows.end()), rows.end());
            // RREF over bits 0..36
            size_t r = 0; bool bad = false;
            for (int col = 0; col <= 36 && r < rows.size(); col++) {
                size_t p = r; while (p < rows.size() && !(rows[p] >> col & 1)) p++;
                if (p == rows.size()) continue;
                swap(rows[r], rows[p]);
                for (size_t j = 0; j < rows.size(); j++) if (j != r && (rows[j] >> col & 1)) rows[j] ^= rows[r];
                r++;
            }
            for (size_t j = r; j < rows.size(); j++) if ((rows[j] & ((1ull << 37) - 1)) == 0 && (rows[j] >> 37 & 1)) { bad = true; break; }
            if (bad) continue;
            u64 z = 0;
            for (size_t j = 0; j < r; j++) { int pc = __builtin_ctzll(rows[j] & ((1ull << 37) - 1)); if (rows[j] >> 37 & 1) z |= 1ull << pc; }
            hits.push_back({oi, kind, z, (int)r, rows.size()});
        }
        for (auto& K : S) { u64 act[W]; get_act(o, K, act); step(o, K, act); }
    }
    fprintf(stderr, "sample: %zu tests, %zu sample hits\n", ntests, hits.size());
    if (hits.empty()) return 0;
    // exact check of hits on all x
    vector<char> ok(hits.size(), 1); vector<u64> nact(hits.size(), 0);
    vector<vector<int>> at(nops); for (size_t h = 0; h < hits.size(); h++) at[hits[h].op].push_back(h);
    for (u64 blk = 0; blk < nblocks; blk++) {
        Blk K = mk(blk);
        for (size_t oi = 0; oi < nops; oi++) {
            const Op& o = c.ops[oi]; u64 act[W]; get_act(o, K, act);
            for (int h : at[oi]) { if (!ok[h]) continue; u64 ex = exclmask(o, hits[h].kind);
                for (int w = 0; w < W; w++) { u64 m = act[w]; if (!m) continue; nact[h] += __builtin_popcountll(m);
                    u64 tc = testcol(o, hits[h].kind, K.q, w), par = (hits[h].z >> 36 & 1) ? ~0ull : 0;
                    for (uint32_t q = 0; q < c.nq; q++) if ((hits[h].z >> q & 1) && !(ex >> q & 1)) par ^= K.q[(size_t)q * W + w];
                    if ((tc ^ par) & m) { ok[h] = 0; break; } } }
            step(o, K, act);
        }
    }
    for (size_t h = 0; h < hits.size(); h++) {
        const Op& o = c.ops[hits[h].op];
        printf("op %zu code %d (%u %u %u) cond %d cb %u test %s rank %d rows %zu | exact %s nact %llu | z:", hits[h].op, o.code, o.a, o.b, o.c, o.cond, o.cb, KN[hits[h].kind], hits[h].rank, hits[h].nrows, ok[h] ? "YES" : "no", (unsigned long long)nact[h]);
        if (hits[h].z >> 36 & 1) printf(" 1");
        for (int q = 0; q < 36; q++) if (hits[h].z >> q & 1) printf(" q%d", q);
        printf("\n");
    }
    return 0;
}
