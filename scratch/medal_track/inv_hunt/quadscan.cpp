// quadscan (inv_hunt, 26.12): is a fix-up phase function v(x) (= value of wire W before op OP) a quadratic
// polynomial of the live wires at some later moment t (then its fix-up is CZ/Z only, i.e. free)?
// Sample: block 0 (x = 1..512) + R blocks of 512 scattered x; invsim-like RNG.  Test points: after every op that
// can change the quadratic span (anything but unconditional X/CX/SWAP/Z/CZ/CCZ/Z_POW/NEG), from OP to END.
//   quadscan circ.iops max_x targets.txt [--rand R] [--end E] [--lin]
// targets.txt lines: "name OP W"  (value of qW before op OP)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <array>
#include <fstream>
#include <sstream>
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
int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage\n"); return 2; }
    Circ c = load(argv[1]); u64 max_x = strtoull(argv[2], nullptr, 10);
    struct T { string name; size_t op; int w; vector<u64> v; int first = -1; vector<size_t> hits; };
    vector<T> tg; { ifstream in(argv[3]); string nm; size_t op; int w; while (in >> nm >> op >> w) { T t; t.name = nm; t.op = op; t.w = w; tg.push_back(t); } }
    int nr = 8; size_t endop = c.ops.size(); bool lin = false;
    for (int i = 4; i < argc; i++) { string a = argv[i]; if (a == "--rand") nr = atoi(argv[++i]); else if (a == "--end") endop = strtoull(argv[++i], nullptr, 10); else if (a == "--lin") lin = true; }
    int NB = nr + 1; size_t N = (size_t)NB * 64 * W, NW = N / 64;   // sample rows, words per column
    // state: q[wire][NW], b[bit][NW], cur[NW], stack
    vector<u64> q((size_t)c.nq * NW, 0), bv((size_t)c.nb * NW, 0), cur(NW, ~0ull), stk;
    vector<Rng> rng; for (int k = 0; k < NB; k++) rng.emplace_back(0x2545F4914F6CDD1Dull + k * 0x9E3779B97F4A7C15ull + 4242);
    { u64 z = 99; for (size_t s = 0; s < N; s++) { u64 x; if (s < 512) x = s + 1; else { z = z * 6364136223846793005ull + 1442695040888963407ull; x = 1 + (z >> 11) % max_x; }
        for (size_t i = 0; i < c.xq.size(); i++) if (x >> i & 1) q[(size_t)c.xq[i] * NW + s / 64] |= 1ull << (s & 63); } }
    size_t minop = endop; for (auto& t : tg) minop = min(minop, t.op);
    vector<u64> act(NW);
    vector<vector<u64>> basis; vector<int> pivw; vector<u64> pivb; long ntest = 0;
    for (size_t oi = 0; oi <= endop && oi <= c.ops.size(); oi++) {
        // record targets
        for (auto& t : tg) if (t.op == oi) t.v.assign(q.begin() + (size_t)t.w * NW, q.begin() + (size_t)(t.w + 1) * NW);
        bool test = false;
        if (oi >= minop) { if (oi == minop) test = true; else { const Op& p = c.ops[oi - 1];
            if (p.code == CCX_ || p.code == CSWAP_ || p.code == HMR_ || p.code == R_) test = true;
            else if ((p.code == X_ || p.code == CX_ || p.code == SWAP_) && p.cond) test = true;
            else if (p.code == POP_ || p.code == PUSH_) test = false; } }
        // inside a PUSH region, X/CX are effectively conditional
        if (oi >= minop && oi > 0) { const Op& p = c.ops[oi - 1]; bool full = true; for (size_t w = 0; w < NW; w++) if (cur[w] != ~0ull) { full = false; break; }
            if (!full && (p.code == X_ || p.code == CX_ || p.code == SWAP_)) test = true; }
        if (test) {
            bool any = false; for (auto& t : tg) if (!t.v.empty() && oi >= t.op) any = true;
            if (any) {
                ntest++;
                // live wires
                vector<int> live; for (uint32_t w = 0; w < c.nq; w++) { bool nz = false, no = false; for (size_t k = 0; k < NW; k++) { if (q[(size_t)w * NW + k]) nz = true; if (~q[(size_t)w * NW + k]) no = true; } if (nz && no) live.push_back(w); }
                basis.clear(); pivw.clear(); pivb.clear();
                auto insert = [&](vector<u64> v) {
                    for (size_t i = 0; i < basis.size(); i++) if (v[pivw[i]] & pivb[i]) for (size_t k = 0; k < NW; k++) v[k] ^= basis[i][k];
                    for (size_t k = 0; k < NW; k++) if (v[k]) { basis.push_back(v); pivw.push_back(k); pivb.push_back(v[k] & -v[k]); return true; }
                    return false;
                };
                insert(vector<u64>(NW, ~0ull));
                for (int w : live) insert(vector<u64>(q.begin() + (size_t)w * NW, q.begin() + (size_t)(w + 1) * NW));
                if (!lin) for (size_t i = 0; i < live.size(); i++) for (size_t j = i + 1; j < live.size(); j++) { vector<u64> v(NW); const u64* A = &q[(size_t)live[i] * NW]; const u64* B = &q[(size_t)live[j] * NW]; for (size_t k = 0; k < NW; k++) v[k] = A[k] & B[k]; insert(v); }
                for (auto& t : tg) { if (t.v.empty() || oi < t.op) continue; vector<u64> v = t.v;
                    for (size_t i = 0; i < basis.size(); i++) if (v[pivw[i]] & pivb[i]) for (size_t k = 0; k < NW; k++) v[k] ^= basis[i][k];
                    bool zero = true; for (size_t k = 0; k < NW; k++) if (v[k]) { zero = false; break; }
                    if (zero) { t.hits.push_back(oi); } }
            }
        }
        if (oi == c.ops.size() || oi == endop) break;
        const Op& o = c.ops[oi];
        if (o.code == PUSH_) { stk.insert(stk.end(), cur.begin(), cur.end()); const u64* cb = &bv[(size_t)o.cb * NW]; for (size_t w = 0; w < NW; w++) cur[w] &= o.cond ? cb[w] : ~0ull; continue; }
        if (o.code == POP_) { for (size_t w = 0; w < NW; w++) cur[w] = stk[stk.size() - NW + w]; stk.resize(stk.size() - NW); continue; }
        if (o.cond) { const u64* cb = &bv[(size_t)o.cb * NW]; for (size_t w = 0; w < NW; w++) act[w] = cur[w] & cb[w]; } else for (size_t w = 0; w < NW; w++) act[w] = cur[w];
        u64* Aq = &q[(size_t)o.a * NW];
        switch (o.code) {
        case X_: for (size_t w = 0; w < NW; w++) Aq[w] ^= act[w]; break;
        case CX_: { u64* B = &q[(size_t)o.b * NW]; for (size_t w = 0; w < NW; w++) B[w] ^= act[w] & Aq[w]; break; }
        case CCX_: { u64* B = &q[(size_t)o.b * NW]; u64* C = &q[(size_t)o.c * NW]; for (size_t w = 0; w < NW; w++) C[w] ^= act[w] & Aq[w] & B[w]; break; }
        case SWAP_: { u64* B = &q[(size_t)o.b * NW]; for (size_t w = 0; w < NW; w++) { u64 t = (Aq[w] ^ B[w]) & act[w]; Aq[w] ^= t; B[w] ^= t; } break; }
        case CSWAP_: { u64* B = &q[(size_t)o.b * NW]; u64* C = &q[(size_t)o.c * NW]; for (size_t w = 0; w < NW; w++) { u64 t = (B[w] ^ C[w]) & act[w] & Aq[w]; B[w] ^= t; C[w] ^= t; } break; }
        case R_: for (size_t w = 0; w < NW; w++) Aq[w] &= ~act[w]; break;
        case HMR_: { u64* Bb = &bv[(size_t)o.b * NW]; for (size_t w = 0; w < NW; w++) { u64 r = rng[w / W].next(); Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); Aq[w] &= ~act[w]; } break; }
        case BINV_: { u64* Bb = &bv[(size_t)o.a * NW]; for (size_t w = 0; w < NW; w++) Bb[w] ^= act[w]; break; }
        case BS0_: { u64* Bb = &bv[(size_t)o.a * NW]; for (size_t w = 0; w < NW; w++) Bb[w] &= ~act[w]; break; }
        case BS1_: { u64* Bb = &bv[(size_t)o.a * NW]; for (size_t w = 0; w < NW; w++) Bb[w] |= act[w]; break; }
        default: break;
        }
    }
    fprintf(stderr, "%ld test points\n", ntest);
    for (auto& t : tg) {
        printf("%s (q%d before %zu): %zu hits", t.name.c_str(), t.w, t.op, t.hits.size());
        // compress ranges
        for (size_t i = 0; i < t.hits.size() && i < 4000; ) { size_t j = i; while (j + 1 < t.hits.size() && t.hits[j + 1] - t.hits[j] < 40) j++; printf(" [%zu-%zu]", t.hits[i], t.hits[j]); i = j + 1; }
        printf("\n");
    }
    return 0;
}
