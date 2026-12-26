// spanscan (inv_hunt, 26.12): at every op (state before it), is a target function of x in span(1, wires)?
// Simulates the invsim RNG blocks 0..NB0-1 (x = 1..512*NB0) plus a few random blocks; GF(2) elimination per op.
//   spanscan circ.iops max_x target.txt [--blocks0 N] [--rand R] [--seed S]
// target.txt: one line per target, "name x1 x2 ..." = the set of x where the target is 1 (all other x: 0).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <set>
#include <algorithm>
#include <array>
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
    Circ c = load(argv[1]);
    u64 max_x = strtoull(argv[2], nullptr, 10);
    vector<string> tname; vector<set<u64>> tset;
    { ifstream in(argv[3]); string line; while (getline(in, line)) { istringstream ss(line); string nm; ss >> nm; if (nm.empty()) continue; set<u64> s; u64 v; while (ss >> v) s.insert(v); tname.push_back(nm); tset.push_back(s); } }
    int nb0 = 2, nr = 10; u64 seed = 1;
    for (int i = 4; i < argc; i++) { string a = argv[i]; if (a == "--blocks0") nb0 = atoi(argv[++i]); else if (a == "--rand") nr = atoi(argv[++i]); else if (a == "--seed") seed = strtoull(argv[++i], nullptr, 10); }
    const u64 per_block = 64ull * W, nblocks = (max_x + per_block - 1) / per_block;
    vector<u64> blocks; for (int i = 0; i < nb0; i++) blocks.push_back(i);
    { u64 z = 12345; for (int i = 0; i < nr; i++) { z = z * 6364136223846793005ull + 1442695040888963407ull; blocks.push_back(nb0 + (z >> 20) % (nblocks - nb0)); } }
    size_t nops = c.ops.size(); int NBk = blocks.size();
    // per op: per block: 36 wires x W words. Too big for all ops at once: process ops in the simulation loop per block,
    // storing states for all blocks -> run blocks in lockstep.
    vector<vector<u64>> qv(NBk, vector<u64>((size_t)c.nq * W)), bv(NBk, vector<u64>((size_t)c.nb * W));
    vector<vector<u64>> stack(NBk); vector<array<u64, W>> cur(NBk), valid(NBk);
    vector<Rng> rng; for (int k = 0; k < NBk; k++) rng.emplace_back(seed * 0x2545F4914F6CDD1Dull + blocks[k] * 0x9E3779B97F4A7C15ull + 12345);
    // targets as bit masks over the sample
    size_t nsamp = (size_t)NBk * per_block;
    vector<vector<uint8_t>> tv(tname.size(), vector<uint8_t>(nsamp, 0)); vector<uint8_t> isvalid(nsamp, 0);
    for (int k = 0; k < NBk; k++) {
        u64 b0 = blocks[k] * per_block;
        for (int w = 0; w < W; w++) { u64 lo = b0 + 64ull * w; valid[k][w] = lo + 64 <= max_x ? ~0ull : lo >= max_x ? 0 : ((1ull << (max_x - lo)) - 1); }
        for (int s = 0; s < (int)per_block; s++) { u64 x = b0 + s + 1; if (x > max_x) break; isvalid[k * per_block + s] = 1;
            for (size_t i = 0; i < c.xq.size(); i++) if (x >> i & 1) qv[k][(size_t)c.xq[i] * W + (s >> 6)] |= 1ull << (s & 63);
            for (size_t t = 0; t < tname.size(); t++) tv[t][k * per_block + s] = tset[t].count(x) ? 1 : 0; }
        for (int w = 0; w < W; w++) cur[k][w] = valid[k][w];
    }
    for (size_t oi = 0; oi <= nops; oi++) {
        // span test before op oi: rows = samples, cols = 1 + 36 wires (+ target)
        if (oi % 1 == 0) {
            for (size_t t = 0; t < tname.size(); t++) {
                // build rows as u64: bit 0..35 wires, bit 36 const, bit 37 target
                vector<u64> rows; rows.reserve(nsamp);
                for (int k = 0; k < NBk; k++) for (int s = 0; s < (int)per_block; s++) { if (!isvalid[k * per_block + s]) continue;
                    u64 r = 1ull << 36; for (uint32_t q = 0; q < c.nq; q++) if (qv[k][(size_t)q * W + (s >> 6)] >> (s & 63) & 1) r |= 1ull << q;
                    if (tv[t][k * per_block + s]) r |= 1ull << 37; rows.push_back(r); }
                // eliminate on columns 0..36; consistent iff no row reduces to only bit 37
                int rank = 0; vector<u64> piv;
                bool bad = false;
                // incremental basis: reduce each row by basis (on bits 0..36), insert
                vector<u64> basis(37, 0); vector<char> has(37, 0);
                for (u64 r : rows) {
                    for (int b = 36; b >= 0; b--) if (r >> b & 1) { if (has[b]) r ^= basis[b]; else { basis[b] = r; has[b] = 1; rank++; r = 0; break; } }
                    if (r == (1ull << 37)) { bad = true; break; }
                }
                if (!bad) printf("op %zu target %s IN SPAN (rank %d)\n", oi, tname[t].c_str(), rank);
            }
        }
        if (oi == nops) break;
        const Op& o = c.ops[oi];
        for (int k = 0; k < NBk; k++) {
            auto& Q = qv[k]; auto& Bv = bv[k]; auto& cu = cur[k];
            if (o.code == PUSH_) { stack[k].insert(stack[k].end(), cu.begin(), cu.end()); const u64* cb = &Bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) cu[w] &= o.cond ? cb[w] : ~0ull; continue; }
            if (o.code == POP_) { for (int w = 0; w < W; w++) cu[w] = stack[k][stack[k].size() - W + w]; stack[k].resize(stack[k].size() - W); continue; }
            u64 act[W];
            if (o.cond) { const u64* cb = &Bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = cu[w] & cb[w]; } else for (int w = 0; w < W; w++) act[w] = cu[w];
            u64* Aq = &Q[(size_t)o.a * W];
            switch (o.code) {
            case X_: for (int w = 0; w < W; w++) Aq[w] ^= act[w]; break;
            case CX_: { u64* B = &Q[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & Aq[w]; break; }
            case CCX_: { u64* B = &Q[(size_t)o.b * W]; u64* C = &Q[(size_t)o.c * W]; for (int w = 0; w < W; w++) C[w] ^= act[w] & Aq[w] & B[w]; break; }
            case SWAP_: { u64* B = &Q[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 t = (Aq[w] ^ B[w]) & act[w]; Aq[w] ^= t; B[w] ^= t; } break; }
            case CSWAP_: { u64* B = &Q[(size_t)o.b * W]; u64* C = &Q[(size_t)o.c * W]; for (int w = 0; w < W; w++) { u64 t = (B[w] ^ C[w]) & act[w] & Aq[w]; B[w] ^= t; C[w] ^= t; } break; }
            case R_: for (int w = 0; w < W; w++) { rng[k].next(); Aq[w] &= ~act[w]; } break;
            case HMR_: { u64* Bb = &Bv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 r = rng[k].next(); Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); Aq[w] &= ~act[w]; } break; }
            case BINV_: { u64* Bb = &Bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
            case BS0_: { u64* Bb = &Bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
            case BS1_: { u64* Bb = &Bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
            default: break;
            }
        }
    }
    return 0;
}
