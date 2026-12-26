// invstate (inv_hunt, 26.12): state tools for invsqrt circuits, built on tools/invsim.cpp semantics.
//   invstate live circ.iops max_x out.bin [--seed S]      per op: u64 OR-mask over x of qubits nonzero AFTER the op,
//                                                          then u64 mask of qubits not-always-one (as 2 u64 per op)
//   invstate dump circ.iops max_x OP out.bin [--seed S]   qubit values BEFORE op OP for all x: nq x nwx u64 (bit-packed,
//                                                          x-1 = bit index), then nb x nwx u64 classical bits
// Random bits for HMR/R follow invsim's per-block RNG (seed, block index), single repetition.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <vector>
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
    if (argc < 5) { fprintf(stderr, "usage: see header\n"); return 2; }
    string mode = argv[1];
    Circ c = load(argv[2]);
    u64 max_x = strtoull(argv[3], nullptr, 10);
    long dump_op = -1; const char* out; int ai;
    if (mode == "dump") { dump_op = atol(argv[4]); out = argv[5]; ai = 6; } else { out = argv[4]; ai = 5; }
    u64 seed = 1; int threads = 16;
    for (int i = ai; i < argc; i++) { string a = argv[i]; if (a == "--seed") seed = strtoull(argv[++i], nullptr, 10); else if (a == "--threads") threads = atoi(argv[++i]); }
    const u64 nwx = (max_x + 63) / 64;
    const u64 per_block = 64ull * W, nblocks = (max_x + per_block - 1) / per_block;
    size_t nops = c.ops.size();
    vector<u64> gnz(mode == "live" ? nops : 0, 0), gno(mode == "live" ? nops : 0, 0);
    vector<u64> gh(mode == "hash" ? nops * 4 : 0, 0);
    vector<u64> dq(mode == "dump" ? (size_t)c.nq * nwx : 0, 0), db(mode == "dump" ? (size_t)c.nb * nwx : 0, 0);
    atomic<u64> next_block{0}; mutex mu;
    auto worker = [&]() {
        vector<u64> qv((size_t)c.nq * W), bv((size_t)c.nb * W), stack;
        vector<u64> nz(gnz.size(), 0), no(gno.size(), 0);
        vector<u64> hh(gh.size(), 0);
        for (;;) {
            u64 blk = next_block++; if (blk >= nblocks) break;
            u64 b0 = blk * per_block;
            Rng rng(seed * 0x2545F4914F6CDD1Dull + blk * 0x9E3779B97F4A7C15ull + 12345);
            fill(qv.begin(), qv.end(), 0); fill(bv.begin(), bv.end(), 0);
            u64 valid[W], cur[W];
            for (int w = 0; w < W; w++) { u64 lo = b0 + 64ull * w; valid[w] = lo + 64 <= max_x ? ~0ull : lo >= max_x ? 0 : ((1ull << (max_x - lo)) - 1); }
            for (int s = 0; s < (int)per_block; s++) { u64 x = b0 + s + 1; if (x > max_x) break; for (size_t i = 0; i < c.xq.size(); i++) if (x >> i & 1) qv[(size_t)c.xq[i] * W + (s >> 6)] |= 1ull << (s & 63); }
            memcpy(cur, valid, sizeof cur); stack.clear();
            for (size_t oi = 0; oi < nops; oi++) {
                if ((long)oi == dump_op) {
                    for (uint32_t q = 0; q < c.nq; q++) for (int w = 0; w < W; w++) { u64 g = (b0 + 64ull * w) / 64; if (g < nwx) dq[(size_t)q * nwx + g] = qv[(size_t)q * W + w] & valid[w]; }
                    for (uint32_t q = 0; q < c.nb; q++) for (int w = 0; w < W; w++) { u64 g = (b0 + 64ull * w) / 64; if (g < nwx) db[(size_t)q * nwx + g] = bv[(size_t)q * W + w] & valid[w]; }
                }
                const Op& o = c.ops[oi];
                if (o.code == PUSH_) { stack.insert(stack.end(), cur, cur + W); const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) cur[w] &= o.cond ? cb[w] : ~0ull; goto rec; }
                if (o.code == POP_) { memcpy(cur, &stack[stack.size() - W], sizeof cur); stack.resize(stack.size() - W); goto rec; }
                {
                u64 act[W];
                if (o.cond) { const u64* cb = &bv[(size_t)o.cb * W]; for (int w = 0; w < W; w++) act[w] = cur[w] & cb[w]; } else memcpy(act, cur, sizeof act);
                u64* Aq = &qv[(size_t)o.a * W];
                switch (o.code) {
                case X_: for (int w = 0; w < W; w++) Aq[w] ^= act[w]; break;
                case CX_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) B[w] ^= act[w] & Aq[w]; break; }
                case CCX_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) C[w] ^= act[w] & Aq[w] & B[w]; break; }
                case SWAP_: { u64* B = &qv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 t = (Aq[w] ^ B[w]) & act[w]; Aq[w] ^= t; B[w] ^= t; } break; }
                case CSWAP_: { u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W]; for (int w = 0; w < W; w++) { u64 t = (B[w] ^ C[w]) & act[w] & Aq[w]; B[w] ^= t; C[w] ^= t; } break; }
                case R_: for (int w = 0; w < W; w++) { rng.next(); Aq[w] &= ~act[w]; } break;
                case HMR_: { u64* Bb = &bv[(size_t)o.b * W]; for (int w = 0; w < W; w++) { u64 r = rng.next(); Bb[w] = (Bb[w] & ~act[w]) | (r & act[w]); Aq[w] &= ~act[w]; } break; }
                case BINV_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] ^= act[w]; break; }
                case BS0_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] &= ~act[w]; break; }
                case BS1_: { u64* Bb = &bv[(size_t)o.a * W]; for (int w = 0; w < W; w++) Bb[w] |= act[w]; break; }
                default: break;
                }
                }
                if (!hh.empty() && o.code != PUSH_ && o.code != POP_) {
                    uint32_t tq[2]; int nt = 0;
                    switch (o.code) { case X_: case R_: case HMR_: tq[nt++] = o.a; break; case CX_: tq[nt++] = o.b; break; case CCX_: tq[nt++] = o.c; break;
                        case SWAP_: tq[nt++] = o.a; tq[nt++] = o.b; break; case CSWAP_: tq[nt++] = o.b; tq[nt++] = o.c; break; default: break; }
                    for (int t = 0; t < nt; t++) {
                        const u64* V = &qv[(size_t)tq[t] * W]; u64 h0 = 0, h1 = 0;
                        for (int w = 0; w < W; w++) { u64 gi = (b0 / 64) + w; u64 v = V[w] & valid[w], nv = ~V[w] & valid[w];
                            u64 z = v * 0x9E3779B97F4A7C15ull ^ (gi * 0xD1B54A32D192ED03ull + 0x632BE59BD9B4E019ull); z = (z ^ (z >> 31)) * 0xBF58476D1CE4E5B9ull; z ^= z >> 29; h0 += z;
                            z = nv * 0x9E3779B97F4A7C15ull ^ (gi * 0xD1B54A32D192ED03ull + 0x632BE59BD9B4E019ull); z = (z ^ (z >> 31)) * 0xBF58476D1CE4E5B9ull; z ^= z >> 29; h1 += z; }
                        hh[oi * 4 + t * 2] += h0; hh[oi * 4 + t * 2 + 1] += h1;
                    }
                }
                rec:
                if (!nz.empty()) {
                    u64 m = 0, n1 = 0;
                    for (uint32_t q = 0; q < c.nq; q++) { u64 orv = 0, nt = 0; for (int w = 0; w < W; w++) { orv |= qv[(size_t)q * W + w] & valid[w]; nt |= ~qv[(size_t)q * W + w] & valid[w]; } if (orv) m |= 1ull << q; if (nt) n1 |= 1ull << q; }
                    nz[oi] |= m; no[oi] |= n1;
                }
            }
        }
        lock_guard<mutex> g(mu);
        for (size_t i = 0; i < nz.size(); i++) { gnz[i] |= nz[i]; gno[i] |= no[i]; }
        for (size_t i = 0; i < hh.size(); i++) gh[i] += hh[i];
    };
    vector<thread> th; for (int t = 0; t < threads; t++) th.emplace_back(worker); for (auto& t : th) t.join();
    FILE* g = fopen(out, "wb");
    if (mode == "hash") { fwrite(gh.data(), 8, gh.size(), g); }
    else if (mode == "live") { for (size_t i = 0; i < nops; i++) { fwrite(&gnz[i], 8, 1, g); fwrite(&gno[i], 8, 1, g); } }
    else { fwrite(&max_x, 8, 1, g); fwrite(&c.nq, 4, 1, g); fwrite(&c.nb, 4, 1, g); fwrite(dq.data(), 8, dq.size(), g); fwrite(db.data(), 8, db.size(), g); }
    fclose(g);
    return 0;
}
