// condmerge (26.12, scratch/dqi_cse): static screen for mergeable repeats of a Toffoli-like gate in a dqisim .ops file.
//
// G in {CCX, CCZ, CSWAP} is an involution, so G^c1 ... G^c2 = G^(c1 xor c2) whenever G commutes with every op in
// between (exact identity, no new failure mode).  Expected Toffolis drop from E[c1] + E[c2] to E[c1 xor c2]
// (0.5 for two independent fair records, 1 when one copy is unconditional, 2 when both are).
// Commutation is checked syntactically:
//   CCZ a b c : no op in between flips / swaps / resets a, b or c (controls and diagonal uses are fine);
//   CCX a b t : a, b not flipped; t not used as a control, in a diagonal gate, swapped, reset or measured
//               (X-type writes into t commute);
//   CSWAP a b c : a not flipped; b and c not touched at all.
// The condition of a gate = the bits on the PUSH_CONDITION stack (conditional pushes) plus its own `if b`.
// usage: condmerge circuit.ops [out.tsv]
//   out.tsv: i_first i_second code a b c  ctx_first ctx_second  (ctx = '+'-joined bit list, 'U' = unconditional)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
typedef uint64_t u64;
enum : uint8_t { X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_ };
struct Op { uint8_t code, cond; uint16_t pad; uint32_t a, b, c, cb; };
static_assert(sizeof(Op) == 20, "op size");

struct Prev { u64 i; string ctx; bool inpush; };

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: condmerge circuit.ops [out.tsv]\n"); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 2; }
    u64 n; uint32_t nq, nb, ns, ne;
    if (fread(&n, 8, 1, f) != 1 || fread(&nq, 4, 1, f) != 1 || fread(&nb, 4, 1, f) != 1 || fread(&ns, 4, 1, f) != 1 ||
        fread(&ne, 4, 1, f) != 1) return 3;
    for (uint32_t i = 0; i < ns + ne; i++) { uint32_t k; if (fread(&k, 4, 1, f) != 1) return 3; fseek(f, 4L * k, SEEK_CUR); }
    FILE* g = argc > 2 ? fopen(argv[2], "w") : nullptr;
    vector<u64> lastFlip(nq, 0), lastRead(nq, 0), lastSwapReset(nq, 0), lastAny(nq, 0);
    // all times are 1-based op indices (0 = never)
    unordered_map<u64, Prev> prev;  // key: code | a | b | c packed
    prev.reserve(1 << 20);
    vector<pair<bool, uint32_t>> stk;  // (conditional push, bit)
    u64 cnt[3][3] = {{0}};             // [first U/C/P][second U/C/P]  U uncond, C own cond only, P inside a cond push
    u64 ctype[3][3] = {{0}};
    u64 nt = 0, rep[3] = {0}, why[5] = {0}, dist[41] = {0};
    const size_t CH = 1 << 20;
    vector<Op> buf(CH);
    u64 t = 0;
    auto key = [](uint8_t code, uint32_t a, uint32_t b, uint32_t c) {
        return ((u64)code << 60) | ((u64)a << 40) | ((u64)b << 20) | (u64)c;
    };
    while (t < n) {
        size_t m = fread(buf.data(), sizeof(Op), min<u64>(CH, n - t), f);
        if (!m) break;
        for (size_t z = 0; z < m; z++) {
            const Op& o = buf[z];
            u64 i = ++t;
            switch (o.code) {
            case PUSH_: stk.push_back({o.cond != 0, o.cb}); continue;
            case POP_: if (!stk.empty()) stk.pop_back(); continue;
            case BINV_: case BS0_: case BS1_: case NEG_: continue;
            default: break;
            }
            uint32_t a = o.a, b = o.b, c = o.c;
            if (o.code == CCX_ || o.code == CCZ_ || o.code == CSWAP_) {
                nt++;
                uint32_t ka = a, kb = b, kc = c;
                if (o.code == CCZ_) { if (ka > kb) swap(ka, kb); if (kb > kc) swap(kb, kc); if (ka > kb) swap(ka, kb); }
                else if (o.code == CCX_) { if (ka > kb) swap(ka, kb); }
                else { if (kb > kc) swap(kb, kc); }
                string ctx;
                bool inpush = false;
                for (auto& s : stk) if (s.first) { ctx += (ctx.empty() ? "" : "+") + to_string(s.second); inpush = true; }
                if (o.cond) ctx += (ctx.empty() ? "" : "+") + to_string(o.cb);
                if (ctx.empty()) ctx = "U";
                ctype[o.code == CCZ_ ? 1 : o.code == CCX_ ? 0 : 2][ctx == "U" ? 0 : inpush ? 2 : 1]++;
                u64 k = key(o.code, ka, kb, kc);
                auto it = prev.find(k);
                if (it != prev.end()) {
                    u64 j = it->second.i;
                    bool ok;
                    if (o.code == CCZ_) ok = lastFlip[a] < j && lastFlip[b] < j && lastFlip[c] < j &&
                                             lastSwapReset[a] < j && lastSwapReset[b] < j && lastSwapReset[c] < j;
                    else if (o.code == CCX_) ok = lastFlip[a] < j && lastFlip[b] < j && lastSwapReset[a] < j &&
                                                  lastSwapReset[b] < j && lastRead[c] < j && lastSwapReset[c] < j;
                    else ok = lastFlip[a] < j && lastSwapReset[a] < j && lastAny[b] == j && lastAny[c] == j;
                    rep[o.code == CCZ_ ? 1 : o.code == CCX_ ? 0 : 2]++;
                    {
                        int r = 0;
                        if (o.code == CCZ_) r = (lastFlip[a] >= j || lastFlip[b] >= j || lastFlip[c] >= j) ? 1 : 2;
                        else if (o.code == CCX_) r = (lastFlip[a] >= j || lastFlip[b] >= j) ? 1 : (lastRead[c] >= j ? 3 : 2);
                        else r = lastFlip[a] >= j ? 1 : 4;
                        if (!ok) why[r]++;
                        u64 d = i - j; int lb = 0; while ((1ull << (lb + 1)) <= d && lb < 40) lb++;
                        if (!ok) dist[lb]++;
                    }
                    if (ok) {
                        int f1 = it->second.ctx == "U" ? 0 : it->second.inpush ? 2 : 1;
                        int f2 = ctx == "U" ? 0 : inpush ? 2 : 1;
                        cnt[f1][f2]++;
                        if (g) fprintf(g, "%llu\t%llu\t%u\t%u\t%u\t%u\t%s\t%s\n", (unsigned long long)j - 1,
                                       (unsigned long long)i - 1, o.code, a, b, c, it->second.ctx.c_str(), ctx.c_str());
                    }
                }
                prev[k] = {i, ctx, inpush};
            }
            // update per-qubit access times for this op (after the check)
            switch (o.code) {
            case X_: lastFlip[a] = i; lastAny[a] = i; break;
            case CX_: lastRead[a] = i; lastFlip[b] = i; lastAny[a] = lastAny[b] = i; break;
            case CCX_: lastRead[a] = lastRead[b] = i; lastFlip[c] = i; lastAny[a] = lastAny[b] = lastAny[c] = i; break;
            case Z_: lastRead[a] = i; lastAny[a] = i; break;
            case CZ_: lastRead[a] = lastRead[b] = i; lastAny[a] = lastAny[b] = i; break;
            case CCZ_: lastRead[a] = lastRead[b] = lastRead[c] = i; lastAny[a] = lastAny[b] = lastAny[c] = i; break;
            case SWAP_: lastSwapReset[a] = lastSwapReset[b] = i; lastFlip[a] = lastFlip[b] = i; lastAny[a] = lastAny[b] = i; break;
            case CSWAP_: lastRead[a] = i; lastSwapReset[b] = lastSwapReset[c] = i; lastFlip[b] = lastFlip[c] = i;
                         lastAny[a] = lastAny[b] = lastAny[c] = i; break;
            case R_: case HMR_: lastSwapReset[a] = i; lastFlip[a] = i; lastAny[a] = i; break;
            default: break;
            }
        }
    }
    fclose(f);
    if (g) fclose(g);
    printf("\nops %llu, Toffoli-like %llu\n", (unsigned long long)t, (unsigned long long)nt);
    printf("repeats of an earlier identical gate: CCX %llu CCZ %llu CSWAP %llu\n", (unsigned long long)rep[0],
           (unsigned long long)rep[1], (unsigned long long)rep[2]);
    printf("blocked: control flipped %llu, other %llu, CCX target read %llu, CSWAP b/c touched %llu\n",
           (unsigned long long)why[1], (unsigned long long)why[2], (unsigned long long)why[3], (unsigned long long)why[4]);
    for (int x = 0; x <= 40; x++) if (dist[x]) printf("  blocked repeats at distance [2^%d, 2^%d): %llu\n", x, x + 1, (unsigned long long)dist[x]);
    const char* nm[3] = {"U", "C", "P"};
    const char* gn[3] = {"CCX", "CCZ", "CSWAP"};
    for (int x = 0; x < 3; x++) printf("%s static: uncond %llu, own if %llu, inside cond push %llu\n", gn[x],
        (unsigned long long)ctype[x][0], (unsigned long long)ctype[x][1], (unsigned long long)ctype[x][2]);
    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++)
        printf("mergeable pairs first %s second %s: %llu\n", nm[x], nm[y], (unsigned long long)cnt[x][y]);
    return 0;
}
