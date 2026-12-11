// flip12: flip-graph random walk (Kauers-Moosbauer) for rank decompositions of a 12x12x12 GF(2) tensor.
//
// usage: flip12 INIT.txt SEED MAXFLIPS PLATEAU OUTPREFIX [TARGET]
//   INIT.txt  lines "a b c" (hex 12-bit masks); the tensor is T = sum_t a_t (x) b_t (x) c_t.
//   PLATEAU   flips without a rank drop before a plus transition (rank + 1).
//   Writes OUTPREFIX_r<rank>.txt whenever a new best rank is reached (verified against T).
// Moves:
//   flip (shared factor in one mode, e.g. a_i = a_j):  (a,b_i,c_i),(a,b_j,c_j) -> (a,b_i+b_j,c_i),(a,b_j,c_i+c_j)
//   reduction: among the terms that share a factor x in one mode, a linear dependency y_k0 = sum_{k in S} y_k of the
//   second-mode vectors removes term k0 (z_k += z_k0 for k in S).  Zero terms are dropped.
//   plus transition: (a1,b1,c1) -> (a1+a2,b1,c1) + (a2,b1,c1), which opens flips with term 2.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
typedef uint16_t u16;

struct Scheme { std::vector<u16> v[3]; int r() const { return (int)v[0].size(); } };

static void tensor(const Scheme& s, uint16_t T[12][12]) {
    memset(T, 0, sizeof(uint16_t) * 144);
    for (int t = 0; t < s.r(); t++)
        for (int i = 0; i < 12; i++) if (s.v[0][t] >> i & 1)
            for (int j = 0; j < 12; j++) if (s.v[1][t] >> j & 1) T[i][j] ^= s.v[2][t];
}

static void drop(Scheme& s, int t) {
    for (int m = 0; m < 3; m++) { s.v[m][t] = s.v[m].back(); s.v[m].pop_back(); }
}

// Try one reduction anywhere in the scheme.  Returns true if the rank dropped.
static bool reduce_once(Scheme& s) {
    int r = s.r();
    for (int t = 0; t < r; t++) if (!s.v[0][t] || !s.v[1][t] || !s.v[2][t]) { drop(s, t); return true; }
    static std::vector<int> order;
    order.resize(r);
    for (int m = 0; m < 3; m++) {
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        // group terms by their mode-m value
        for (int t = 0; t < r; t++) order[t] = t;
        std::sort(order.begin(), order.end(), [&](int x, int y) { return s.v[m][x] < s.v[m][y]; });
        for (int g0 = 0; g0 < r;) {
            int g1 = g0; while (g1 < r && s.v[m][order[g1]] == s.v[m][order[g0]]) g1++;
            int n = g1 - g0;
            if (n >= 2) {
                for (int side = 0; side < 2; side++) {
                    int my = side ? m2 : m1, mz = side ? m1 : m2;
                    // Gaussian elimination on the my-vectors, tracking combinations
                    int nb = 0; u16 bv[12]; uint64_t bc[12];
                    for (int k = 0; k < n && k < 13; k++) {  // 13 vectors in GF(2)^12 are always dependent
                        int t = order[g0 + k]; u16 y = s.v[my][t]; uint64_t cm = 1ull << k;
                        for (int q = 0; q < nb; q++) if ((y ^ bv[q]) < y) { y ^= bv[q]; cm ^= bc[q]; }
                        if (!y) {
                            // dependency: sum over set bits of cm of y = 0 ; choose k0 = k
                            int k0 = k; int t0 = order[g0 + k0];
                            for (int q = 0; q < n; q++) if (q != k0 && (cm >> q & 1)) s.v[mz][order[g0 + q]] ^= s.v[mz][t0];
                            drop(s, t0);
                            return true;
                        }
                        bv[nb] = y; bc[nb] = cm; nb++;
                        // keep basis sorted by leading bit for the reduction test above
                        for (int q = nb - 1; q > 0 && bv[q] > bv[q - 1]; q--) { std::swap(bv[q], bv[q - 1]); std::swap(bc[q], bc[q - 1]); }
                    }
                }
            }
            g0 = g1;
        }
    }
    return false;
}

static void save(const Scheme& s, const char* prefix, uint16_t T0[12][12]) {
    uint16_t T[12][12]; tensor(s, T);
    if (memcmp(T, T0, sizeof(T))) { fprintf(stderr, "BUG: scheme does not match the tensor\n"); exit(3); }
    char name[512]; snprintf(name, sizeof name, "%s_r%d.txt", prefix, s.r());
    FILE* f = fopen(name, "w");
    for (int t = 0; t < s.r(); t++) fprintf(f, "%03x %03x %03x\n", s.v[0][t], s.v[1][t], s.v[2][t]);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: flip12 INIT SEED MAXFLIPS PLATEAU OUTPREFIX [TARGET]\n"); return 1; }
    Scheme s;
    FILE* f = fopen(argv[1], "r"); unsigned a, b, c;
    while (fscanf(f, "%x %x %x", &a, &b, &c) == 3) { s.v[0].push_back(a); s.v[1].push_back(b); s.v[2].push_back(c); }
    fclose(f);
    uint16_t T0[12][12]; tensor(s, T0);
    std::mt19937_64 rng(strtoull(argv[2], 0, 10));
    long long maxflips = atoll(argv[3]), plateau = atoll(argv[4]);
    int target = argc > 6 ? atoi(argv[6]) : 0;
    while (reduce_once(s)) {}
    int best = s.r(); Scheme bestS = s; long long since = 0, plus = 0, flips = 0;
    fprintf(stderr, "start rank %d\n", best);
    std::vector<int> cand; cand.reserve(64);
    for (long long it = 0; it < maxflips; it++) {
        int r = s.r();
        int i = rng() % r, m = rng() % 3;
        cand.clear();
        for (int k = 0; k < r; k++) if (k != i && s.v[m][k] == s.v[m][i]) cand.push_back(k);
        if (!cand.empty()) {
            int j = cand[rng() % cand.size()];
            int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
            if (rng() & 1) std::swap(m1, m2);
            s.v[m1][i] ^= s.v[m1][j];
            s.v[m2][j] ^= s.v[m2][i];
            flips++; since++;
            if (s.v[m1][i] == 0 || s.v[m2][j] == 0 || true) { while (reduce_once(s)) {} }
            if (s.r() < best) {
                best = s.r(); bestS = s; since = 0;
                save(s, argv[5], T0);
                fprintf(stderr, "flip %lld: rank %d (plus transitions so far %lld)\n", flips, best, plus);
                if (best <= target) return 0;
            }
        } else since++;
        if (since > plateau) {
            if (rng() % 4 == 0 || s.r() > best + 4) s = bestS;
            int r2 = s.r();
            int p = rng() % r2, q = rng() % r2;
            if (p == q) continue;
            int mm = rng() % 3;
            if (s.v[mm][p] == s.v[mm][q]) continue;
            u16 nv[3] = {s.v[0][p], s.v[1][p], s.v[2][p]}; nv[mm] = s.v[mm][q];
            s.v[mm][p] ^= s.v[mm][q];
            for (int k = 0; k < 3; k++) s.v[k].push_back(nv[k]);
            since = 0; plus++;
        }
    }
    fprintf(stderr, "done: best rank %d, flips %lld, plus transitions %lld\n", best, flips, plus);
    return 0;
}
