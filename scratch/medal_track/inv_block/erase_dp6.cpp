// k-flag erasure DP with debt carrying (scratch, 25.12, fork INVSQRT BLOCK).
// Model as erase_dp.cpp (atoms, helpers), plus: a fix-up phase (debt) need not be paid before the next
// measurement.  State (W, d): alive span W, pending phase d (a function of k).
//   D_W(d) = min_e [ dist_W(e) + M_W(d ^ e) ]                  (pay part e now with atoms)
//   M_W(v) = min( measure: min_{W'} min_{u in v + F(W)} 1/2 D_W'(u) + 1/2 D_W'(u ^ f),
//                 helper : min_g cost(g) + D_{W+g}(v) )
//   D_W0(d) = dist_W0(d).   Answer: D_V(0).
// usage: erase_dp3 H [-x] [-W sets] [-plan]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <array>
#include <unordered_map>
#include <algorithm>
#include <string>
#include <bitset>
#include <cmath>
#include <immintrin.h>
using namespace std;

static const int NB = 10;
static const int NV = 1 << NB;
static const uint16_t ONE = NV - 1;
static const uint16_t E10 = 1 << 9;
static const int INF = 1000000;
static bool XHELP = false;

struct Key {
    array<uint16_t, NB> b;
    int n;
    bool operator==(const Key &o) const { return n == o.n && b == o.b; }
};
struct KA { Key k; unsigned A; bool operator==(const KA &o) const { return A == o.A && k == o.k; } };
struct KeyHash;
struct KeyHash {
    size_t operator()(const Key &k) const {
        size_t h = k.n * 1315423911u;
        for (int i = 0; i < k.n; i++) h = h * 1000003u ^ k.b[i];
        return h;
    }
};
static int topbit(unsigned v) { return v ? 31 - __builtin_clz(v) : -1; }
static Key rref(const vector<uint16_t> &gens) {
    uint16_t piv[NB];
    bool has[NB];
    memset(has, 0, sizeof has);
    for (uint16_t g : gens) {
        while (g) {
            int p = topbit(g);
            if (has[p]) g ^= piv[p];
            else { piv[p] = g; has[p] = true; break; }
        }
    }
    for (int p = NB - 1; p >= 0; p--) if (has[p])
        for (int q = NB - 1; q >= 0; q--) if (q != p && has[q] && (piv[q] >> p & 1)) piv[q] ^= piv[p];
    Key k; k.n = 0; k.b.fill(0);
    for (int p = NB - 1; p >= 0; p--) if (has[p]) k.b[k.n++] = piv[p];
    return k;
}
static vector<uint16_t> elems(const Key &k) {
    vector<uint16_t> e{0};
    for (int i = 0; i < k.n; i++) { size_t m = e.size(); for (size_t j = 0; j < m; j++) e.push_back(e[j] ^ k.b[i]); }
    return e;
}
static uint16_t reduce(const Key &F, uint16_t v) {
    for (int i = 0; i < F.n; i++) { int p = topbit(F.b[i]); if (v >> p & 1) v ^= F.b[i]; }
    return v;
}
static Key addvec(const Key &k, uint16_t g) {
    vector<uint16_t> gens(k.b.begin(), k.b.begin() + k.n); gens.push_back(g); return rref(gens);
}

// digit factors: for i in S, factor p_i (sigma bit 1, "digit i nonzero") or not p_i (sigma bit 0).
// z = classes where the product is x-dependent, lo = classes where it is 1 (elsewhere 0).
struct SInfo { uint16_t z, lo; int f; vector<int> S; int sigma; unsigned dm; };
static vector<SInfo> SS;
static int MAXS = 3;
static void init_ssets() {
    for (int m = 1; m < (1 << 9); m++) {
        if (__builtin_popcount(m) > MAXS) continue;
        vector<int> S;
        for (int i = 0; i < 9; i++) if (m >> i & 1) S.push_back(i + 2);
        int f = 0;
        for (int d : S) f += (d == 10) ? 1 : 2;
        int n = S.size();
        for (int sg = 0; sg < (1 << n); sg++) {
            uint16_t z = 0, lo = 0;
            for (int c = 1; c <= 10; c++) {
                bool zero = false, below = false;
                for (int t = 0; t < n; t++) {
                    int i = S[t], s = sg >> t & 1;
                    if (i > c && s) zero = true;
                    if (i == c && !s) zero = true;
                    if (i < c) below = true;
                }
                uint16_t bit = 1 << (c == 1 ? 0 : c - 1);
                if (zero) continue;
                if (below) z |= bit; else lo |= bit;
            }
            unsigned dm = 0; for (int d : S) if (d != 10) dm |= 1u << d;
            SS.push_back({z, lo, f, S, sg, dm});
        }
    }
}

// atom description for plans
struct Atom { uint16_t v; int c; int kind; uint16_t M; int s; };  // kind 0: product (M = value), 1: (S,M)
struct Table {
    Key F;
    uint16_t NP;              // non-pivot mask: index of a reduced rep = pext(rep, NP)
    vector<uint8_t> dist;     // over quotient indices
};
struct KAHash { size_t operator()(const KA &x) const { size_t h = x.A * 2654435761u; for (int i = 0; i < x.k.n; i++) h = h * 1000003u ^ x.k.b[i]; return h ^ x.k.n; } };
static unordered_map<KA, Table *, KAHash> TAB;
static inline unsigned qidx(const Table *T, uint16_t v) { return _pext_u32(reduce(T->F, v), T->NP); }
static inline uint16_t qrep(const Table *T, unsigned i) { return _pdep_u32(i, T->NP); }

static Table *table(const Key &W, unsigned A) {
    auto it = TAB.find(KA{W, A});
    if (it != TAB.end()) return it->second;
    Key We = addvec(W, E10);
    vector<uint16_t> S1 = elems(We);
    static bitset<NV> inP2, inP3, inP4;
    inP2.reset(); inP3.reset(); inP4.reset();
    for (uint16_t a : S1) for (uint16_t b : S1) inP2[a & b] = 1;
    vector<uint16_t> P2;
    for (int v = 0; v < NV; v++) if (inP2[v]) P2.push_back(v);
    vector<uint16_t> gens = S1; gens.insert(gens.end(), P2.begin(), P2.end());
    Key F = rref(gens);
    for (uint16_t p : P2) for (uint16_t c : S1) inP3[p & c] = 1;
    for (uint16_t p : P2) for (uint16_t q : P2) inP4[p & q] = 1;
    vector<int> rM(NV, INF);
    rM[ONE] = 0;
    for (uint16_t a : S1) if (a != 0 && a != ONE) rM[a] = min(rM[a], 1);
    for (uint16_t p : P2) for (uint16_t a : S1) { uint16_t m = p ^ a; if (rM[m] > 2) rM[m] = 2; }
    Table *T = new Table;
    T->F = F;
    uint16_t piv = 0;
    for (int i = 0; i < F.n; i++) piv |= 1 << topbit(F.b[i]);
    T->NP = (~piv) & ONE;
    unsigned Q = 1u << (NB - F.n);
    vector<int> best(Q, INF);
    auto add = [&](uint16_t v, int c) { unsigned r = qidx(T, v); if (r && c < best[r]) best[r] = c; };
    for (int v = 0; v < NV; v++) {
        if (inP3[v]) add(v, 1);
        if (inP4[v]) add(v, 2);
    }
    for (size_t si = 0; si < SS.size(); si++) {
        const SInfo &s = SS[si];
        for (int m = 1; m < NV; m++) {
            if (rM[m] >= INF) continue;
            if (m & s.z) continue;
            int c = s.f - __builtin_popcount(s.dm & A) + rM[m] - 2; if (c < 0) c = 0;
            add(m & s.lo, c);
        }
    }
    vector<pair<unsigned, int>> atoms;
    for (unsigned r = 1; r < Q; r++) if (best[r] < INF) atoms.push_back({r, best[r]});
    T->dist.assign(Q, 255);
    T->dist[0] = 0;
    // quotient XOR: index space is a vector space (pext is linear on reduced reps)
    for (int c = 0; c < 60; c++) {
        for (unsigned v = 0; v < Q; v++) {
            if (T->dist[v] != c) continue;
            for (auto &a : atoms) {
                unsigned w = v ^ a.first;
                int nd = c + a.second;
                if (nd < T->dist[w]) T->dist[w] = nd;
            }
        }
    }
    TAB[KA{W, A}] = T;
    return T;
}
static int distf(Table *T, uint16_t f) { return T->dist[qidx(T, f)]; }

static Key W0;
struct Hyp { Key Wp; uint16_t f; };
static vector<Hyp> hyperplanes(const Key &W) {
    vector<uint16_t> rest;
    Key cur = W0;
    for (int i = 0; i < W.n; i++) {
        uint16_t b = W.b[i];
        if (reduce(cur, b)) { rest.push_back(b); cur = addvec(cur, b); }
    }
    int d = rest.size();
    vector<Hyp> out;
    for (int fn = 1; fn < (1 << d); fn++) {
        int piv = __builtin_ctz(fn);
        vector<uint16_t> ker{ONE, E10};
        for (int i = 0; i < d; i++) {
            if (i == piv) continue;
            ker.push_back((fn >> i & 1) ? (uint16_t)(rest[i] ^ rest[piv]) : rest[i]);
        }
        out.push_back({rref(ker), rest[piv]});
    }
    return out;
}
struct Helper { uint16_t g; int cost; };
static vector<Helper> helpers(const Key &W, unsigned A) {
    Key We = addvec(W, E10);
    vector<uint16_t> S1 = elems(We);
    vector<int> seen(NV, 0);
    vector<Helper> out;
    for (uint16_t a : S1) for (uint16_t b : S1) {
        uint16_t g = reduce(We, a & b);
        if (g && !seen[g]) { seen[g] = 1; out.push_back({g, 1}); }
    }
    for (const SInfo &s : SS) {
        if (s.S.size() != 1 || !(A >> s.S[0] & 1)) continue;
        for (uint16_t m : S1) {
            if (!m || (m & s.z)) continue;
            uint16_t g = reduce(We, m & s.lo);
            if (g && !seen[g]) { seen[g] = 3; out.push_back({g, 1}); }
        }
    }
    if (XHELP) {
        for (uint16_t m : S1) {
            if (!m) continue;
            int t = topbit(m);
            for (int j = 2; j <= 9; j++) {
                if (t > j - 1) continue;
                uint16_t g = reduce(We, m & (uint16_t)((1 << (j - 1)) - 1));
                if (g && !seen[g]) { seen[g] = 2; out.push_back({g, 2}); }
            }
        }
    }
    return out;
}

// D_W over quotient indices of F(W)
struct Sol {
    Table *T;
    vector<float> D, M;
    vector<int8_t> mkind;   // 0 measure, 1 helper
    vector<int16_t> mhyp;
    vector<uint16_t> mrep;  // chosen representative u (full value)
    vector<uint16_t> pe;    // e paid now (full value, a reduced rep)
};
static inline float getD(const Sol *S, uint16_t v) { return S->D[qidx(S->T, v)]; }
static unordered_map<KA, Sol *, KAHash> MEMO[8];
static int MAXA = 2;
static unsigned ADIG = 0x3FC;  // digits allowed for ancillas (2..9)
static long long NST = 0;

static Sol *solve(const Key &W, unsigned A, int h) {
    auto it = MEMO[h].find(KA{W, A});
    if (it != MEMO[h].end()) return it->second;
    NST++;
    Table *T = table(W, A);
    unsigned Q = 1u << (NB - T->F.n);
    Sol *S = new Sol;
    S->T = T;
    S->D.assign(Q, 1e9f);
    S->M.assign(Q, 1e9f);
    S->mkind.assign(Q, -1);
    S->mhyp.assign(Q, -1);
    S->mrep.assign(Q, 0);
    S->pe.assign(Q, 0);
    if (W == W0) {
        for (unsigned i = 0; i < Q; i++) { S->D[i] = T->dist[i]; S->pe[i] = qrep(T, i); }
        MEMO[h][KA{W, A}] = S;
        return S;
    }
    vector<unsigned> idx(NV);
    for (int v = 0; v < NV; v++) idx[v] = qidx(T, v);
    vector<Hyp> hyps = hyperplanes(W);
    for (size_t hi = 0; hi < hyps.size(); hi++) {
        Sol *Sp = solve(hyps[hi].Wp, A, h);
        uint16_t f = hyps[hi].f;
        for (int u = 0; u < NV; u++) {
            float val = 0.5f * getD(Sp, u) + 0.5f * getD(Sp, u ^ f);
            unsigned r = idx[u];
            if (val < S->M[r] - 1e-7f) { S->M[r] = val; S->mkind[r] = 0; S->mhyp[r] = hi; S->mrep[r] = u; }
        }
    }
    if (h > 0) {
        vector<Helper> hl = helpers(W, A);
        for (size_t gi = 0; gi < hl.size(); gi++) {
            Key Wg = addvec(W, hl[gi].g);
            Sol *Sg = solve(Wg, A, h - 1);
            for (unsigned r = 0; r < Q; r++) {
                uint16_t u = qrep(T, r);
                float val = hl[gi].cost + getD(Sg, u);
                if (val < S->M[r] - 1e-7f) { S->M[r] = val; S->mkind[r] = 1; S->mhyp[r] = gi; S->mrep[r] = u; }
            }
        }
    }
    if (__builtin_popcount(A) < MAXA) {
        for (int j = 2; j <= 9; j++) {
            if ((A >> j & 1) || !(ADIG >> j & 1)) continue;
            Sol *Sa = solve(W, A | (1u << j), h);
            for (unsigned r = 0; r < Q; r++) {
                uint16_t u = qrep(T, r);
                float val = 1.0f + getD(Sa, u);
                if (val < S->M[r] - 1e-7f) { S->M[r] = val; S->mkind[r] = 2; S->mhyp[r] = j; S->mrep[r] = u; }
            }
        }
    }
    for (unsigned d = 0; d < Q; d++) {
        float b = 1e9f; unsigned be = 0;
        for (unsigned e = 0; e < Q; e++) {
            int de = T->dist[e];
            if (de >= 255) continue;
            float val = de + S->M[d ^ e];
            if (val < b - 1e-7f) { b = val; be = e; }
        }
        S->D[d] = b; S->pe[d] = qrep(T, be);
    }
    MEMO[h][KA{W, A}] = S;
    return S;
}

static string show(uint16_t v) {
    string s = "{";
    bool first = true;
    for (int b = 0; b < NB; b++) if (v >> b & 1) {
        if (!first) s += ",";
        first = false;
        s += (b == 0) ? "01" : to_string(b + 1);
    }
    return s + "}";
}
static string showK(const Key &k) {
    string s = "[";
    for (int i = 0; i < k.n; i++) { if (i) s += " "; s += show(k.b[i]); }
    return s + "]";
}
static uint16_t cls(const vector<int> &ks) {
    uint16_t m = 0;
    for (int k : ks) m |= 1 << (k <= 1 ? 0 : k - 1);
    return m;
}

static void plan(const Key &W, unsigned A, int h, uint16_t d, int depth, double p) {
    Sol *S = solve(W, A, h);
    Table *T = table(W, A);
    string ind(2 * depth, ' ');
    uint16_t e = S->pe[qidx(T, d)];
    uint16_t rest = reduce(T->F, d ^ e);
    printf("%sp=%.4f W=%s A=%x debt %s cost %.4f", ind.c_str(), p, showK(W).c_str(), A, show(reduce(T->F, d)).c_str(),
           getD(S, d));
    if (distf(T, e)) printf("  pay %s (%d atoms)", show(e).c_str(), distf(T, e));
    printf("\n");
    if (W == W0) return;
    unsigned ri = qidx(T, rest);
    int k = S->mkind[ri];
    if (k < 0) { printf("%s  (no move; rest %s)\n", ind.c_str(), show(rest).c_str()); return; }
    if (k == 0) {
        vector<Hyp> hyps = hyperplanes(W);
        const Hyp &hp = hyps[S->mhyp[ri]];
        uint16_t u = S->mrep[ri];
        printf("%s  measure %s (carry %s)\n", ind.c_str(), show(hp.f).c_str(), show(u).c_str());
        plan(hp.Wp, A, h, u, depth + 1, p * 0.5);
        plan(hp.Wp, A, h, u ^ hp.f, depth + 1, p * 0.5);
    } else if (k == 2) {
        int j = S->mhyp[ri];
        printf("%s  ancilla t%d (cost 1)\n", ind.c_str(), j);
        plan(W, A | (1u << j), h, rest, depth, p);
    } else {
        vector<Helper> hl = helpers(W, A);
        const Helper &g = hl[S->mhyp[ri]];
        printf("%s  helper %s (cost %d)\n", ind.c_str(), show(g.g).c_str(), g.cost);
        plan(addvec(W, g.g), A, h - 1, rest, depth, p);
    }
}

int main(int argc, char **argv) {
    int H = argc > 1 ? atoi(argv[1]) : 0;
    bool doplan = false;
    vector<vector<int>> flags = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 1, 2, 3}, {0, 1, 2, 3, 4, 5, 6, 7}, {6, 7, 8},
        {0, 1, 2, 3, 4, 7, 8}, {0, 1, 2}, {2, 3, 4, 5, 6, 7, 8}};
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-x")) XHELP = true;
        else if (!strcmp(argv[i], "-plan")) doplan = true;
        else if (!strcmp(argv[i], "-maxa") && i + 1 < argc) MAXA = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-adig") && i + 1 < argc) ADIG = strtoul(argv[++i], 0, 16);
        else if (!strcmp(argv[i], "-W") && i + 1 < argc) {
            flags.clear();
            string s = argv[++i];
            size_t pos = 0;
            while (pos <= s.size()) {
                size_t e = s.find('/', pos);
                if (e == string::npos) e = s.size();
                string part = s.substr(pos, e - pos);
                vector<int> ks;
                size_t p2 = 0;
                while (p2 < part.size()) {
                    size_t e2 = part.find(',', p2);
                    if (e2 == string::npos) e2 = part.size();
                    if (e2 > p2) ks.push_back(atoi(part.substr(p2, e2 - p2).c_str()));
                    p2 = e2 + 1;
                }
                flags.push_back(ks);
                pos = e + 1;
            }
        }
    }
    init_ssets();
    W0 = rref({ONE, E10});
    vector<uint16_t> gens{ONE, E10};
    for (auto &f : flags) gens.push_back(cls(f));
    Key W = rref(gens);
    printf("span dim %d: %s\n", W.n, showK(W).c_str());
    for (int h = 0; h <= H; h++) {
        Sol *S = solve(W, 0, h);
        printf("h=%d  optimum %.6f   states %lld  tables %zu\n", h, getD(S, 0), NST, TAB.size());
        fflush(stdout);
    }
    if (doplan) plan(W, 0, H, 0, 0, 1.0);
    return 0;
}
