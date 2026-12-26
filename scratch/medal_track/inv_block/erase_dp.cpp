// Paper gate for the k-flag erasure: adaptive MBU tree DP (scratch, 25.12, fork INVSQRT BLOCK).
// Same model as erase_dp2.py, in C++ for speed.
//
// Functions of k: 10-bit class masks. bit 0 = k in {0,1}, bit c-1 = (k == c) for c = 2..10.
// Alive span W always contains ONE and E10 (E10 = [k=10] = x20 xor x21 is x-linear).
// free set F(W) = span(W + pairwise ANDs).  atoms (value, cost):
//   S = {} : triple AND (1), 4-fold AND (2)
//   S != {} (digits in 2..10), M in W (r=1) / ONE (r=0) / W + P2 (r=2):
//        value M & low(min S), valid iff M & Z_S == 0, Z_S = classes > min S not in S,
//        cost = max(0, 2|S\{10}| + [10 in S] + r - 2)
// helpers (wires added, kept alive): g in P2(W) mod W (cost 1); optional x-helpers M & low(j), M in W,
//        top(M) <= j (cost 2) [flag -x].
// C(W,h) = min( measure: 1/2 C(W',h) + 1/2 min(dist(W',f) + C(W',h), min_g cost(g) + dist(W'+g,f) + C(W'+g,h-1)),
//               top-level helper: cost(g) + C(W+g,h-1) )
//
// usage: erase_dp H [-x] [-plan]   (flags hard-coded: q24..q30 of 064a11bf at op 32829)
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
struct KeyHash {
    size_t operator()(const Key &k) const {
        size_t h = k.n * 1315423911u;
        for (int i = 0; i < k.n; i++) h = h * 1000003u ^ k.b[i];
        return h;
    }
};

static int topbit(unsigned v) { return v ? 31 - __builtin_clz(v) : -1; }

// RREF basis from generators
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
    // full reduction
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

struct Table {
    Key F;
    vector<int> dist;   // indexed by reduced rep (full 1024 array for simplicity)
};
static unordered_map<Key, Table *, KeyHash> TAB;

struct SInfo { uint16_t z, lo; int f; };
static vector<SInfo> SS;

static void init_ssets() {
    // digit sets S subset {2..10}, |S| <= 3
    for (int m = 1; m < (1 << 9); m++) {
        if (__builtin_popcount(m) > 3) continue;
        vector<int> S;
        for (int i = 0; i < 9; i++) if (m >> i & 1) S.push_back(i + 2);
        int lo = S[0];
        uint16_t z = 0;
        for (int c = lo + 1; c <= 10; c++) if (find(S.begin(), S.end(), c) == S.end()) z |= 1 << (c - 1);
        int f = 0;
        for (int d : S) f += (d == 10) ? 1 : 2;
        SS.push_back({z, (uint16_t)((1 << (lo - 1)) - 1), f});
    }
}

static Table *table(const Key &W) {
    auto it = TAB.find(W);
    if (it != TAB.end()) return it->second;
    Key We = addvec(W, E10);
    vector<uint16_t> S1 = elems(We);
    static bitset<NV> inP2, inS1, inP3, inP4;
    inP2.reset(); inS1.reset(); inP3.reset(); inP4.reset();
    for (uint16_t a : S1) inS1[a] = 1;
    for (uint16_t a : S1) for (uint16_t b : S1) inP2[a & b] = 1;
    vector<uint16_t> P2;
    for (int v = 0; v < NV; v++) if (inP2[v]) P2.push_back(v);
    vector<uint16_t> gens = S1; gens.insert(gens.end(), P2.begin(), P2.end());
    Key F = rref(gens);
    for (uint16_t p : P2) for (uint16_t c : S1) inP3[p & c] = 1;
    for (uint16_t p : P2) for (uint16_t q : P2) inP4[p & q] = 1;
    // M candidates with r
    vector<int> rM(NV, INF);
    rM[ONE] = 0;
    for (uint16_t a : S1) if (a != 0 && a != ONE) rM[a] = min(rM[a], 1);
    for (uint16_t p : P2) for (uint16_t a : S1) { uint16_t m = p ^ a; if (rM[m] > 2) rM[m] = 2; }
    vector<int> best(NV, INF);   // best cost per reduced atom value
    auto add = [&](uint16_t v, int c) { v = reduce(F, v); if (v && c < best[v]) best[v] = c; };
    for (int v = 0; v < NV; v++) { if (inP3[v]) add(v, 1); if (inP4[v]) add(v, 2); }
    for (const SInfo &s : SS) {
        for (int m = 1; m < NV; m++) {
            if (rM[m] >= INF) continue;
            if (m & s.z) continue;
            int c = s.f + rM[m] - 2; if (c < 0) c = 0;
            add(m & s.lo, c);
        }
    }
    vector<pair<uint16_t, int>> atoms;
    for (int v = 1; v < NV; v++) if (best[v] < INF) atoms.push_back({(uint16_t)v, best[v]});
    // Dijkstra on reduced reps (costs small ints)
    Table *T = new Table;
    T->F = F;
    T->dist.assign(NV, INF);
    T->dist[0] = 0;
    for (int c = 0; c < 40; c++) {
        bool any = false;
        for (int v = 0; v < NV; v++) {
            if (T->dist[v] != c) continue;
            any = true;
            for (auto &a : atoms) {
                uint16_t w = reduce(F, v ^ a.first);
                int nd = c + a.second;
                if (nd < T->dist[w]) T->dist[w] = nd;
            }
        }
        (void)any;
    }
    TAB[W] = T;
    return T;
}
static int distf(const Key &W, uint16_t f) { Table *T = table(W); return T->dist[reduce(T->F, f)]; }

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
static vector<Helper> helpers(const Key &W) {
    Key We = addvec(W, E10);
    vector<uint16_t> S1 = elems(We);
    vector<int> seen(NV, 0);
    vector<Helper> out;
    for (uint16_t a : S1) for (uint16_t b : S1) {
        uint16_t g = reduce(We, a & b);
        if (g && !seen[g]) { seen[g] = 1; out.push_back({g, 1}); }
    }
    if (XHELP) {
        for (uint16_t m : S1) {
            if (!m) continue;
            int t = topbit(m);   // class bit index; class = t+1 (t=0 -> class01)
            for (int j = 2; j <= 9; j++) {
                // M & low(j) with top(M) <= j  (class j = bit j-1)
                if (t > j - 1) continue;
                uint16_t g = reduce(We, m & (uint16_t)((1 << (j - 1)) - 1));
                if (g && !seen[g]) { seen[g] = 2; out.push_back({g, 2}); }
            }
        }
    }
    return out;
}

struct Memo { double c; int kind; uint16_t f; Key Wp; uint16_t g; int gc; int d; };
static unordered_map<Key, Memo, KeyHash> MEMO[8];
static long long NST = 0;

static double C(const Key &W, int h) {
    if (W == W0) return 0.0;
    auto it = MEMO[h].find(W);
    if (it != MEMO[h].end()) return it->second.c;
    NST++;
    Memo best; best.c = 1e18; best.kind = -1;
    for (const Hyp &hp : hyperplanes(W)) {
        double c0 = C(hp.Wp, h);
        if (0.5 * c0 >= best.c) continue;
        int d = distf(hp.Wp, hp.f);
        double c1 = d + c0;
        Memo m; m.kind = 0; m.f = hp.f; m.Wp = hp.Wp; m.d = d; m.g = 0; m.gc = 0;
        if (h > 0) {
            for (const Helper &hl : helpers(hp.Wp)) {
                Key Wg = addvec(hp.Wp, hl.g);
                int dg = distf(Wg, hp.f);
                if (hl.cost + dg >= c1) continue;
                double cg = hl.cost + dg + C(Wg, h - 1);
                if (cg < c1) { c1 = cg; m.kind = 1; m.g = hl.g; m.gc = hl.cost; m.d = dg; }
            }
        }
        double tot = 0.5 * c0 + 0.5 * c1;
        if (tot < best.c) { m.c = tot; best = m; }
    }
    if (h > 0) {
        for (const Helper &hl : helpers(W)) {
            Key Wg = addvec(W, hl.g);
            if (hl.cost >= best.c) continue;
            double cg = hl.cost + C(Wg, h - 1);
            if (cg < best.c) { best.c = cg; best.kind = 2; best.g = hl.g; best.gc = hl.cost; best.Wp = Wg; }
        }
    }
    MEMO[h][W] = best;
    return best.c;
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

static void plan(const Key &W, int h, int depth, double p) {
    if (W == W0) return;
    C(W, h);
    Memo &m = MEMO[h][W];
    string ind(2 * depth, ' ');
    if (m.kind == 2) {
        printf("%sp=%.4f helper %s (cost %d) -> W=%s\n", ind.c_str(), p, show(m.g).c_str(), m.gc, showK(m.Wp).c_str());
        plan(m.Wp, h - 1, depth, p);
        return;
    }
    printf("%sp=%.4f W=%s measure %s ; branch1 ", ind.c_str(), p, showK(W).c_str(), show(m.f).c_str());
    if (m.kind == 0) printf("pay %d\n", m.d);
    else printf("helper %s (cost %d) then pay %d\n", show(m.g).c_str(), m.gc, m.d);
    printf("%s branch0:\n", ind.c_str());
    plan(m.Wp, h, depth + 1, p * 0.5);
    printf("%s branch1:\n", ind.c_str());
    if (m.kind == 0) plan(m.Wp, h, depth + 1, p * 0.5);
    else plan(addvec(m.Wp, m.g), h - 1, depth + 1, p * 0.5);
}

static uint16_t cls(const vector<int> &ks) {
    uint16_t m = 0;
    for (int k : ks) m |= 1 << (k <= 1 ? 0 : k - 1);
    return m;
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
        else if (!strcmp(argv[i], "-code")) {   // 4-wire binary code at op 32355
            flags = {{0, 1, 3, 5, 7, 9}, {3, 4, 7, 8}, {0, 1, 6, 7, 8, 9}, {0, 1, 2}};
        } else if (!strcmp(argv[i], "-W") && i + 1 < argc) {   // k-sets separated by '/', k's by ','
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
        } else if (!strcmp(argv[i], "-ladder")) {
            flags = {{0, 1}, {0, 1, 2}, {0, 1, 2, 3}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5, 6},
                     {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7, 8}};
        }
    }
    init_ssets();
    W0 = rref({ONE, E10});
    vector<uint16_t> gens{ONE, E10};
    for (auto &f : flags) gens.push_back(cls(f));
    Key W = rref(gens);
    printf("span dim %d: %s\n", W.n, showK(W).c_str());
    for (int h = 0; h <= H; h++) {
        double c = C(W, h);
        printf("h=%d  optimum %.6f   states %lld  tables %zu\n", h, c, NST, TAB.size());
        fflush(stdout);
    }
    if (doplan) plan(W, H, 0, 1.0);
    return 0;
}
