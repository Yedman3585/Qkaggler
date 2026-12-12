// qflip.cpp -- flip-graph search for quadratic (AND-count) formulas over GF(2).
//
// A Toffoli computes the AND of two linear forms l(z), m(z) of all input bits z.  Modulo linear terms (free CNOTs),
// l(z) m(z) is the alternating form l^m = l m^T + m l^T, which depends only on the plane span{l, m}.  A formula for a
// quadratic map with outputs w is a decomposition  A = sum_t (l_t ^ m_t) (x) c_t  of its alternating tensor
// A[i][j] = mask of outputs containing z_i z_j (i != j).  Bilinear formulas are the special case l = (a,0), m = (0,b).
//
// usage: qflip TARGET START OUTPREFIX SEED SECONDS [L=20000] [K=4] [KF=300] [STOP=0]
//   TARGET  "nin nout" then nin*nin integers A[i][j] (output masks; symmetric, zero diagonal).
//   START   lines "l m c" (decimal; l, m < 2^nin, c < 2^nout), an exact decomposition of TARGET.
//   Search: random walk with flips and reductions; after L flips without a new best, a kick (K plus transitions and
//   KF flips without reductions) from the current best-rank scheme.  New best ranks are verified and written.
// Moves (terms (P, c), P = plane with nonzero vectors {l, m, l^m}):
//   c-flip   c_r = c_s:            (l_r,m_r),(l_s,m_s) -> (l_r^l_s, m_r),(l_s, m_r^m_s)        (any bases of the planes)
//   p-flip   p in P_r and in P_s:  (p^a) c_r + (p^b) c_s -> (p^(a+b)) c_r + (p^b)(c_r+c_s)
//   reduce   terms with the same c whose alternating sum has rank 2k < 2|G| become k terms;
//            terms sharing p whose vectors a_t (mod p) or outputs c_t are dependent lose one term
//   plus     (l,m,c),(l',m',c') -> (l^l',m,c),(l',m^m',c),(l',m',c^c')                          (rank + 1)
#include <bits/stdc++.h>
using namespace std;
typedef uint64_t u64;
typedef uint32_t u32;

static int NIN, NOUT;
static vector<u32> TA;                       // TA[i*NIN+j]

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL) {
        if (!s) s = 1;
        for (int i = 0; i < 16; i++) next();
    }
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u32 below(u32 n) { return (u32)(((next() >> 32) * (u64)n) >> 32); }
};

struct Term { u64 l, m; u32 c; };

static bool degenerate(const Term& t) { return !t.l || !t.m || t.l == t.m || !t.c; }

static bool verify(const vector<Term>& ts) {
    vector<u32> acc(NIN * NIN, 0);
    for (auto& t : ts) {
        if (degenerate(t)) return false;
        for (int i = 0; i < NIN; i++)
            for (int j = i + 1; j < NIN; j++)
                if (((t.l >> i) & (t.m >> j) & 1) ^ ((t.m >> i) & (t.l >> j) & 1)) acc[i * NIN + j] ^= t.c;
    }
    for (int i = 0; i < NIN; i++)
        for (int j = i + 1; j < NIN; j++)
            if (acc[i * NIN + j] != TA[i * NIN + j]) return false;
    return true;
}

static inline int lead(u64 x) { return 63 - __builtin_clzll(x); }

// rank of an alternating form given by rows (bit j of rows[i] = B[i][j]) on n coordinates
static int altRank(vector<u64> rows) {
    int rk = 0, n = (int)rows.size();
    for (int bit = 63; bit >= 0; bit--) {
        int piv = -1;
        for (int k = rk; k < n; k++)
            if (rows[k] >> bit & 1) { piv = k; break; }
        if (piv < 0) continue;
        swap(rows[rk], rows[piv]);
        for (int k = 0; k < n; k++)
            if (k != rk && (rows[k] >> bit & 1)) rows[k] ^= rows[rk];
        rk++;
    }
    return rk;
}

struct State {
    vector<Term> T;

    // plane basis helpers: the three nonzero vectors of P_t
    static inline void vecs(const Term& t, u64 v[3]) { v[0] = t.l; v[1] = t.m; v[2] = t.l ^ t.m; }
    static inline bool inPlane(const Term& t, u64 p) { return p == t.l || p == t.m || p == (t.l ^ t.m); }
    static inline bool samePlane(const Term& a, const Term& b) { return inPlane(b, a.l) && inPlane(b, a.m); }

    void drop(int t) { T[t] = T.back(); T.pop_back(); }

    // Group of terms with output c: if B = sum_t l_t ^ m_t has rank 2k < 2|G|, replace the group by k terms.
    // B is written in coordinates of a basis of span{l_t, m_t} and split greedily: for G[i][j] = 1 with a = column j,
    // b = column i, G - (a b^T + b a^T) has rows/columns i, j zero and rank two less.
    bool reduceC(u32 c) {
        int Gi[64], n = 0;
        for (int t = 0; t < (int)T.size() && n < 64; t++)
            if (T[t].c == c) Gi[n++] = t;
        if (n < 2) return false;
        vector<u64> basis;                                   // reduced echelon basis of span{l_t, m_t}
        auto addv = [&](u64 x) {
            for (u64 b : basis)
                if (x >> lead(b) & 1) x ^= b;
            if (x) {
                basis.push_back(x);
                sort(basis.begin(), basis.end(), greater<u64>());
            }
        };
        for (int k = 0; k < n; k++) { addv(T[Gi[k]].l); addv(T[Gi[k]].m); }
        int d = (int)basis.size();
        for (int i = 0; i < d; i++)
            for (int k = 0; k < d; k++)
                if (k != i && (basis[k] >> lead(basis[i]) & 1)) basis[k] ^= basis[i];
        auto coord = [&](u64 x) {
            u64 r = 0;
            for (int i = 0; i < d; i++)
                if (x >> lead(basis[i]) & 1) r |= 1ULL << i;
            return r;
        };
        auto expand = [&](u64 w) {
            u64 r = 0;
            for (int i = 0; i < d; i++)
                if (w >> i & 1) r ^= basis[i];
            return r;
        };
        vector<u64> G(d, 0);
        for (int k = 0; k < n; k++) {
            u64 a = coord(T[Gi[k]].l), b = coord(T[Gi[k]].m);
            for (int i = 0; i < d; i++) {
                if (a >> i & 1) G[i] ^= b;
                if (b >> i & 1) G[i] ^= a;
            }
        }
        if (altRank(G) >= 2 * n) return false;
        vector<Term> nt;
        for (;;) {
            int i = -1;
            for (int k = 0; k < d; k++)
                if (G[k]) { i = k; break; }
            if (i < 0) break;
            int j = lead(G[i]);
            u64 a = G[j], b = G[i];                          // columns j and i (G is symmetric)
            nt.push_back({expand(a), expand(b), c});
            for (int r = 0; r < d; r++) {
                u64 x = 0;
                if (a >> r & 1) x ^= b;
                if (b >> r & 1) x ^= a;
                G[r] ^= x;
            }
        }
        sort(Gi, Gi + n, greater<int>());
        for (int k = 0; k < n; k++) drop(Gi[k]);
        for (auto& t : nt) T.push_back(t);
        return true;
    }

    // Group of terms whose plane contains p: terms (p ^ a_t) c_t.  Dependent a_t (mod p) or dependent c_t: one less.
    bool reduceP(u64 p) {
        int G[64], n = 0;
        u64 A[64];
        for (int t = 0; t < (int)T.size() && n < 64; t++)
            if (inPlane(T[t], p)) {
                G[n] = t;
                A[n] = (T[t].l != p) ? T[t].l : T[t].m;
                n++;
            }
        if (n < 2) return false;
        // dependency among a_t modulo p
        {
            vector<u64> bv; vector<u64> bc;
            bv.push_back(p); bc.push_back(0);
            for (int k = 0; k < n; k++) {
                u64 y = A[k], cm = 1ULL << k;
                for (int q = 0; q < (int)bv.size(); q++)
                    if (y >> lead(bv[q]) & 1) { y ^= bv[q]; cm ^= bc[q]; }
                if (!y) {                                         // a_k = sum_{q in cm \ k} a_q (+ p)
                    u32 ck = T[G[k]].c;
                    for (int q = 0; q < k; q++)
                        if (cm >> q & 1) T[G[q]].c ^= ck;
                    vector<int> del{G[k]};
                    for (int q = 0; q < k; q++)
                        if ((cm >> q & 1) && !T[G[q]].c) del.push_back(G[q]);
                    sort(del.begin(), del.end(), greater<int>());
                    for (int t : del) drop(t);
                    return true;
                }
                int pos = (int)bv.size();
                bv.push_back(y); bc.push_back(cm);
                while (pos > 0 && bv[pos - 1] < bv[pos]) { swap(bv[pos - 1], bv[pos]); swap(bc[pos - 1], bc[pos]); pos--; }
            }
        }
        // dependency among c_t
        {
            vector<u64> bv, bc;
            for (int k = 0; k < n; k++) {
                u64 y = T[G[k]].c, cm = 1ULL << k;
                for (int q = 0; q < (int)bv.size(); q++)
                    if (y >> lead(bv[q]) & 1) { y ^= bv[q]; cm ^= bc[q]; }
                if (!y) {                                         // c_k = sum_{q in cm \ k} c_q
                    vector<int> del{G[k]};
                    for (int q = 0; q < k; q++)
                        if (cm >> q & 1) {
                            u64 na = A[q] ^ A[k];
                            if (na == 0 || na == p) del.push_back(G[q]);
                            else { T[G[q]].l = p; T[G[q]].m = na; }
                        }
                    sort(del.begin(), del.end(), greater<int>());
                    for (int t : del) drop(t);
                    return true;
                }
                int pos = (int)bv.size();
                bv.push_back(y); bc.push_back(cm);
                while (pos > 0 && bv[pos - 1] < bv[pos]) { swap(bv[pos - 1], bv[pos]); swap(bc[pos - 1], bc[pos]); pos--; }
            }
        }
        return false;
    }

    bool reduceTerm(int t) {
        if (t >= (int)T.size()) return false;
        if (degenerate(T[t])) { drop(t); return true; }
        Term x = T[t];
        if (reduceC(x.c)) return true;
        u64 v[3];
        vecs(x, v);
        for (int k = 0; k < 3; k++)
            if (reduceP(v[k])) return true;
        return false;
    }
    void normalize() {
        for (;;) {
            bool ch = false;
            for (int t = 0; t < (int)T.size() && !ch; t++)
                if (degenerate(T[t])) { drop(t); ch = true; }
            for (int t = 0; t < (int)T.size() && !ch; t++) ch = reduceTerm(t);
            if (!ch) return;
        }
    }
    static inline void randBasis(const Term& t, Rng& g, u64& a, u64& b) {
        u64 v[3];
        vecs(t, v);
        int i = g.below(3), j = (i + 1 + g.below(2)) % 3;
        a = v[i];
        b = v[j];
    }
    // one random flip without reductions; returns the indices touched (or false if none found)
    bool flipRaw(Rng& g, int& r_out, int& s_out) {
        int R = (int)T.size();
        for (int tries = 0; tries < 64; tries++) {
            int r = g.below(R);
            int key = g.below(4);                                 // 0: output c, 1..3: a plane vector
            u64 v[3];
            vecs(T[r], v);
            int cand[256], nc = 0;
            if (key == 0) {
                for (int s = 0; s < R && nc < 256; s++)
                    if (s != r && T[s].c == T[r].c) cand[nc++] = s;
            } else {
                u64 p = v[key - 1];
                for (int s = 0; s < R && nc < 256; s++)
                    if (s != r && inPlane(T[s], p)) cand[nc++] = s;
            }
            if (!nc) continue;
            int s = cand[g.below(nc)];
            if (key == 0) {
                u64 lr, mr, ls, ms;
                randBasis(T[r], g, lr, mr);
                randBasis(T[s], g, ls, ms);
                T[r].l = lr ^ ls; T[r].m = mr;
                T[s].l = ls; T[s].m = mr ^ ms;
            } else {
                u64 p = v[key - 1];
                u64 a = (T[r].l != p) ? T[r].l : T[r].m;
                if (g.next() & 1) a ^= p;
                u64 b = (T[s].l != p) ? T[s].l : T[s].m;
                if (g.next() & 1) b ^= p;
                T[r].l = p; T[r].m = a ^ b;
                T[s].l = p; T[s].m = b;
                T[s].c ^= T[r].c;
            }
            r_out = r;
            s_out = s;
            return true;
        }
        return false;
    }
    bool flip(Rng& g) {
        int r, s;
        if (!flipRaw(g, r, s)) return false;
        if (degenerate(T[r]) || degenerate(T[s])) { normalize(); return true; }
        if (reduceTerm(max(r, s)) || reduceTerm(min(r, s))) normalize();
        return true;
    }
    bool plusRaw(Rng& g) {
        int R = (int)T.size();
        for (int tries = 0; tries < 100; tries++) {
            int r = g.below(R), s = g.below(R);
            if (r == s || T[r].c == T[s].c) continue;
            u64 l, m, l2, m2;
            randBasis(T[r], g, l, m);
            randBasis(T[s], g, l2, m2);
            if (l == l2 || m == m2) continue;
            u32 c = T[r].c, c2 = T[s].c;
            T[r] = {l ^ l2, m, c};
            T[s] = {l2, m2, c ^ c2};
            T.push_back({l2, m ^ m2, c});
            return true;
        }
        return false;
    }
    u64 hash() const {
        u64 h = 0;
        for (auto& t : T) {
            u64 v[3];
            vecs(t, v);
            sort(v, v + 3);
            u64 x = (v[0] * 0x9E3779B97F4A7C15ULL) ^ (v[1] * 0xC2B2AE3D27D4EB4FULL) ^ ((u64)t.c * 0x165667B19E3779F9ULL);
            x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 29;
            h += x;
        }
        return h;
    }
};

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: qflip TARGET START OUTPREFIX SEED SECONDS [L=20000] [K=4] [KF=300] [STOP=0]\n");
        return 2;
    }
    FILE* f = fopen(argv[1], "r");
    if (!f || fscanf(f, "%d %d", &NIN, &NOUT) != 2 || NIN > 64 || NOUT > 32) { fprintf(stderr, "bad target\n"); return 2; }
    TA.assign(NIN * NIN, 0);
    for (int k = 0; k < NIN * NIN; k++) {
        unsigned long v;
        if (fscanf(f, "%lu", &v) != 1) { fprintf(stderr, "short target\n"); return 2; }
        TA[k] = (u32)v;
    }
    fclose(f);
    State S;
    f = fopen(argv[2], "r");
    if (!f) { fprintf(stderr, "cannot open start\n"); return 2; }
    unsigned long long a, b, c;
    while (fscanf(f, "%llu %llu %llu", &a, &b, &c) == 3) S.T.push_back({(u64)a, (u64)b, (u32)c});
    fclose(f);
    if (!verify(S.T)) { fprintf(stderr, "START does not decompose TARGET\n"); return 2; }
    string out = argv[3];
    u64 seed = strtoull(argv[4], 0, 10);
    double secs = atof(argv[5]);
    long long L = argc > 6 ? atoll(argv[6]) : 20000;
    int K = argc > 7 ? atoi(argv[7]) : 4;
    long long KF = argc > 8 ? atoll(argv[8]) : 300;
    int stop = argc > 9 ? atoi(argv[9]) : 0;
    bool check = getenv("FLIP_CHECK") != nullptr;
    double reportEvery = getenv("FLIP_REPORT") ? atof(getenv("FLIP_REPORT")) : 300.0;
    Rng g(seed);
    size_t r0 = S.T.size();
    S.normalize();
    if (!verify(S.T)) { fprintf(stderr, "BUG: normalized start is wrong\n"); return 3; }
    vector<Term> bestT = S.T;
    int best = (int)S.T.size();
    printf("target %d inputs -> %d outputs, start rank %zu, after reductions %d; L %lld K %d KF %lld seed %llu\n", NIN,
           NOUT, r0, best, L, K, KF, (unsigned long long)seed);
    fflush(stdout);
    auto save = [&](const vector<Term>& ts) {
        FILE* o = fopen((out + "_r" + to_string(ts.size()) + ".txt").c_str(), "w");
        for (auto& t : ts) fprintf(o, "%llu %llu %u\n", (unsigned long long)t.l, (unsigned long long)t.m, t.c);
        fclose(o);
    };
    if (best < (int)r0) save(bestT);
    long long flips = 0, kicks = 0, since = 0, arrivals = 0;
    unordered_set<u64> seen;
    auto t0 = chrono::steady_clock::now();
    double el = 0, lastReport = 0;
    int prevR = best;
    auto kick = [&]() {
        if ((int)S.T.size() != best) S.T = bestT;
        for (int k = 0; k < K; k++) S.plusRaw(g);
        int r, s;
        for (long long k = 0; k < KF; k++)
            if (!S.flipRaw(g, r, s)) break;
        S.normalize();
        kicks++;
        since = 0;
    };
    for (long long it = 0;; it++) {
        if ((it & 1023) == 0) {
            el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (el > secs) break;
            if (el - lastReport >= reportEvery) {
                lastReport = el;
                printf("[%6.0fs] best %d cur %zu flips %lld kicks %lld | arrivals at best %lld, distinct %zu\n", el, best,
                       S.T.size(), flips, kicks, arrivals, seen.size());
                fflush(stdout);
            }
        }
        if (!S.flip(g)) { kick(); prevR = (int)S.T.size(); continue; }
        flips++;
        if (check && flips % 1000 == 0 && !verify(S.T)) { fprintf(stderr, "BUG after flip %lld\n", flips); return 3; }
        int R = (int)S.T.size();
        if (R < best) {
            if (!verify(S.T)) { fprintf(stderr, "BUG: rank-%d scheme wrong\n", R); return 3; }
            best = R;
            bestT = S.T;
            save(bestT);
            seen.clear();
            el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            printf("[%6.0fs] new best rank %d (flips %lld, kicks %lld)\n", el, best, flips, kicks);
            fflush(stdout);
            since = 0;
            prevR = R;
            if (best <= stop) break;
            continue;
        }
        if (R == best && prevR != best) {
            arrivals++;
            if (seen.size() < 20000000) seen.insert(S.hash());
            bestT = S.T;                      // continue kicks from a fresh best-rank scheme
        }
        prevR = R;
        if (++since >= L) kick();
    }
    printf("done: best rank %d (verified %s), flips %lld, kicks %lld, arrivals %lld, distinct %zu, %.0f s\n", best,
           verify(bestT) ? "yes" : "NO", flips, kicks, arrivals, seen.size(), el);
    return 0;
}
