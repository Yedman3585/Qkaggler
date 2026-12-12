// flip.cpp -- flip-graph search for low-rank decompositions of a 3-tensor over GF(2).
//
// usage: flip TENSOR START OUTPREFIX SEED SECONDS [L=1000000] [PLUSMAX=2] [STOP=0]
//   TENSOR    "n1 n2 n3" then n1*n2 integers: T[i][j] = mask (n3 bits) of the image of e_i (x) e_j.
//   START     lines "a b c" (decimal masks), an exact decomposition of TENSOR.
//   OUTPREFIX every new best rank r is verified against TENSOR and written to OUTPREFIX_r<r>.txt.
//   L         flips without a new best before a plus transition or a restart from the pool of best-rank schemes.
//   PLUSMAX   plus transitions may lift the rank up to best + PLUSMAX.
//   STOP      exit once the best rank is <= STOP.
//   FLIP_CHECK=1 in the environment re-verifies the whole scheme every 1000 flips (tests).
// Moves (Kauers & Moosbauer, "Flip graphs for matrix multiplication", 2022; Arai, Ichikawa & Hukushima, "Adaptive
// flip graph algorithm for matrix multiplication", 2024):
//   flip     two terms with the same factor x in one mode: (x,y,z),(x,y',z') -> (x,y+y',z),(x,y',z+z')
//   reduce   terms with the same factor x whose factors y_k in a second mode are linearly dependent,
//            y_0 = sum_{k in S} y_k: drop term 0 and add z_0 to z_k for k in S (rank - 1, more if some z_k vanish)
//   plus     (x,y,z),(x',y',z') -> (x+x',y,z),(x',y+y',z),(x',y',z+z')   (rank + 1; leaves a stuck component)
#include <bits/stdc++.h>
using namespace std;
typedef uint32_t u32;
typedef uint64_t u64;

static int N1, N2, N3;
static vector<u32> TEN;

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL) {
        if (!s) s = 1;
        for (int i = 0; i < 16; i++) next();
    }
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u32 below(u32 n) { return (u32)(((next() >> 32) * (u64)n) >> 32); }
};

typedef array<u32, 3> Term;

static bool verify(const vector<Term>& t) {
    vector<u32> acc(N1 * N2, 0);
    for (auto& x : t) {
        if (!x[0] || !x[1] || !x[2]) return false;
        for (int i = 0; i < N1; i++)
            if (x[0] >> i & 1)
                for (int j = 0; j < N2; j++)
                    if (x[1] >> j & 1) acc[i * N2 + j] ^= x[2];
    }
    return acc == TEN;
}

#ifndef RMAX
#define RMAX 200
#endif

struct State {
    int R = 0;
    u32 f[RMAX][3];
    vector<array<int, 3>> pairs;      // flippable pairs (r, s, mode), r < s, f[r][mode] == f[s][mode]
    int pos[3][RMAX][RMAX];           // index of (r, s, mode) in pairs, -1 if absent (symmetric in r, s)

    State() { pairs.reserve(1 << 14); }
    void addPair(int r, int s, int m) {
        if (r > s) swap(r, s);
        pos[m][r][s] = pos[m][s][r] = (int)pairs.size();
        pairs.push_back({r, s, m});
    }
    void delPair(int r, int s, int m) {
        int k = pos[m][r][s];
        pos[m][r][s] = pos[m][s][r] = -1;
        array<int, 3> last = pairs.back();
        pairs.pop_back();
        if (k < (int)pairs.size()) {
            pairs[k] = last;
            pos[last[2]][last[0]][last[1]] = pos[last[2]][last[1]][last[0]] = k;
        }
    }
    void unlink(int t, int m) {
        for (int s = 0; s < R; s++)
            if (s != t && pos[m][t][s] >= 0) delPair(t, s, m);
    }
    void link(int t, int m) {
        u32 v = f[t][m];
        for (int s = 0; s < R; s++)
            if (s != t && f[s][m] == v) addPair(t, s, m);
    }
    void setF(int t, int m, u32 v) { unlink(t, m); f[t][m] = v; link(t, m); }
    void load(const vector<Term>& ts) {
        R = (int)ts.size();
        pairs.clear();
        memset(pos, 0xff, sizeof(pos));
        for (int t = 0; t < R; t++)
            for (int m = 0; m < 3; m++) f[t][m] = ts[t][m];
        for (int t = 0; t < R; t++)
            for (int s = t + 1; s < R; s++)
                for (int m = 0; m < 3; m++)
                    if (f[t][m] == f[s][m]) addPair(t, s, m);
    }
    vector<Term> terms() const {
        vector<Term> v(R);
        for (int t = 0; t < R; t++) v[t] = {f[t][0], f[t][1], f[t][2]};
        return v;
    }
    void delTerm(int t) {                         // the last term moves into slot t
        for (int m = 0; m < 3; m++) unlink(t, m);
        int l = R - 1;
        if (t != l) {
            for (int m = 0; m < 3; m++) unlink(l, m);
            for (int m = 0; m < 3; m++) f[t][m] = f[l][m];
            R--;
            for (int m = 0; m < 3; m++) link(t, m);
        } else {
            R--;
        }
    }
    void addTerm(u32 a, u32 b, u32 c) {
        int t = R++;
        f[t][0] = a; f[t][1] = b; f[t][2] = c;
        for (int m = 0; m < 3; m++) link(t, m);
    }
    // Terms sharing t's mode-m factor: if their factors in one of the other modes are linearly dependent, remove one.
    bool reduceGroup(int t, int m) {
        int G[64], n = 0;
        u32 v = f[t][m];
        for (int s = 0; s < R && n < 64; s++)
            if (f[s][m] == v) G[n++] = s;
        if (n < 2) return false;
        for (int side = 0; side < 2; side++) {
            int my = (m + 1 + side) % 3, mz = (m + 2 - side) % 3;
            u32 bv[33];
            u64 bc[33];
            int nb = 0;
            for (int k = 0; k < n; k++) {
                u32 y = f[G[k]][my];
                u64 cm = 1ull << k;
                for (int q = 0; q < nb; q++)
                    if (y >> (31 - __builtin_clz(bv[q])) & 1) { y ^= bv[q]; cm ^= bc[q]; }
                if (!y) {                         // y_k = sum of y_q over the other bits of cm
                    int t0 = G[k];
                    u32 z0 = f[t0][mz];
                    for (int q = 0; q < k; q++)
                        if (cm >> q & 1) setF(G[q], mz, f[G[q]][mz] ^ z0);
                    delTerm(t0);
                    return true;
                }
                int q = nb++;                     // keep leading bits strictly decreasing
                while (q > 0 && bv[q - 1] < y) { bv[q] = bv[q - 1]; bc[q] = bc[q - 1]; q--; }
                bv[q] = y;
                bc[q] = cm;
            }
        }
        return false;
    }
    void normalize() {
        for (;;) {
            bool ch = false;
            for (int t = 0; t < R && !ch; t++)
                if (!f[t][0] || !f[t][1] || !f[t][2]) { delTerm(t); ch = true; }
            for (int t = 0; t < R && !ch; t++)
                for (int m = 0; m < 3 && !ch; m++) ch = reduceGroup(t, m);
            if (!ch) return;
        }
    }
    void flip(Rng& g) {
        array<int, 3> p = pairs[g.below((u32)pairs.size())];
        int r = p[0], s = p[1], m = p[2];
        if (g.next() & 1) swap(r, s);
        int m1 = m == 2 ? 0 : m + 1, m2 = m == 0 ? 2 : m - 1;
        u32 nr = f[r][m1] ^ f[s][m1], ns = f[s][m2] ^ f[r][m2];
        setF(r, m1, nr);
        setF(s, m2, ns);
        if (reduceGroup(r, m) || reduceGroup(r, m1) || reduceGroup(r, m2) || reduceGroup(s, m1) ||
            reduceGroup(s, m2))
            normalize();
    }
    bool plusRaw(Rng& g) {                       // plus transition without the reductions that follow
        if (R + 1 >= RMAX) return false;
        static const int P6[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        for (int tries = 0; tries < 1000; tries++) {
            int r = g.below(R), s = g.below(R);
            if (r == s || f[r][0] == f[s][0] || f[r][1] == f[s][1] || f[r][2] == f[s][2]) continue;
            const int* P = P6[g.below(6)];
            int p = P[0], q = P[1], o = P[2];
            u32 n[3];
            n[p] = f[s][p];
            n[q] = f[r][q] ^ f[s][q];
            n[o] = f[r][o];
            u32 rp = f[r][p] ^ f[s][p], so = f[s][o] ^ f[r][o];
            setF(r, p, rp);
            setF(s, o, so);
            addTerm(n[0], n[1], n[2]);
            return true;
        }
        return false;
    }
    bool plus(Rng& g) {
        if (!plusRaw(g)) return false;
        normalize();
        return true;
    }
    bool flipRaw(Rng& g) {                       // flip without reductions; refuses flips that create a zero factor
        array<int, 3> p = pairs[g.below((u32)pairs.size())];
        int r = p[0], s = p[1], m = p[2];
        if (g.next() & 1) swap(r, s);
        int m1 = m == 2 ? 0 : m + 1, m2 = m == 0 ? 2 : m - 1;
        u32 nr = f[r][m1] ^ f[s][m1], ns = f[s][m2] ^ f[r][m2];
        if (!nr || !ns) return false;
        setF(r, m1, nr);
        setF(s, m2, ns);
        return true;
    }
    u64 hash() const {                           // order-independent hash of the term multiset
        u64 h = 0;
        for (int t = 0; t < R; t++) {
            u64 x = ((u64)f[t][0] << 32 | f[t][1]) * 0x9E3779B97F4A7C15ULL ^ ((u64)f[t][2] + 0x632BE59BD9B4E019ULL);
            x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 29; x *= 0x94D049BB133111EBULL; x ^= x >> 32;
            h += x;
        }
        return h;
    }
};

static vector<Term> readTerms(const char* path) {
    vector<Term> t;
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    unsigned long a, b, c;
    while (fscanf(f, "%lu %lu %lu", &a, &b, &c) == 3) t.push_back({(u32)a, (u32)b, (u32)c});
    fclose(f);
    return t;
}

static void writeTerms(const string& path, const vector<Term>& t) {
    FILE* f = fopen(path.c_str(), "w");
    for (auto& x : t) fprintf(f, "%u %u %u\n", x[0], x[1], x[2]);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: flip TENSOR START OUTPREFIX SEED SECONDS [L=1000000] [PLUSMAX=2] [STOP=0]\n");
        return 2;
    }
    FILE* f = fopen(argv[1], "r");
    if (!f || fscanf(f, "%d %d %d", &N1, &N2, &N3) != 3 || N1 > 32 || N2 > 32 || N3 > 32) {
        fprintf(stderr, "bad tensor file %s\n", argv[1]);
        return 2;
    }
    TEN.assign(N1 * N2, 0);
    for (int k = 0; k < N1 * N2; k++) {
        unsigned long v;
        if (fscanf(f, "%lu", &v) != 1) { fprintf(stderr, "short tensor file\n"); return 2; }
        TEN[k] = (u32)v;
    }
    fclose(f);
    vector<Term> start = readTerms(argv[2]);
    if ((int)start.size() >= RMAX || !verify(start)) {
        fprintf(stderr, "START does not decompose TENSOR (or has >= %d terms)\n", RMAX);
        return 2;
    }
    string out = argv[3];
    u64 seed = strtoull(argv[4], 0, 10);
    double secs = atof(argv[5]), el = 0;
    long long L = argc > 6 ? atoll(argv[6]) : 1000000;
    int plusmax = argc > 7 ? atoi(argv[7]) : 2;
    int stop = argc > 8 ? atoi(argv[8]) : 0;
    bool check = getenv("FLIP_CHECK") != nullptr;

    Rng g(seed);
    State* S = new State();
    S->load(start);
    S->normalize();
    vector<Term> bestT = S->terms();
    if (!verify(bestT)) { fprintf(stderr, "BUG: normalized start is wrong\n"); return 3; }
    int best = S->R;
    vector<vector<Term>> pool{bestT};
    printf("tensor %dx%dx%d, start rank %zu, after reductions %d; L %lld plusmax %d seed %llu\n", N1, N2, N3,
           start.size(), best, L, plusmax, (unsigned long long)seed);
    if (best < (int)start.size()) writeTerms(out + "_r" + to_string(best) + ".txt", bestT);
    fflush(stdout);
    // kick mode (FLIP_KICK=K > 0): instead of single plus transitions, K plus transitions in a row and FLIP_KFLIPS
    // flips without reductions, then the usual walk (flips + reductions) for L flips; repeated from the current
    // best-rank scheme (or a pool scheme).
    int K = getenv("FLIP_KICK") ? atoi(getenv("FLIP_KICK")) : 0;
    long long KF = getenv("FLIP_KFLIPS") ? atoll(getenv("FLIP_KFLIPS")) : 0;
    double reportEvery = getenv("FLIP_REPORT") ? atof(getenv("FLIP_REPORT")) : 300.0;
    if (K) printf("kick mode: %d plus transitions + %lld raw flips per kick, walk %lld flips\n", K, KF, L);
    long long flips = 0, plusN = 0, restarts = 0, since = 0, kicks = 0, arrivals = 0, isolated = 0;
    long long hist[16] = {0}, land[16] = {0};
    int segMin = 1 << 30;
    unordered_set<u64> seen;
    auto pct = [&](long long* hh) {
        string h;
        long long tot = 0;
        for (int d = 0; d < 16; d++) tot += hh[d];
        for (int d = 0; d < 16; d++)
            if (hh[d]) h += " +" + to_string(d) + ":" + to_string((int)(100.0 * hh[d] / max(1LL, tot) + 0.5)) + "%";
        return h;
    };
    auto status = [&](const char* tag) {
        printf("%s[%6.0fs] best %d cur %d flips %lld (%.2fM/s) plus %lld kicks %lld restarts %lld | arrivals at best %lld,"
               " distinct %zu, isolated %lld | time at rank%s | segment minimum%s\n",
               tag, el, best, S->R, flips, flips / max(el, 1e-9) / 1e6, plusN, kicks, restarts, arrivals, seen.size(),
               isolated, pct(hist).c_str(), pct(land).c_str());
        fflush(stdout);
    };
    auto endSegment = [&]() {
        if (segMin < (1 << 30)) land[min(15, max(0, segMin - best))]++;
        segMin = 1 << 30;
    };
    auto kick = [&]() {
        endSegment();
        if (S->R != best) S->load(pool[g.below((u32)pool.size())]);
        for (int k = 0; k < K; k++)
            if (S->plusRaw(g)) plusN++;
        for (long long k = 0; k < KF && !S->pairs.empty(); k++) S->flipRaw(g);
        S->normalize();
        kicks++;
        since = 0;
    };
    const long long snapEvery = max(1LL, L / 4);
    auto t0 = chrono::steady_clock::now();
    double lastReport = 0;
    int prevR = S->R;
    for (long long it = 0;; it++) {
        if ((it & 4095) == 0) {
            el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (el > secs) break;
            if (el - lastReport >= reportEvery) { lastReport = el; status(""); }
        }
        if (S->pairs.empty()) {
            if (S->R == best && prevR != best) isolated++;
            if (K) kick();
            else if (S->R < best + plusmax && S->plus(g)) plusN++;
            else { endSegment(); S->load(pool[g.below((u32)pool.size())]); restarts++; }
            since = 0;
            prevR = S->R;
            continue;
        }
        S->flip(g);
        flips++;
        hist[min(15, max(0, S->R - best))]++;
        segMin = min(segMin, S->R);
        if (check && flips % 1000 == 0 && !verify(S->terms())) {
            fprintf(stderr, "BUG: scheme wrong after flip %lld\n", flips);
            return 3;
        }
        if (S->R < best) {
            bestT = S->terms();
            if (!verify(bestT)) { fprintf(stderr, "BUG: rank-%d scheme does not decompose the tensor\n", S->R); return 3; }
            best = S->R;
            memset(hist, 0, sizeof(hist));
            memset(land, 0, sizeof(land));
            seen.clear();
            pool.assign(1, bestT);
            since = 0;
            writeTerms(out + "_r" + to_string(best) + ".txt", bestT);
            el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            printf("[%6.0fs] new best rank %d (flips %lld, plus %lld, kicks %lld, restarts %lld)\n", el, best, flips,
                   plusN, kicks, restarts);
            fflush(stdout);
            if (best <= stop) break;
            prevR = S->R;
            continue;
        }
        if (S->R == best && prevR != best) {        // arrived at the best rank from above
            arrivals++;
            if (seen.size() < 20000000 && seen.insert(S->hash()).second) {
                if (pool.size() < 256) pool.push_back(S->terms());
                else pool[g.below(256)] = S->terms();
            }
        }
        prevR = S->R;
        since++;
        if (!K && S->R == best && since % snapEvery == 0) {
            if (pool.size() < 256) pool.push_back(S->terms());
            else pool[g.below(256)] = S->terms();
        }
        if (since >= L) {
            since = 0;
            if (K) kick();
            else if (S->R < best + plusmax && (g.next() & 1) && S->plus(g)) plusN++;
            else { endSegment(); S->load(pool[g.below((u32)pool.size())]); restarts++; }
            prevR = S->R;
        }
    }
    el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    endSegment();
    status("done: ");
    printf("done: best rank %d (verified %s)\n", best, verify(bestT) ? "yes" : "NO");
    return 0;
}
