// dqi_euclid: re-draw dqisim's built-in shots (same Rng/draw as tools/dqisim.cpp) and profile the classical
// extended Euclid on (x^n, S(x)) for each shot: quotient degrees until deg(remainder) < n/2.
//
//   g++ -O2 -std=c++17 -o dqi_euclid dqi_euclid.cpp
//   dqi_euclid tables.bin SEED FIRST COUNT [--stress] [--idx file]   (indices from --idx, else FIRST..FIRST+COUNT-1)
// Output per shot: index k steps maxq nabnormal qdegs...  (qdegs only when maxq > 1)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
using namespace std;
typedef uint64_t u64;

struct Tables { int m, n, degree, kmax; vector<double> wp; vector<int> antilog, logt; };
static Tables load_tables(const char* path) {
    Tables t;
    FILE* g = fopen(path, "rb");
    if (!g) { perror(path); exit(2); }
    int hdr[4];
    if (fread(hdr, 4, 4, g) != 4) exit(2);
    t.m = hdr[0]; t.n = hdr[1]; t.degree = hdr[2]; t.kmax = hdr[3];
    t.wp.resize(t.kmax + 1);
    if (fread(t.wp.data(), 8, t.kmax + 1, g) != (size_t)t.kmax + 1) exit(2);
    int order = (1 << t.degree) - 1;
    t.antilog.resize(order); t.logt.resize(order + 1);
    if (fread(t.antilog.data(), 4, order, g) != (size_t)order || fread(t.logt.data(), 4, order + 1, g) != (size_t)order + 1) exit(2);
    fclose(g);
    return t;
}
struct Shot { vector<uint16_t> syn, mbuc; uint8_t phase; uint8_t k; vector<int> pos, val; };
struct Rng {  // xoshiro256**, identical to dqisim
    u64 s[4];
    explicit Rng(u64 seed) { for (auto& x : s) { seed += 0x9E3779B97F4A7C15ull; u64 z = seed; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; x = z ^ (z >> 31); } }
    static u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    u64 next() { u64 r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (u64)n) >> 32); }
};
static void draw(const Tables& t, Rng& r, bool stress, Shot& s) {
    int order = (1 << t.degree) - 1;
    int k;
    if (stress) k = (int)r.below(t.kmax + 1);
    else {
        double u = r.uni(), acc = 0; k = t.kmax;
        for (int i = 0; i <= t.kmax; i++) { acc += t.wp[i]; if (u < acc) { k = i; break; } }
    }
    s.k = (uint8_t)k;
    s.mbuc.resize(t.m);
    for (auto& x : s.mbuc) x = (uint16_t)r.below(order + 1);
    s.syn.assign(t.n, 0);
    int pos[64], val[64];
    for (int i = 0; i < k; i++) {
        for (;;) { int p = (int)r.below(t.m); bool dup = false; for (int j = 0; j < i; j++) dup |= pos[j] == p; if (!dup) { pos[i] = p; break; } }
        val[i] = 1 + (int)r.below(order);
    }
    s.pos.assign(pos, pos + k); s.val.assign(val, val + k);
    int par = 0;
    for (int i = 0; i < k; i++) {
        par ^= __builtin_popcount(val[i] & s.mbuc[pos[i]]) & 1;
        for (int row = 1; row <= t.n; row++)
            s.syn[row - 1] ^= (uint16_t)t.antilog[(t.logt[val[i]] + (long)row * pos[i]) % order];
    }
    s.phase = (uint8_t)par;
}

static const Tables* T;
static int ORD;
static inline int gmul(int a, int b) { if (!a || !b) return 0; return T->antilog[(T->logt[a] + T->logt[b]) % ORD]; }
static inline int ginv(int a) { return T->antilog[(ORD - T->logt[a]) % ORD]; }
static int deg(const vector<int>& p) { int d = (int)p.size() - 1; while (d >= 0 && !p[d]) d--; return d; }

// Euclid on (a = x^n, b = S(x)); stop when deg(r) < n/2.  Returns quotient degrees.
static vector<int> euclid(const vector<uint16_t>& syn, int n) {
    vector<int> a(n + 1, 0), b(n, 0);
    a[n] = 1;
    for (int i = 0; i < n; i++) b[i] = syn[i];
    vector<int> qd;
    int half = n / 2;
    while (true) {
        int db = deg(b);
        if (db < half) break;
        // divide a by b
        int da = deg(a);
        int lead_inv = ginv(b[db]);
        int q_deg = da - db;
        qd.push_back(q_deg);
        while ((da = deg(a)) >= db) {
            int c = gmul(a[da], lead_inv);
            int sh = da - db;
            for (int i = 0; i <= db; i++) a[i + sh] ^= gmul(c, b[i]);
        }
        swap(a, b);
    }
    return qd;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: dqi_euclid tables.bin SEED FIRST COUNT [--stress] [--idx file]\n"); return 2; }
    Tables t = load_tables(argv[1]);
    T = &t; ORD = (1 << t.degree) - 1;
    u64 seed = strtoull(argv[2], nullptr, 10), first = strtoull(argv[3], nullptr, 10), count = strtoull(argv[4], nullptr, 10);
    bool stress = false; const char* idxf = nullptr;
    for (int i = 5; i < argc; i++) { if (!strcmp(argv[i], "--stress")) stress = true; else if (!strcmp(argv[i], "--idx")) idxf = argv[++i]; }
    vector<u64> want;
    if (idxf) { FILE* g = fopen(idxf, "r"); u64 x; int k; while (fscanf(g, "%llu %d", (unsigned long long*)&x, &k) == 2) want.push_back(x); fclose(g); }
    else for (u64 i = first; i < first + count; i++) want.push_back(i);
    const u64 per = 1024;
    map<u64, vector<u64>> byblk;
    for (u64 i : want) byblk[i / per].push_back(i % per);
    map<int, map<int, u64>> hist;  // k -> maxq -> count
    for (auto& [blk, offs] : byblk) {
        Rng r(seed * 1000003ull + blk);
        u64 maxoff = 0; for (u64 o : offs) maxoff = max(maxoff, o);
        vector<char> need(maxoff + 1, 0); for (u64 o : offs) need[o] = 1;
        Shot s;
        for (u64 o = 0; o <= maxoff; o++) {
            draw(t, r, stress, s);
            if (!need[o]) continue;
            vector<int> qd = euclid(s.syn, t.n);
            int maxq = 0, nab = 0; for (int d : qd) { maxq = max(maxq, d); nab += d > 1; }
            hist[s.k][maxq]++;
            if (idxf || maxq > 2) {
                printf("%llu k%d steps %zu maxq %d abnormal %d", (unsigned long long)(blk * per + o), s.k, qd.size(), maxq, nab);
                if (maxq > 1) { printf(" q:"); for (int d : qd) printf(" %d", d); }
                if (idxf) {
                    vector<pair<int,int>> pv; for (int i = 0; i < s.k; i++) pv.push_back({s.pos[i], s.val[i]});
                    sort(pv.begin(), pv.end());
                    printf("\n   pos/val:"); for (auto& [p_, v_] : pv) printf(" %d/%d", p_, v_);
                }
                printf("\n");
            }
        }
    }
    fprintf(stderr, "histogram k: maxq -> count\n");
    u64 tot = 0, q2 = 0, q3 = 0;
    for (auto& [k, m] : hist) {
        fprintf(stderr, " k%d:", k);
        for (auto& [q, c] : m) { fprintf(stderr, " %d:%llu", q, (unsigned long long)c); tot += c; if (q == 2) q2 += c; if (q >= 3) q3 += c; }
        fprintf(stderr, "\n");
    }
    fprintf(stderr, "total %llu  maxq=2: %llu  maxq>=3: %llu\n", (unsigned long long)tot, (unsigned long long)q2, (unsigned long long)q3);
    return 0;
}
