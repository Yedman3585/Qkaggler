"""Derive erase_dp6.cpp from erase_dp4.cpp: digit ancillas t_j = not p_j can be computed at any node (cost 1,
kept alive in that subtree, dropped for free).  State (W, A, h).  (scratch, 25.12, fork INVSQRT BLOCK)"""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, 'erase_dp4.cpp')).read()


def rep(old, new, count=1):
    global src
    assert old in src, old[:80]
    src = src.replace(old, new, count)


# SInfo: keep digit mask; cost computed per A
rep("struct SInfo { uint16_t z, lo; int f; vector<int> S; int sigma; };",
    "struct SInfo { uint16_t z, lo; int f; vector<int> S; int sigma; unsigned dm; };")
rep("            SS.push_back({z, lo, f, S, sg});",
    "            unsigned dm = 0; for (int d : S) if (d != 10) dm |= 1u << d;\n"
    "            SS.push_back({z, lo, f, S, sg, dm});")
# keys with A
rep("struct Key {\n    array<uint16_t, NB> b;\n    int n;\n    bool operator==(const Key &o) const { return n == o.n && b == o.b; }\n};",
    "struct Key {\n    array<uint16_t, NB> b;\n    int n;\n    bool operator==(const Key &o) const { return n == o.n && b == o.b; }\n};\n"
    "struct KA { Key k; unsigned A; bool operator==(const KA &o) const { return A == o.A && k == o.k; } };")
rep("struct KeyHash {", "struct KeyHash;\nstruct KeyHash {")
src = src.replace("static unordered_map<Key, Table *, KeyHash> TAB;",
                  "struct KAHash { size_t operator()(const KA &x) const { size_t h = x.A * 2654435761u; "
                  "for (int i = 0; i < x.k.n; i++) h = h * 1000003u ^ x.k.b[i]; return h ^ x.k.n; } };\n"
                  "static unordered_map<KA, Table *, KAHash> TAB;")
rep("static Table *table(const Key &W) {\n    auto it = TAB.find(W);",
    "static Table *table(const Key &W, unsigned A) {\n    auto it = TAB.find(KA{W, A});")
rep("            int c = s.f + rM[m] - 2; if (c < 0) c = 0;\n            add(m & s.lo, c);",
    "            int c = s.f - __builtin_popcount(s.dm & A) + rM[m] - 2; if (c < 0) c = 0;\n            add(m & s.lo, c);")
rep("    TAB[W] = T;\n    return T;", "    TAB[KA{W, A}] = T;\n    return T;")
# helpers with ancilla helpers
rep("static vector<Helper> helpers(const Key &W) {", "static vector<Helper> helpers(const Key &W, unsigned A) {")
rep("    if (XHELP) {",
    "    for (const SInfo &s : SS) {\n"
    "        if (s.S.size() != 1 || !(A >> s.S[0] & 1)) continue;\n"
    "        for (uint16_t m : S1) {\n"
    "            if (!m || (m & s.z)) continue;\n"
    "            uint16_t g = reduce(We, m & s.lo);\n"
    "            if (g && !seen[g]) { seen[g] = 3; out.push_back({g, 1}); }\n"
    "        }\n"
    "    }\n"
    "    if (XHELP) {")
# solver keyed by (W, A)
rep("static unordered_map<Key, Sol *, KeyHash> MEMO[8];", "static unordered_map<KA, Sol *, KAHash> MEMO[8];\nstatic int MAXA = 2;\nstatic unsigned ADIG = 0x3FC;  // digits allowed for ancillas (2..9)")
rep("static Sol *solve(const Key &W, int h) {\n    auto it = MEMO[h].find(W);",
    "static Sol *solve(const Key &W, unsigned A, int h) {\n    auto it = MEMO[h].find(KA{W, A});")
rep("    Table *T = table(W);\n    unsigned Q = 1u << (NB - T->F.n);\n    Sol *S = new Sol;",
    "    Table *T = table(W, A);\n    unsigned Q = 1u << (NB - T->F.n);\n    Sol *S = new Sol;")
rep("        MEMO[h][W] = S;\n        return S;\n    }\n    vector<unsigned> idx(NV);",
    "        MEMO[h][KA{W, A}] = S;\n        return S;\n    }\n    vector<unsigned> idx(NV);")
rep("        Sol *Sp = solve(hyps[hi].Wp, h);", "        Sol *Sp = solve(hyps[hi].Wp, A, h);")
rep("        vector<Helper> hl = helpers(W);\n        for (size_t gi = 0; gi < hl.size(); gi++) {\n            Key Wg = addvec(W, hl[gi].g);\n            Sol *Sg = solve(Wg, h - 1);",
    "        vector<Helper> hl = helpers(W, A);\n        for (size_t gi = 0; gi < hl.size(); gi++) {\n            Key Wg = addvec(W, hl[gi].g);\n            Sol *Sg = solve(Wg, A, h - 1);")
# add-ancilla move (mkind 2, mhyp = digit)
rep("    for (unsigned d = 0; d < Q; d++) {\n        float b = 1e9f; unsigned be = 0;",
    "    if (__builtin_popcount(A) < MAXA) {\n"
    "        for (int j = 2; j <= 9; j++) {\n"
    "            if ((A >> j & 1) || !(ADIG >> j & 1)) continue;\n"
    "            Sol *Sa = solve(W, A | (1u << j), h);\n"
    "            for (unsigned r = 0; r < Q; r++) {\n"
    "                uint16_t u = qrep(T, r);\n"
    "                float val = 1.0f + getD(Sa, u);\n"
    "                if (val < S->M[r] - 1e-7f) { S->M[r] = val; S->mkind[r] = 2; S->mhyp[r] = j; S->mrep[r] = u; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (unsigned d = 0; d < Q; d++) {\n        float b = 1e9f; unsigned be = 0;")
rep("        S->D[d] = b; S->pe[d] = qrep(T, be);\n    }\n    MEMO[h][W] = S;",
    "        S->D[d] = b; S->pe[d] = qrep(T, be);\n    }\n    MEMO[h][KA{W, A}] = S;")
# plan
rep("static void plan(const Key &W, int h, uint16_t d, int depth, double p) {\n    Sol *S = solve(W, h);\n    Table *T = table(W);",
    "static void plan(const Key &W, unsigned A, int h, uint16_t d, int depth, double p) {\n    Sol *S = solve(W, A, h);\n    Table *T = table(W, A);")
rep('    printf("%sp=%.4f W=%s debt %s cost %.4f", ind.c_str(), p, showK(W).c_str(),',
    '    printf("%sp=%.4f W=%s A=%x debt %s cost %.4f", ind.c_str(), p, showK(W).c_str(), A,')
rep("        plan(hp.Wp, h, u, depth + 1, p * 0.5);\n        plan(hp.Wp, h, u ^ hp.f, depth + 1, p * 0.5);",
    "        plan(hp.Wp, A, h, u, depth + 1, p * 0.5);\n        plan(hp.Wp, A, h, u ^ hp.f, depth + 1, p * 0.5);")
rep("    } else {\n        vector<Helper> hl = helpers(W);",
    "    } else if (k == 2) {\n"
    "        int j = S->mhyp[ri];\n"
    '        printf("%s  ancilla t%d (cost 1)\\n", ind.c_str(), j);\n'
    "        plan(W, A | (1u << j), h, rest, depth, p);\n"
    "    } else {\n        vector<Helper> hl = helpers(W, A);")
rep("        plan(addvec(W, g.g), h - 1, rest, depth, p);", "        plan(addvec(W, g.g), A, h - 1, rest, depth, p);")
rep("        Sol *S = solve(W, h);", "        Sol *S = solve(W, 0, h);")
rep("    if (doplan) plan(W, H, 0, 0, 1.0);", "    if (doplan) plan(W, 0, H, 0, 0, 1.0);")
rep("""        else if (!strcmp(argv[i], "-plan")) doplan = true;""",
    """        else if (!strcmp(argv[i], "-plan")) doplan = true;
        else if (!strcmp(argv[i], "-maxa") && i + 1 < argc) MAXA = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-adig") && i + 1 < argc) ADIG = strtoul(argv[++i], 0, 16);""")
# distf callers
src = src.replace("int d = distf(hp.Wp, hp.f);", "int d = distf(table(hp.Wp, A), hp.f);")
open(os.path.join(here, 'erase_dp6.cpp'), 'w').write(src)
print('ok')
