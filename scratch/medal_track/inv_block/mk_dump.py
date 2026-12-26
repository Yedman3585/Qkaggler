"""Add a machine-readable plan dump (-dump FILE) to erase_dp4.cpp -> erase_dp4d.cpp (scratch, 25.12).
Line format (pre-order):  N depth Wbasis(hex,comma) debt pay MOVE...
  MOVE = L                      leaf (W == W0)
       | M f u                  measure f carrying u: children follow (branch0 debt u, branch1 debt u^f)
       | H g                    helper g (product mod W): one child follows (W+g, debt = rest)
"""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, 'erase_dp4.cpp')).read()


def rep(old, new):
    global src
    assert old in src, old[:60]
    src = src.replace(old, new, 1)


rep("static void plan(const Key &W, int h, uint16_t d, int depth, double p) {",
    "static FILE *DUMP = nullptr;\n"
    "static void dumpnode(const Key &W, int depth, uint16_t d, uint16_t e) {\n"
    "    if (!DUMP) return;\n"
    "    fprintf(DUMP, \"N %d \", depth);\n"
    "    for (int i = 0; i < W.n; i++) fprintf(DUMP, \"%s%x\", i ? \",\" : \"\", W.b[i]);\n"
    "    fprintf(DUMP, \" %x %x \", d, e);\n"
    "}\n"
    "static void plan(const Key &W, int h, uint16_t d, int depth, double p) {")
rep("    if (distf(T, e)) printf(\"  pay %s (%d atoms)\", show(e).c_str(), distf(T, e));\n    printf(\"\\n\");\n"
    "    if (W == W0) return;",
    "    if (distf(T, e)) printf(\"  pay %s (%d atoms)\", show(e).c_str(), distf(T, e));\n    printf(\"\\n\");\n"
    "    dumpnode(W, depth, d, e);\n"
    "    if (W == W0) { if (DUMP) fprintf(DUMP, \"L\\n\"); return; }")
rep("        printf(\"%s  measure %s (carry %s)\\n\", ind.c_str(), show(hp.f).c_str(), show(u).c_str());",
    "        printf(\"%s  measure %s (carry %s)\\n\", ind.c_str(), show(hp.f).c_str(), show(u).c_str());\n"
    "        if (DUMP) fprintf(DUMP, \"M %x %x\\n\", hp.f, u);")
rep("        printf(\"%s  helper %s (cost %d)\\n\", ind.c_str(), show(g.g).c_str(), g.cost);",
    "        printf(\"%s  helper %s (cost %d)\\n\", ind.c_str(), show(g.g).c_str(), g.cost);\n"
    "        if (DUMP) fprintf(DUMP, \"H %x\\n\", g.g);")
rep("""        else if (!strcmp(argv[i], "-plan")) doplan = true;""",
    """        else if (!strcmp(argv[i], "-plan")) doplan = true;
        else if (!strcmp(argv[i], "-dump") && i + 1 < argc) { DUMP = fopen(argv[++i], "w"); doplan = true; }""")
rep("    if (doplan) plan(W, H, 0, 0, 1.0);", "    if (doplan) plan(W, H, 0, 0, 1.0);\n    if (DUMP) fclose(DUMP);")
open(os.path.join(here, 'erase_dp4d.cpp'), 'w').write(src)
print('ok')
