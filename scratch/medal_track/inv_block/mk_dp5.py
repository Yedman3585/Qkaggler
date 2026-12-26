"""Derive erase_dp5.cpp (persistent digit ancillas) from erase_dp4.cpp (scratch, 25.12)."""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, 'erase_dp4.cpp')).read()
src = src.replace("static int MAXS = 3;",
                  "static int MAXS = 3;\nstatic unsigned ANC = 0;   // digits j (bit j) whose not-p_j is held on an ancilla wire")
src = src.replace("        for (int d : S) f += (d == 10) ? 1 : 2;\n        int n = S.size();",
                  "        for (int d : S) f += (d == 10 || (ANC >> d & 1)) ? 1 : 2;\n        int n = S.size();")
old = "    if (XHELP) {"
new = """    for (const SInfo &s : SS) {
        if (s.S.size() != 1 || !(ANC >> s.S[0] & 1)) continue;
        for (uint16_t m : S1) {
            if (!m || (m & s.z)) continue;
            uint16_t g = reduce(We, m & s.lo);
            if (g && !seen[g]) { seen[g] = 3; out.push_back({g, 1}); }
        }
    }
    if (XHELP) {"""
assert old in src
src = src.replace(old, new, 1)
old = """        else if (!strcmp(argv[i], "-plan")) doplan = true;"""
assert old in src
src = src.replace(old, old + """
        else if (!strcmp(argv[i], "-A") && i + 1 < argc) {   // ancilla digits, comma separated
            string s = argv[++i]; size_t p = 0;
            while (p < s.size()) {
                size_t e = s.find(',', p); if (e == string::npos) e = s.size();
                if (e > p) ANC |= 1u << atoi(s.substr(p, e - p).c_str());
                p = e + 1;
            }
        }""")
old = 'printf("span dim %d: %s\\n", W.n, showK(W).c_str());'
assert old in src
src = src.replace(old, 'printf("span dim %d: %s  ANC mask %x (%d ancillas)\\n", W.n, showK(W).c_str(), ANC, '
                       '__builtin_popcount(ANC));')
# init_ssets must run after argument parsing (it already does: init_ssets() is called after the loop)
open(os.path.join(here, 'erase_dp5.cpp'), 'w').write(src)
print('ok')
