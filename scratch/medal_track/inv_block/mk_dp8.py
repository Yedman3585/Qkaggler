"""erase_dp8.cpp = erase_dp4.cpp with helpers restricted to those that add a new top (scratch, 25.12)."""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, 'erase_dp4d.cpp')).read()
old = """    for (uint16_t a : S1) for (uint16_t b : S1) {
        uint16_t g = reduce(We, a & b);
        if (g && !seen[g]) { seen[g] = 1; out.push_back({g, 1}); }
    }"""
new = """    unsigned tops = 0;
    for (uint16_t a : S1) if (a) tops |= 1u << topbit(a);
    for (uint16_t a : S1) for (uint16_t b : S1) {
        uint16_t g = reduce(We, a & b);
        if (!g || seen[g]) continue;
        seen[g] = 1;
        if (NEWTOP) {
            unsigned nt = 0;
            for (uint16_t s : S1) { uint16_t v = s ^ g; nt |= 1u << topbit(v); }
            if (!(nt & ~tops)) continue;
        }
        out.push_back({g, 1});
    }"""
assert old in src
src = src.replace(old, new)
src = src.replace("static bool XHELP = false;", "static bool XHELP = false;\nstatic bool NEWTOP = true;")
old = """        else if (!strcmp(argv[i], "-plan")) doplan = true;"""
src = src.replace(old, old + """
        else if (!strcmp(argv[i], "-alltops")) NEWTOP = false;""")
open(os.path.join(here, 'erase_dp8.cpp'), 'w').write(src)
print('ok')
