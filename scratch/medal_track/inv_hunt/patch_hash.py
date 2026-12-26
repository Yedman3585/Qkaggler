src = open('invstate.cpp').read()
assert 'mode == "hash"' not in src
src = src.replace('''    vector<u64> dq(mode == "dump"''', '''    vector<u64> gh(mode == "hash" ? nops * 4 : 0, 0);
    vector<u64> dq(mode == "dump"''')
src = src.replace('''        vector<u64> nz(gnz.size(), 0), no(gno.size(), 0);''', '''        vector<u64> nz(gnz.size(), 0), no(gno.size(), 0);
        vector<u64> hh(gh.size(), 0);''')
src = src.replace('''                rec:''', '''                if (!hh.empty() && o.code != PUSH_ && o.code != POP_) {
                    uint32_t tq[2]; int nt = 0;
                    switch (o.code) { case X_: case R_: case HMR_: tq[nt++] = o.a; break; case CX_: tq[nt++] = o.b; break; case CCX_: tq[nt++] = o.c; break;
                        case SWAP_: tq[nt++] = o.a; tq[nt++] = o.b; break; case CSWAP_: tq[nt++] = o.b; tq[nt++] = o.c; break; default: break; }
                    for (int t = 0; t < nt; t++) {
                        const u64* V = &qv[(size_t)tq[t] * W]; u64 h0 = 0, h1 = 0;
                        for (int w = 0; w < W; w++) { u64 gi = (b0 / 64) + w; u64 v = V[w] & valid[w], nv = ~V[w] & valid[w];
                            u64 z = v * 0x9E3779B97F4A7C15ull ^ (gi * 0xD1B54A32D192ED03ull + 0x632BE59BD9B4E019ull); z = (z ^ (z >> 31)) * 0xBF58476D1CE4E5B9ull; z ^= z >> 29; h0 += z;
                            z = nv * 0x9E3779B97F4A7C15ull ^ (gi * 0xD1B54A32D192ED03ull + 0x632BE59BD9B4E019ull); z = (z ^ (z >> 31)) * 0xBF58476D1CE4E5B9ull; z ^= z >> 29; h1 += z; }
                        hh[oi * 4 + t * 2] += h0; hh[oi * 4 + t * 2 + 1] += h1;
                    }
                }
                rec:''')
src = src.replace('''        for (size_t i = 0; i < nz.size(); i++) { gnz[i] |= nz[i]; gno[i] |= no[i]; }''', '''        for (size_t i = 0; i < nz.size(); i++) { gnz[i] |= nz[i]; gno[i] |= no[i]; }
        for (size_t i = 0; i < hh.size(); i++) gh[i] += hh[i];''')
src = src.replace('''    if (mode == "live") {''', '''    if (mode == "hash") { fwrite(gh.data(), 8, gh.size(), g); }
    else if (mode == "live") {''')
open('invstate.cpp', 'w').write(src)
print("patched")
