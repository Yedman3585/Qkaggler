// lintrack: symbolic GF(2) linear-form tracking of every qubit over an op window.
//
// usage: lintrack OPSFILE LO HI OUTFILE
//
// Variables: 0..nq-1 are the qubit values at op LO, nq is the constant 1, and nq+1+t is the product created by the
// t-th unconditional Toffoli-like gate (CCX or CSWAP) of the window.  CCX a b c records the forms of a and b and XORs
// the new product into c.  CSWAP a b c records form(a) and form(b)^form(c), and XORs the product into b and c.
// HMR and R zero the measured qubit.  Phase-only gates do not change forms.
// Gates inside PUSH/POP blocks are applied unconditionally; the program checks that every block leaves all forms
// unchanged (pure phase corrections) and reports the blocks that do not.
//
// Output: header {u32 magic 0x4c494e54, nq, nvars, words, ntof} then per Toffoli
//   {u32 op, u32 code, u32 a, u32 b, u32 c} + formA[words] + formB[words] (u64 little-endian bitsets).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8;
enum : uint8_t { X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_ };
#pragma pack(push, 1)
struct Op { u8 code, cond; uint16_t pad; u32 a, b, c, cb; };
#pragma pack(pop)

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: lintrack OPSFILE LO HI OUTFILE\n"); return 1; }
    long long lo = atoll(argv[2]), hi = atoll(argv[3]);
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    u8* base = (u8*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    u32* h = (u32*)base; u64 n = (u64)h[0] | ((u64)h[1] << 32); u32 nq = h[2], ns = h[4], ne = h[5];
    size_t off = 24;
    for (u32 i = 0; i < ns + ne; i++) { u32 k = *(u32*)(base + off); off += 4 + 4 * (size_t)k; }
    const Op* ops = (const Op*)(base + off);
    if (hi > (long long)n) hi = n;
    // count products (unconditional Toffoli-like gates outside PUSH blocks)
    u32 nprod = 0; { int depth = 0;
        for (long long i = lo; i < hi; i++) { const Op& o = ops[i];
            if (o.code == PUSH_) depth++; else if (o.code == POP_) { if (depth > 0) depth--; }
            else if ((o.code == CCX_ || o.code == CSWAP_) && !o.cond && depth == 0) nprod++; } }
    u32 nvars = nq + 1 + nprod, W = (nvars + 63) / 64;
    std::vector<u64> F((size_t)nq * W, 0);
    for (u32 q = 0; q < nq; q++) F[(size_t)q * W + q / 64] |= 1ull << (q % 64);
    auto row = [&](u32 q) { return &F[(size_t)q * W]; };
    FILE* out = fopen(argv[4], "wb");
    u32 hdr[5] = {0x4c494e54u, nq, nvars, W, nprod}; fwrite(hdr, 4, 5, out);
    std::vector<u64> tmp(W), saved; std::vector<u32> touched; int depth = 0; long long bad_blocks = 0, blocks = 0;
    std::vector<char> mark(nq, 0);
    u32 t = 0; long long condmod = 0, cond_tof = 0;
    for (long long i = lo; i < hi; i++) {
        const Op& o = ops[i];
        if (o.code == PUSH_) {
            if (depth == 0) { saved = F; touched.clear(); }
            depth++; continue;
        }
        if (o.code == POP_) {
            if (depth == 0) continue;  // window started inside a block
            depth--;
            if (depth == 0) {
                blocks++; bool ok = true;
                for (u32 q : touched) { if (memcmp(row(q), &saved[(size_t)q * W], 8 * W)) ok = false; mark[q] = 0; }
                if (!ok) { bad_blocks++; if (bad_blocks <= 5) fprintf(stderr, "block ending at op %lld changes forms\n", i); }
            }
            continue;
        }
        bool cond = o.cond || depth > 0;
        auto touch = [&](u32 q) { if (depth > 0 && !mark[q]) { mark[q] = 1; touched.push_back(q); } };
        switch (o.code) {
        case X_: touch(o.a); row(o.a)[nq / 64] ^= 1ull << (nq % 64); if (cond) condmod++; break;
        case CX_: { touch(o.b); u64* A = row(o.a); u64* B = row(o.b); for (u32 w = 0; w < W; w++) B[w] ^= A[w]; if (cond) condmod++; break; }
        case SWAP_: { touch(o.a); touch(o.b); u64* A = row(o.a); u64* B = row(o.b); for (u32 w = 0; w < W; w++) { u64 x = A[w]; A[w] = B[w]; B[w] = x; } if (cond) condmod++; break; }
        case CCX_: case CSWAP_: {
            if (cond) { cond_tof++; break; }  // conditional phase fix-ups: not data products
            if (t >= nprod) { fprintf(stderr, "product count overflow at op %lld\n", i); return 2; }
            u64* A = row(o.a); u64* B = row(o.b); u64* C = row(o.c);
            if (o.code == CCX_) memcpy(tmp.data(), B, 8 * W); else for (u32 w = 0; w < W; w++) tmp[w] = B[w] ^ C[w];
            u32 rec[5] = {(u32)i, o.code, o.a, o.b, o.c}; fwrite(rec, 4, 5, out);
            fwrite(A, 8, W, out); fwrite(tmp.data(), 8, W, out);
            u32 v = nq + 1 + t; t++;
            if (o.code == CCX_) C[v / 64] ^= 1ull << (v % 64);
            else { B[v / 64] ^= 1ull << (v % 64); C[v / 64] ^= 1ull << (v % 64); }
            break; }
        case R_: case HMR_: touch(o.a); memset(row(o.a), 0, 8 * W); break;
        default: break;  // Z, CZ, CCZ, NEG, classical bits
        }
    }
    fclose(out);
    fprintf(stderr, "window %lld..%lld: nq %u, products %u (recorded %u), words %u; conditional qubit ops %lld, conditional Toffolis skipped %lld; PUSH blocks %lld, form-changing blocks %lld\n",
            lo, hi, nq, nprod, t, W, condmod, cond_tof, blocks, bad_blocks);
    return 0;
}
