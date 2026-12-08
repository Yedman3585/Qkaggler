// invrank: GF(2) affine rank of the live qubit values of an invsqrt circuit after every operation.
//
// Simulates 512 random inputs x (with random HMR outcomes) through the circuit and, after every operation, computes
// the GF(2) rank of {1, value(q) for every qubit q} over those shots.  rank - 1 < (number of nonconstant qubits)
// means some qubit is an affine (XOR) combination of others at that moment: it could be uncomputed with CX gates only.
//
//   g++ -O3 -march=native -std=c++17 -o invrank tools/invrank.cpp
//   invrank circuit.iops MAX_X SEED out.bin      out: per op u8 nonconstant count, u8 affine rank (without the constant)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace std;
typedef uint64_t u64;
enum : uint8_t { X_, CX_, CCX_, Z_, CZ_, CCZ_, SWAP_, CSWAP_, R_, HMR_, BINV_, BS0_, BS1_, NEG_, PUSH_, POP_, ZPOW_ };
#pragma pack(push, 1)
struct Op { uint8_t code, cond, zc, pad; uint32_t a, b, c, cb; u64 ang; };
#pragma pack(pop)
constexpr int W = 8;
struct Rng { u64 s; u64 next() { s += 0x9e3779b97f4a7c15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); } };

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb");
    u64 n; uint32_t nq, nb, w;
    fread(&n, 8, 1, f); fread(&nq, 4, 1, f); fread(&nb, 4, 1, f); fread(&w, 4, 1, f);
    vector<uint32_t> xq(w); fread(xq.data(), 4, w, f);
    vector<Op> ops(n); fread(ops.data(), sizeof(Op), n, f); fclose(f);
    u64 max_x = strtoull(argv[2], nullptr, 10);
    Rng rng{strtoull(argv[3], nullptr, 10)};
    vector<u64> qv((size_t)nq * W, 0), bv((size_t)nb * W, 0), stack;
    for (int s = 0; s < 64 * W; s++) {
        u64 x = 1 + rng.next() % max_x;
        for (uint32_t i = 0; i < w; i++) if (x >> i & 1) qv[(size_t)xq[i] * W + s / 64] |= 1ull << (s % 64);
    }
    u64 cur[W]; for (int i = 0; i < W; i++) cur[i] = ~0ull;
    FILE* g = fopen(argv[4], "wb");
    vector<u64> m((size_t)(nq + 1) * W);
    for (u64 oi = 0; oi < n; oi++) {
        const Op& o = ops[oi];
        if (o.code == PUSH_) { stack.insert(stack.end(), cur, cur + W); for (int k = 0; k < W; k++) cur[k] &= o.cond ? bv[(size_t)o.cb * W + k] : ~0ull; }
        else if (o.code == POP_) { memcpy(cur, &stack[stack.size() - W], sizeof cur); stack.resize(stack.size() - W); }
        else {
            u64 act[W];
            for (int k = 0; k < W; k++) act[k] = cur[k] & (o.cond ? bv[(size_t)o.cb * W + k] : ~0ull);
            u64* A = &qv[(size_t)o.a * W]; u64* B = &qv[(size_t)o.b * W]; u64* C = &qv[(size_t)o.c * W];
            switch (o.code) {
            case X_: for (int k = 0; k < W; k++) A[k] ^= act[k]; break;
            case CX_: for (int k = 0; k < W; k++) B[k] ^= act[k] & A[k]; break;
            case CCX_: for (int k = 0; k < W; k++) C[k] ^= act[k] & A[k] & B[k]; break;
            case SWAP_: for (int k = 0; k < W; k++) { u64 t = (A[k] ^ B[k]) & act[k]; A[k] ^= t; B[k] ^= t; } break;
            case CSWAP_: for (int k = 0; k < W; k++) { u64 t = (B[k] ^ C[k]) & act[k] & A[k]; B[k] ^= t; C[k] ^= t; } break;
            case R_: for (int k = 0; k < W; k++) A[k] &= ~act[k]; break;
            case HMR_: { u64* Bb = &bv[(size_t)o.b * W]; for (int k = 0; k < W; k++) { u64 r = rng.next(); Bb[k] = (Bb[k] & ~act[k]) | (r & act[k]); A[k] &= ~act[k]; } break; }
            case BINV_: { u64* Bb = &bv[(size_t)o.a * W]; for (int k = 0; k < W; k++) Bb[k] ^= act[k]; break; }
            case BS0_: { u64* Bb = &bv[(size_t)o.a * W]; for (int k = 0; k < W; k++) Bb[k] &= ~act[k]; break; }
            case BS1_: { u64* Bb = &bv[(size_t)o.a * W]; for (int k = 0; k < W; k++) Bb[k] |= act[k]; break; }
            default: break;
            }
        }
        // rank of {1, q values}
        int nc = 0;
        for (uint32_t q = 0; q < nq; q++) {
            bool z = true, one = true;
            for (int k = 0; k < W; k++) { if (qv[(size_t)q * W + k]) z = false; if (~qv[(size_t)q * W + k]) one = false; }
            if (!z && !one) nc++;
        }
        for (int k = 0; k < W; k++) m[k] = ~0ull;
        memcpy(&m[W], qv.data(), (size_t)nq * W * 8);
        int rank = 0; size_t rows = nq + 1;
        for (int col = 0; col < 64 * W && rank < (int)rows; col++) {
            int wd = col / 64; u64 bit = 1ull << (col % 64);
            size_t p = rank; while (p < rows && !(m[p * W + wd] & bit)) p++;
            if (p == rows) continue;
            if (p != (size_t)rank) for (int k = 0; k < W; k++) swap(m[p * W + k], m[rank * W + k]);
            for (size_t r = 0; r < rows; r++) if (r != (size_t)rank && (m[r * W + wd] & bit)) for (int k = 0; k < W; k++) m[r * W + k] ^= m[rank * W + k];
            rank++;
        }
        uint8_t out[2] = {(uint8_t)nc, (uint8_t)(rank - 1)};
        fwrite(out, 1, 2, g);
    }
    fclose(g);
    return 0;
}
