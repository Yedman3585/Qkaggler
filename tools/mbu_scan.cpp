// mbu_scan: static scan of a kickmix .kmx circuit for Toffolis that are not needed as Toffolis.
//
//   g++ -O2 -std=c++17 -o mbu_scan tools/mbu_scan.cpp && ./mbu_scan circuit.kmx [input_register_prefix ...]
//
// Model (exact up to 64-bit hash collisions): every qubit holds a GF(2)-linear combination of
// "variables", stored as the XOR of their random 64-bit labels.  Variables: the constant 1, every
// input qubit, every distinct AND of two contents (one variable per unordered pair), and a fresh
// variable for every write the model cannot follow (a conditional write).  CX t ^= c, X t ^= 1,
// SWAP exchanges, R and HMR set 0, CCX t ^= AND(a, b).  Phase-only gates change nothing.
//
// Reported for unconditional CCX(a, b, t):
//   * MBU candidates: t holds exactly AND(a, b) before the gate, so the gate uncomputes it and can be
//     replaced by an X-basis measurement of t and a CZ(a, b) conditioned on its outcome (0 Toffolis);
//   * dead: a control is known 0 (the gate does nothing);  CX-like: a control is known 1.
// Qubits of registers whose name starts with one of the given prefixes (default "S") are inputs.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static uint64_t sm = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd() {
    uint64_t z = (sm += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static int qid(const std::string& s) { return std::atoi(s.c_str() + 1); }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: mbu_scan circuit.kmx [prefix ...]\n"); return 1; }
    std::vector<std::string> prefixes;
    for (int i = 2; i < argc; ++i) prefixes.push_back(argv[i]);
    if (prefixes.empty()) prefixes.push_back("S");
    const uint64_t ONE = rnd();

    std::unordered_map<std::string, std::vector<int>> reg_qubits;
    std::vector<uint64_t> v(4096, 0);
    size_t n_input = 0;
    std::unordered_map<uint64_t, uint64_t> and_var;   // key(pair of contents) -> variable label
    auto pair_key = [](uint64_t x, uint64_t y) {
        if (x > y) std::swap(x, y);
        return x * 0x9E3779B97F4A7C15ULL ^ (y + 0x632BE59BD9B4E019ULL + (x << 6) + (x >> 2));
    };

    long long n_ops = 0, ccx = 0, ccx_cond = 0, cand = 0, dead = 0, cxlike = 0, ccz = 0;
    long long hmr_and = 0, hmr_zero = 0, hmr_other = 0;
    int depth = 0;
    std::vector<long long> cand_pos;
    std::ifstream f(argv[1]);
    std::string line;
    std::vector<std::string> tok;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        tok.clear();
        { std::istringstream ss(line); std::string t; while (ss >> t) tok.push_back(t); }
        const std::string& op = tok[0];
        if (op == "APPEND_TO_REGISTER") { if (tok[1][0] == 'q') reg_qubits[tok[2]].push_back(qid(tok[1])); continue; }
        if (op == "REGISTER") {
            std::string name = tok[2].substr(1, tok[2].size() - 2);
            for (auto& p : prefixes)
                if (name.rfind(p, 0) == 0) { for (int q : reg_qubits[tok[1]]) { v[q] = rnd(); ++n_input; } break; }
            continue;
        }
        bool cond = depth > 0;
        for (auto& t : tok) if (t == "if") cond = true;
        ++n_ops;
        if (op == "PUSH_CONDITION") { ++depth; continue; }
        if (op == "POP_CONDITION") { --depth; continue; }
        if (op.rfind("BIT_", 0) == 0 || op == "NEG" || op == "Z" || op == "CZ" || op == "CCZ" || op == "Z_POW") {
            if (op == "CCZ") ++ccz;
            continue;
        }
        if (op == "CCX") {
            int a = qid(tok[1]), b = qid(tok[2]), t = qid(tok[3]);
            ++ccx;
            if (cond) { ++ccx_cond; v[t] = rnd(); continue; }
            uint64_t ca = v[a], cb = v[b];
            if (ca == 0 || cb == 0) { ++dead; continue; }
            if (ca == ONE) { ++cxlike; v[t] ^= cb; continue; }
            if (cb == ONE) { ++cxlike; v[t] ^= ca; continue; }
            uint64_t k = pair_key(ca, cb);
            auto it = and_var.find(k);
            uint64_t w;
            if (it == and_var.end()) { w = rnd(); and_var.emplace(k, w); } else w = it->second;
            if (v[t] == w) { ++cand; cand_pos.push_back(n_ops); }
            v[t] ^= w;
            continue;
        }
        if (op == "CSWAP") {   // Fredkin: p, q ^= AND(c, p ^ q); a no-op when c is 0 or p == q
            int c = qid(tok[1]), p = qid(tok[2]), q = qid(tok[3]);
            ++ccx;
            if (cond) { ++ccx_cond; if (v[p] != v[q]) { v[p] = rnd(); v[q] = rnd(); } continue; }
            uint64_t d = v[p] ^ v[q];
            if (v[c] == 0 || d == 0) { ++dead; continue; }
            if (v[c] == ONE) { ++cxlike; std::swap(v[p], v[q]); continue; }
            uint64_t k = pair_key(v[c], d);
            auto it = and_var.find(k);
            uint64_t w;
            if (it == and_var.end()) { w = rnd(); and_var.emplace(k, w); } else w = it->second;
            v[p] ^= w; v[q] ^= w;
            continue;
        }
        if (op == "CX") {
            int c = qid(tok[1]), t = qid(tok[2]);
            if (cond) v[t] = rnd(); else v[t] ^= v[c];
            continue;
        }
        if (op == "X") { int t = qid(tok[1]); if (cond) v[t] = rnd(); else v[t] ^= ONE; continue; }
        if (op == "SWAP") {
            int p = qid(tok[1]), q = qid(tok[2]);
            if (cond) { if (v[p] != v[q]) { v[p] = rnd(); v[q] = rnd(); } }
            else std::swap(v[p], v[q]);
            continue;
        }
        if (op == "HMR") {
            int q = qid(tok[1]);
            if (v[q] == 0) ++hmr_zero;
            else {
                bool is_and = false;   // is v[q] one of the AND variables?  (checked lazily below)
                (void)is_and;
                ++hmr_other;
            }
            v[q] = 0;
            continue;
        }
        if (op == "R") { v[qid(tok[1])] = 0; continue; }
        std::fprintf(stderr, "unknown op: %s\n", line.c_str());
        return 2;
    }
    std::printf("operations %lld, input qubits %zu, distinct AND variables %zu\n", n_ops, n_input, and_var.size());
    std::printf("CCX %lld: conditional %lld | unconditional: MBU candidates %lld, dead (a control is 0) %lld, "
                "CX-like (a control is 1) %lld\n", ccx, ccx_cond, cand, dead, cxlike);
    std::printf("CCZ %lld;  HMR on a nonzero qubit %lld, on a known-zero qubit %lld\n", ccz, hmr_other, hmr_zero);
    if (!cand_pos.empty()) {
        std::vector<long long> dec(10, 0);
        for (auto p : cand_pos) dec[std::min(9LL, p * 10 / n_ops)]++;
        std::printf("candidates by decile of the instruction stream:");
        for (auto d : dec) std::printf(" %lld", d);
        std::printf("\n");
    }
    return 0;
}
