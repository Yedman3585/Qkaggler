// Interpret a DQI circuit (kmx text) on 256 inputs at once and record how many qubits are
// not identically zero after each instruction.  Driven by dqi_occupancy.py.
//
//   dqi_occupancy CIRCUIT.kmx INPUTS.txt THRESHOLD
//
// INPUTS.txt: "q <id> <w0> <w1> <w2> <w3>" and "b <id> ..." initial values (hex), and
// "phase <w0..w3>" the phase the circuit has to produce.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

struct V {
    uint64_t w[4] = {0, 0, 0, 0};
    bool any() const { return (w[0] | w[1] | w[2] | w[3]) != 0; }
};
static inline V operator&(V a, const V& b) { for (int i = 0; i < 4; ++i) a.w[i] &= b.w[i]; return a; }
static inline V operator|(V a, const V& b) { for (int i = 0; i < 4; ++i) a.w[i] |= b.w[i]; return a; }
static inline V operator^(V a, const V& b) { for (int i = 0; i < 4; ++i) a.w[i] ^= b.w[i]; return a; }
static inline V operator~(V a) { for (int i = 0; i < 4; ++i) a.w[i] = ~a.w[i]; return a; }
static inline bool operator!=(const V& a, const V& b) { return std::memcmp(a.w, b.w, sizeof a.w) != 0; }

[[noreturn]] static void fail(const std::string& message) {
    std::fprintf(stderr, "%s\n", message.c_str());
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc != 4) fail("usage: dqi_occupancy CIRCUIT.kmx INPUTS.txt THRESHOLD");
    const int threshold = std::atoi(argv[3]);

    std::vector<V> q, b;
    auto at = [](std::vector<V>& v, size_t i) -> V& {
        if (i >= v.size()) v.resize(std::max(i + 1, v.size() * 2));
        return v[i];
    };
    V expected_phase;
    std::vector<int> inputs;
    {
        FILE* f = std::fopen(argv[2], "r");
        if (!f) fail("cannot open inputs");
        char kind[8];
        while (std::fscanf(f, "%7s", kind) == 1) {
            unsigned long id = 0;
            V v;
            if (std::strcmp(kind, "phase") != 0 && std::fscanf(f, "%lu", &id) != 1) fail("bad inputs");
            for (int i = 0; i < 4; ++i) {
                unsigned long long x;
                if (std::fscanf(f, "%llx", &x) != 1) fail("bad inputs");
                v.w[i] = x;
            }
            if (kind[0] == 'q') { at(q, id) = v; inputs.push_back((int)id); }
            else if (kind[0] == 'b') at(b, id) = v;
            else expected_phase = v;
        }
        std::fclose(f);
    }
    q.reserve(4096);
    if (q.size() < 4096) q.resize(4096);
    const std::vector<V> initial = q;

    std::vector<char> live(q.size(), 0);
    int count = 0;
    for (size_t i = 0; i < q.size(); ++i) { live[i] = q[i].any(); count += live[i]; }

    FILE* f = std::fopen(argv[1], "r");
    if (!f) fail("cannot open circuit");
    static char buffer[1 << 22];
    std::setvbuf(f, buffer, _IOFBF, sizeof buffer);

    std::mt19937_64 rng(12345);
    V ones = ~V();
    V phase;
    std::vector<V> stack{ones};
    long long index = 0, toffoli = 0, toffoli_above = 0, above = 0;
    int peak = count, qubits_seen = 0;
    std::map<int, long long> histogram;
    struct Segment { long long first, last; int max; long long toffoli_at_first; long long toffoli; };
    std::vector<Segment> segments;
    const long long GAP = 20000;  // excursions closer than this are merged
    std::string tag;
    std::vector<std::pair<long long, std::string>> tags;

    auto update = [&](int i) {
        const char now = q[i].any();
        count += now - live[i];
        live[i] = now;
    };

    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        char* p = line;
        while (*p == ' ') ++p;
        char* op = p;
        while (*p && *p != ' ' && *p != '\n' && *p != '\r') ++p;
        const size_t length = p - op;
        if (!length) continue;
        auto is = [&](const char* name) { return std::strlen(name) == length && !std::memcmp(op, name, length); };
        if (is("APPEND_TO_REGISTER") || is("REGISTER")) continue;
        if (is("INFO_TAG")) { tags.emplace_back(index, std::string(p)); continue; }

        long qs[3];
        long bs[2];
        int nq = 0, nb = 0;
        long condition = -1;
        while (*p) {
            while (*p == ' ') ++p;
            if (*p == 'q') qs[nq++] = std::strtol(p + 1, &p, 10);
            else if (*p == 'b') bs[nb++] = std::strtol(p + 1, &p, 10);
            else if (p[0] == 'i' && p[1] == 'f') {
                p += 2;
                while (*p == ' ') ++p;
                if (*p != 'b') fail("bad condition");
                condition = std::strtol(p + 1, &p, 10);
            } else if (*p == '\n' || *p == '\r' || !*p) break;
            else fail(std::string("cannot parse: ") + line);
            if (nq > 3 || nb > 2) fail(std::string("too many operands: ") + line);
        }
        for (int i = 0; i < nq; ++i) {
            if (qs[i] >= (long)q.size()) fail("qubit index too large");
            if (qs[i] + 1 > qubits_seen) qubits_seen = qs[i] + 1;
        }
        V mask = stack.back();
        if (condition >= 0) mask = mask & at(b, condition);

        if (is("PUSH_CONDITION")) { stack.push_back(mask); continue; }
        if (is("POP_CONDITION")) { stack.pop_back(); if (stack.empty()) fail("condition underflow"); continue; }
        ++index;

        if (is("CX")) { q[qs[1]] = q[qs[1]] ^ (q[qs[0]] & mask); update(qs[1]); }
        else if (is("CCX")) { q[qs[2]] = q[qs[2]] ^ (q[qs[0]] & q[qs[1]] & mask); update(qs[2]); ++toffoli; }
        else if (is("X")) { q[qs[0]] = q[qs[0]] ^ mask; update(qs[0]); }
        else if (is("SWAP") || is("CSWAP")) {
            const bool controlled = is("CSWAP");
            const int a = qs[nq - 2], c = qs[nq - 1];
            V d = (q[a] ^ q[c]) & mask;
            if (controlled) { d = d & q[qs[0]]; ++toffoli; }
            q[a] = q[a] ^ d;
            q[c] = q[c] ^ d;
            update(a);
            update(c);
        }
        else if (is("Z")) { phase = phase ^ (q[qs[0]] & mask); }
        else if (is("CZ")) { phase = phase ^ (q[qs[0]] & q[qs[1]] & mask); }
        else if (is("CCZ")) { phase = phase ^ (q[qs[0]] & q[qs[1]] & q[qs[2]] & mask); ++toffoli; }
        else if (is("NEG")) { phase = phase ^ mask; }
        else if (is("HMR") || is("R")) {
            V r;
            for (int i = 0; i < 4; ++i) r.w[i] = rng();
            phase = phase ^ (r & q[qs[0]] & mask);
            if (nb) { V& bit = at(b, bs[0]); bit = (bit & ~mask) | (r & mask); }
            q[qs[0]] = q[qs[0]] & ~mask;
            update(qs[0]);
        }
        else if (is("BIT_INVERT")) { V& bit = at(b, bs[0]); bit = bit ^ mask; }
        else if (is("BIT_STORE0")) { V& bit = at(b, bs[0]); bit = bit & ~mask; }
        else if (is("BIT_STORE1")) { V& bit = at(b, bs[0]); bit = bit | mask; }
        else fail(std::string("unknown instruction: ") + line);

        ++histogram[count];
        if (count > peak) peak = count;
        if (count > threshold) {
            ++above;
            if (segments.empty() || index - segments.back().last > GAP)
                segments.push_back({index, index, count, toffoli, 0});
            Segment& s = segments.back();
            s.last = index;
            if (count > s.max) s.max = count;
            s.toffoli = toffoli - s.toffoli_at_first;
        }
    }
    std::fclose(f);

    // Self-tests: what the verifier checks.
    for (size_t i = 0; i < q.size(); ++i)
        if (q[i] != initial[i]) fail("self-test failed: qubit " + std::to_string(i) + " not restored");
    const bool phase_ok = !(phase != expected_phase);

    std::printf("instructions %lld  toffoli_like %lld  qubits_used %d\n", index, toffoli, qubits_seen);
    std::printf("self-test restore: passed   self-test phase: %s\n", phase_ok ? "passed" : "FAILED");
    std::printf("peak non-zero qubits %d\n", peak);
    std::printf("instructions with more than %d non-zero: %lld (%.4f%%)\n", threshold, above,
                100.0 * above / index);
    std::printf("segments above threshold (merged within %lld instructions): %zu\n", GAP, segments.size());
    std::printf("histogram top:\n");
    int shown = 0;
    for (auto it = histogram.rbegin(); it != histogram.rend() && shown < 14; ++it, ++shown)
        std::printf("  %4d qubits: %10lld instructions\n", it->first, it->second);
    std::printf("%-6s %12s %12s %5s %10s %8s\n", "seg", "first", "last", "max", "position", "toffoli");
    for (size_t i = 0; i < segments.size(); ++i)
        std::printf("%-6zu %12lld %12lld %5d %9.2f%% %8lld\n", i, segments[i].first, segments[i].last,
                    segments[i].max, 100.0 * segments[i].first / index, segments[i].toffoli);
    for (auto& t : tags) std::printf("tag %lld %s", t.first, t.second.c_str());
    return phase_ok ? 0 : 1;
}
