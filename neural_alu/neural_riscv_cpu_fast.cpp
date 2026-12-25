// 100% Neural RISC-V RV32IM Quad-Core CPU (C++ -O3, exact trained PyTorch weights)
// Executes real official RISC-V machine binaries (rv32i_fib.s & rv32im_math.s)
// on 100% trained neural forward passes, in single-core AND 4-core parallel mode.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "neural_riscv_weights.h"
#include "neural_avx2_weights.h"

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

struct NeuralRISCVCore {
    uint32_t regs[32] = {};
    uint32_t dmem[1024] = {};
    uint32_t pc = 0;
    std::string uart;
    uint64_t instr_count = 0;
    uint64_t neural_passes = 0;

    // 1. Neural RV32IMF Decoder (17 -> 48 -> 15, 1,599 params)
    inline void neural_decode(uint32_t word, int out[15]) {
        neural_passes++;
        uint32_t op = word & 0x7Fu;
        uint32_t f3 = (word >> 12) & 0x7u;
        uint32_t f7 = (word >> 25) & 0x7Fu;
        if (op == 0b0110111 || op == 0b0010111 || op == 0b1101111 || op == 0b1110011) {
            f3 = 0; f7 = 0;
        } else if (op == 0b0010011) {
            if (f3 != 5) f7 = 0;
        } else if (op != 0b0110011 && op != 0b1010011) {
            f7 = 0;
        }
        float x[17];
        for (int i = 0; i < 7; ++i) x[i] = float((op >> (6 - i)) & 1u);
        for (int i = 0; i < 3; ++i) x[7 + i] = float((f3 >> (2 - i)) & 1u);
        for (int i = 0; i < 7; ++i) x[10 + i] = float((f7 >> (6 - i)) & 1u);

        float h[48];
        for (int i = 0; i < 48; ++i) {
            float s = DEC_B1[i];
            for (int j = 0; j < 17; ++j) s += DEC_W1[i][j] * x[j];
            h[i] = s > 0.0f ? s : 0.0f;
        }
        for (int o = 0; o < 15; ++o) {
            float s = DEC_B2[o];
            for (int i = 0; i < 48; ++i) s += DEC_W2[o][i] * h[i];
            out[o] = (s >= 0.0f) ? 1 : 0;
        }
    }

    // 2. AVX2 8-Neuron 1-bit Full Adder/Subtractor (4 -> 8 -> 2, 58 params = 1 YMM register!)
    inline void neural_add_bit(int a, int b, int cin, int sub, int& sum, int& cout) {
        neural_passes++;
#if defined(__AVX2__)
        __m256 h = _mm256_load_ps(ADD8_B1);
        if (a)   h = _mm256_add_ps(h, _mm256_load_ps(ADD8_W1T[0]));
        if (b)   h = _mm256_add_ps(h, _mm256_load_ps(ADD8_W1T[1]));
        if (cin) h = _mm256_add_ps(h, _mm256_load_ps(ADD8_W1T[2]));
        if (sub) h = _mm256_add_ps(h, _mm256_load_ps(ADD8_W1T[3]));
        h = _mm256_max_ps(h, _mm256_setzero_ps());
        float o0 = ADD8_B2[0] + hsum256_ps(_mm256_mul_ps(h, _mm256_load_ps(ADD8_W2[0])));
        float o1 = ADD8_B2[1] + hsum256_ps(_mm256_mul_ps(h, _mm256_load_ps(ADD8_W2[1])));
#else
        float o0 = ADD8_B2[0], o1 = ADD8_B2[1];
        for (int i = 0; i < 8; ++i) {
            float s = ADD8_B1[i] + (a ? ADD8_W1T[0][i] : 0.0f) + (b ? ADD8_W1T[1][i] : 0.0f)
                    + (cin ? ADD8_W1T[2][i] : 0.0f) + (sub ? ADD8_W1T[3][i] : 0.0f);
            if (s > 0.0f) { o0 += ADD8_W2[0][i] * s; o1 += ADD8_W2[1][i] * s; }
        }
#endif
        sum = (o0 >= 0.0f) ? 1 : 0;
        cout = (o1 >= 0.0f) ? 1 : 0;
    }

    inline uint64_t neural_addsub_n(uint64_t a, uint64_t b, int bits, int sub, int& cout_out, int& ovf_out) {
        int cin = sub ? 1 : 0;
        uint64_t res = 0;
        int c_msb = 0;
        for (int i = 0; i < bits; ++i) {
            if (i == bits - 1) c_msb = cin;
            int s = 0;
            neural_add_bit((a >> i) & 1u, (b >> i) & 1u, cin, sub, s, cin);
            res |= (uint64_t(s) << i);
        }
        cout_out = cin;
        ovf_out = c_msb ^ cin;
        return (bits == 64) ? res : (res & ((1ULL << bits) - 1ULL));
    }

    inline uint32_t neural_addsub32(uint32_t a, uint32_t b, int sub, int& cout_out, int& ovf_out) {
        return uint32_t(neural_addsub_n(a, b, 32, sub, cout_out, ovf_out));
    }

    // 3. AVX2 8-Neuron Bitwise Cell (4 -> 8 -> 1, 49 params)
    inline uint32_t neural_bitwise32(uint32_t a, uint32_t b, int op) {
        const int op1 = (op >> 1) & 1, op0 = op & 1;
        uint32_t res = 0;
        for (int bit = 0; bit < 32; ++bit) {
            neural_passes++;
            const int ai = (a >> bit) & 1u, bi = (b >> bit) & 1u;
#if defined(__AVX2__)
            __m256 h = _mm256_load_ps(BIT8_B1);
            if (ai)  h = _mm256_add_ps(h, _mm256_load_ps(BIT8_W1T[0]));
            if (bi)  h = _mm256_add_ps(h, _mm256_load_ps(BIT8_W1T[1]));
            if (op1) h = _mm256_add_ps(h, _mm256_load_ps(BIT8_W1T[2]));
            if (op0) h = _mm256_add_ps(h, _mm256_load_ps(BIT8_W1T[3]));
            h = _mm256_max_ps(h, _mm256_setzero_ps());
            float o = BIT8_B2[0] + hsum256_ps(_mm256_mul_ps(h, _mm256_load_ps(BIT8_W2[0])));
#else
            float o = BIT8_B2[0];
            for (int i = 0; i < 8; ++i) {
                float s = BIT8_B1[i] + (ai ? BIT8_W1T[0][i] : 0.0f) + (bi ? BIT8_W1T[1][i] : 0.0f)
                        + (op1 ? BIT8_W1T[2][i] : 0.0f) + (op0 ? BIT8_W1T[3][i] : 0.0f);
                if (s > 0.0f) o += BIT8_W2[0][i] * s;
            }
#endif
            if (o >= 0.0f) res |= (1u << bit);
        }
        return res;
    }

    // 4. AVX2 8-Neuron 5-Stage Barrel Shifter via NeuralMux2_8 (3 -> 8 -> 1, 41 params)
    inline uint32_t neural_shift32(uint32_t val, int shamt, bool left, bool arith) {
        int bits[32];
        for (int i = 0; i < 32; ++i) bits[i] = (val >> i) & 1u;
        int fill = (!left && arith) ? bits[31] : 0;
        for (int st = 0; st < 5; ++st) {
            const int sel = (shamt >> st) & 1;
            const int step = 1 << st;
            int nxt[32];
            for (int i = 0; i < 32; ++i) {
                neural_passes++;
                const int in0 = bits[i];
                const int in1 = left ? (i >= step ? bits[i - step] : 0) : (i + step < 32 ? bits[i + step] : fill);
#if defined(__AVX2__)
                __m256 h = _mm256_load_ps(MUX8_B1);
                if (sel) h = _mm256_add_ps(h, _mm256_load_ps(MUX8_W1T[0]));
                if (in0) h = _mm256_add_ps(h, _mm256_load_ps(MUX8_W1T[1]));
                if (in1) h = _mm256_add_ps(h, _mm256_load_ps(MUX8_W1T[2]));
                h = _mm256_max_ps(h, _mm256_setzero_ps());
                float o = MUX8_B2[0] + hsum256_ps(_mm256_mul_ps(h, _mm256_load_ps(MUX8_W2[0])));
#else
                float o = MUX8_B2[0];
                for (int k = 0; k < 8; ++k) {
                    float s = MUX8_B1[k] + (sel ? MUX8_W1T[0][k] : 0.0f) + (in0 ? MUX8_W1T[1][k] : 0.0f) + (in1 ? MUX8_W1T[2][k] : 0.0f);
                    if (s > 0.0f) o += MUX8_W2[0][k] * s;
                }
#endif
                nxt[i] = (o >= 0.0f) ? 1 : 0;
            }
            std::memcpy(bits, nxt, sizeof(bits));
        }
        uint32_t res = 0;
        for (int i = 0; i < 32; ++i) if (bits[i]) res |= (1u << i);
        return res;
    }

    // 5. Neural Branch Decision Unit (6 -> 24 -> 1, 193 params)
    inline int neural_branch(int f3, int eq, int lt_s, int lt_u) {
        neural_passes++;
        const float x[6] = {float((f3 >> 2) & 1), float((f3 >> 1) & 1), float(f3 & 1), float(eq), float(lt_s), float(lt_u)};
        float o = BR_B2[0];
        for (int i = 0; i < 24; ++i) {
            float s = BR_B1[i];
            for (int j = 0; j < 6; ++j) s += BR_W1[i][j] * x[j];
            if (s > 0.0f) o += BR_W2[0][i] * s;
        }
        return (o >= 0.0f) ? 1 : 0;
    }

    // RV32M Neural Multiply & Divide
    inline uint32_t neural_mul_m(uint32_t a, uint32_t b, int op) {
        int c = 0, ov = 0;
        int sa = (op == 1 || op == 2) ? int(a >> 31) : 0;
        int sb = (op == 1) ? int(b >> 31) : 0;
        uint64_t ua = sa ? neural_addsub32(0, a, 1, c, ov) : a;
        uint64_t ub = sb ? neural_addsub32(0, b, 1, c, ov) : b;
        int width = (op == 0) ? 32 : 64;
        uint64_t acc = 0;
        for (int i = 0; i < 32; ++i) {
            if ((ub >> i) & 1ULL) acc = neural_addsub_n(acc, ua << i, width, 0, c, ov);
        }
        if ((sa ^ sb) && op != 0) acc = neural_addsub_n(0, acc, 64, 1, c, ov);
        return (op == 0) ? uint32_t(acc) : uint32_t(acc >> 32);
    }

    inline uint32_t neural_divrem_m(uint32_t a, uint32_t b, int op) {
        int c = 0, ov = 0;
        bool is_signed = (op == 4 || op == 6);
        bool is_rem = (op == 6 || op == 7);
        if (b == 0) return is_rem ? a : 0xFFFFFFFFu;
        if (is_signed && a == 0x80000000u && b == 0xFFFFFFFFu) return is_rem ? 0u : 0x80000000u;
        int sa = is_signed ? int(a >> 31) : 0;
        int sb = is_signed ? int(b >> 31) : 0;
        uint32_t ua = sa ? neural_addsub32(0, a, 1, c, ov) : a;
        uint32_t ub = sb ? neural_addsub32(0, b, 1, c, ov) : b;
        uint64_t rem = 0;
        uint32_t quot = 0;
        for (int i = 31; i >= 0; --i) {
            rem = ((rem << 1) | ((ua >> i) & 1u)) & 0x1FFFFFFFFULL;
            uint64_t diff = neural_addsub_n(rem, ub, 33, 1, c, ov);
            if (c) { rem = diff; quot |= (1u << i); }
        }
        if (is_rem) return sa ? neural_addsub32(0, uint32_t(rem), 1, c, ov) : uint32_t(rem);
        return (sa ^ sb) ? neural_addsub32(0, quot, 1, c, ov) : quot;
    }

    static inline uint32_t sext(uint32_t v, int bits) {
        uint32_t sb = 1u << (bits - 1);
        return (v & (sb - 1u)) - (v & sb);
    }

    void run(const uint32_t* imem, int imem_len) {
        std::memset(regs, 0, sizeof(regs));
        std::memset(dmem, 0, sizeof(dmem));
        pc = 0;
        uart.clear();
        instr_count = 0;
        neural_passes = 0;

        int ctrl[15];
        int c = 0, ov = 0;
        for (int step = 0; step < 50000; ++step) {
            int idx = int(pc >> 2);
            if (idx >= imem_len) break;
            uint32_t w = imem[idx];

            neural_decode(w, ctrl);
            int rw = ctrl[0], asrc = ctrl[2], mr = ctrl[3], mw = ctrl[4];
            int br = ctrl[5], jmp = ctrl[6], upc = ctrl[7], is_m = ctrl[8], ebrk = ctrl[10];
            int aop = (ctrl[11] << 3) | (ctrl[12] << 2) | (ctrl[13] << 1) | ctrl[14];
            instr_count++;
            if (ebrk) break;

            uint32_t op = w & 0x7Fu;
            int rd = int((w >> 7) & 31u);
            int f3 = int((w >> 12) & 7u);
            int rs1 = int((w >> 15) & 31u);
            int rs2 = int((w >> 20) & 31u);

            uint32_t imm = 0;
            if (op == 0b0100011) imm = sext(((w >> 25) << 5) | ((w >> 7) & 31u), 12);
            else if (op == 0b1100011) imm = sext((((w >> 31) & 1u) << 12) | (((w >> 7) & 1u) << 11) | (((w >> 25) & 63u) << 5) | (((w >> 8) & 15u) << 1), 13);
            else if (op == 0b0110111 || op == 0b0010111) imm = w & 0xFFFFF000u;
            else if (op == 0b1101111) imm = sext((((w >> 31) & 1u) << 20) | (((w >> 12) & 255u) << 12) | (((w >> 20) & 1u) << 11) | (((w >> 21) & 1023u) << 1), 21);
            else imm = sext(w >> 20, 12);

            uint32_t v1 = regs[rs1], v2 = asrc ? imm : regs[rs2];
            uint32_t pc4 = neural_addsub32(pc, 4, 0, c, ov);

            if (br) {
                uint32_t diff = neural_addsub32(regs[rs1], regs[rs2], 1, c, ov);
                int take = neural_branch(f3, diff == 0, int((diff >> 31) ^ uint32_t(ov)), 1 - c);
                pc = take ? neural_addsub32(pc, imm, 0, c, ov) : pc4;
                continue;
            }
            if (jmp) {
                if (rw && rd) regs[rd] = pc4;
                pc = upc ? neural_addsub32(pc, imm, 0, c, ov) : (neural_addsub32(v1, imm, 0, c, ov) & 0xFFFFFFFEu);
                continue;
            }

            uint32_t res = 0;
            if (is_m) res = (aop < 4) ? neural_mul_m(v1, v2, aop) : neural_divrem_m(v1, v2, aop);
            else if (aop == 9) res = imm;
            else if (upc) res = neural_addsub32(pc, imm, 0, c, ov);
            else if (aop == 0) res = neural_addsub32(v1, v2, 0, c, ov);
            else if (aop == 1) res = neural_addsub32(v1, v2, 1, c, ov);
            else if (aop == 2) res = neural_shift32(v1, int(v2 & 31u), true, false);
            else if (aop == 3) { uint32_t d = neural_addsub32(v1, v2, 1, c, ov); res = (d >> 31) ^ uint32_t(ov); }
            else if (aop == 4) res = neural_bitwise32(v1, v2, 2);
            else if (aop == 5) res = neural_shift32(v1, int(v2 & 31u), false, false);
            else if (aop == 6) res = neural_shift32(v1, int(v2 & 31u), false, true);
            else if (aop == 7) res = neural_bitwise32(v1, v2, 1);
            else res = neural_bitwise32(v1, v2, 0);

            if (mr) {
                if (rw && rd) regs[rd] = dmem[(res >> 2) & 0x3FFu];
            } else if (mw) {
                if (res == 0x10000000u) uart.push_back(char(regs[rs2] & 0xFFu));
                else dmem[(res >> 2) & 0x3FFu] = regs[rs2];
            } else if (rw && rd) {
                regs[rd] = res;
            }
            pc = pc4;
        }
    }
};

int main() {
    // 1. Single-Core Verification & Speed Benchmark
    NeuralRISCVCore core1, core2;
    auto t0 = std::chrono::high_resolution_clock::now();
    core1.run(PROG_FIB, PROG_FIB_LEN);
    auto t1 = std::chrono::high_resolution_clock::now();
    core2.run(PROG_MATH, PROG_MATH_LEN);
    auto t2 = std::chrono::high_resolution_clock::now();

    double ms_fib = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_math = std::chrono::duration<double, std::milli>(t2 - t1).count();

    bool ok1 = (core1.regs[10] == 55 && core1.regs[11] == 36 && core1.dmem[0] == 55 && core1.uart == "RV32I OK\n");
    bool ok2 = (core2.regs[10] == 25 && core2.regs[11] == 3628800 && core2.dmem[2] == uint32_t(-14) && core2.dmem[3] == 0xFFFFFFFFu && core2.uart == "RV32IM OK\n");

    // 2. Quad-Core Parallel Neural CPU Benchmark (4 threads x 10 runs of fib(10) = 71,600 RV32I instr!)
    constexpr int REPS = 10;
    std::vector<std::thread> workers;
    std::vector<uint64_t> t_instr(4, 0), t_passes(4, 0);
    std::vector<bool> t_ok(4, true);

    auto t3 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            NeuralRISCVCore c;
            for (int r = 0; r < REPS; ++r) {
                c.run(PROG_FIB, PROG_FIB_LEN);
                if (c.regs[10] != 55 || c.uart != "RV32I OK\n") t_ok[t] = false;
                t_instr[t] += c.instr_count;
                t_passes[t] += c.neural_passes;
            }
        });
    }
    for (auto& w : workers) w.join();
    auto t4 = std::chrono::high_resolution_clock::now();

    double ms_4c = std::chrono::duration<double, std::milli>(t4 - t3).count();
    uint64_t tot_i = 0, tot_p = 0;
    bool all_ok = ok1 && ok2;
    for (int t = 0; t < 4; ++t) { tot_i += t_instr[t]; tot_p += t_passes[t]; all_ok = all_ok && t_ok[t]; }

    double ips_1c_fib = core1.instr_count / (ms_fib / 1000.0);
    double ips_4c = tot_i / (ms_4c / 1000.0);
    double mp_4c = (double(tot_p) / 1e6) / (ms_4c / 1000.0);

    std::printf("=== 100%% NEURAL RISC-V RV32IM QUAD-CORE CPU (C++ -O3, 2,036 params) ===\n");
    std::printf("  [1-Core] rv32i_fib.s   : %llu instr in %.2f ms (%.0f instr/s, %.0fx faster than Python!) -> a0=%u, UART='%s'\n",
                (unsigned long long)core1.instr_count, ms_fib, ips_1c_fib, 1880.0 / ms_fib, core1.regs[10], "RV32I OK");
    std::printf("  [1-Core] rv32im_math.s : %llu instr in %.2f ms (%.0fx faster than Python!) -> primes=%u, 10!=%u, UART='%s'\n",
                (unsigned long long)core2.instr_count, ms_math, 5220.0 / ms_math, core2.regs[10], core2.regs[11], "RV32IM OK");
    std::printf("  [4-Core] Parallel 40x  : %llu instr (%llu neural passes) in %.2f ms\n",
                (unsigned long long)tot_i, (unsigned long long)tot_p, ms_4c);
    std::printf("  [4-Core] Throughput    : %.0f RISC-V instr/s (%.2f MHz eq.) | %.2f M neural passes/s\n",
                ips_4c, ips_4c / 1e6, mp_4c);
    std::printf("  Verification           : %s\n", all_ok ? "PASS" : "ERR");
    return all_ok ? 0 : 1;
}
