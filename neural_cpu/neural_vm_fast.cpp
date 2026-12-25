// Native C++ 4-Core Neural VM executing the EXACT trained PyTorch weights (AddSub, Logic, Mux)
// Compiled with: g++ -O3 -march=native -pthread neural_vm_fast.cpp -o neural_vm_fast

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "neural_weights.h"

// Exact GELU activation matching PyTorch's nn.GELU()
static inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

// 1-bit learned AddSub neural forward pass: (a, b, carry_in, mode) -> (out_bit, carry_out)
static inline void neural_addsub_bit(uint8_t a, uint8_t b, uint8_t c, uint8_t m, uint8_t& out_bit, uint8_t& c_out) {
    const float in[4] = {float(a), float(b), float(c), float(m)};
    float h1[32];
    for (int i = 0; i < 32; ++i) {
        const float* w = ADDSUB_W1 + i * 4;
        float s = ADDSUB_B1[i] + w[0] * in[0] + w[1] * in[1] + w[2] * in[2] + w[3] * in[3];
        h1[i] = gelu(s);
    }
    float h2[32];
    for (int i = 0; i < 32; ++i) {
        const float* w = ADDSUB_W2 + i * 32;
        float s = ADDSUB_B2[i];
        for (int j = 0; j < 32; ++j) s += w[j] * h1[j];
        h2[i] = gelu(s);
    }
    float o0 = ADDSUB_B3[0], o1 = ADDSUB_B3[1];
    for (int j = 0; j < 32; ++j) {
        o0 += ADDSUB_W3[j] * h2[j];
        o1 += ADDSUB_W3[32 + j] * h2[j];
    }
    out_bit = (o0 >= 0.0f) ? 1 : 0;
    c_out   = (o1 >= 0.0f) ? 1 : 0;
}

// 1-bit learned Logic neural forward pass: (a, b, op_id) -> out_bit
static inline uint8_t neural_logic_bit(uint8_t a, uint8_t b, uint8_t op_id) {
    const float in[5] = {float(a), float(b), float((op_id >> 2) & 1), float((op_id >> 1) & 1), float(op_id & 1)};
    float h1[40];
    for (int i = 0; i < 40; ++i) {
        const float* w = LOGIC_W1 + i * 5;
        float s = LOGIC_B1[i] + w[0] * in[0] + w[1] * in[1] + w[2] * in[2] + w[3] * in[3] + w[4] * in[4];
        h1[i] = gelu(s);
    }
    float h2[40];
    for (int i = 0; i < 40; ++i) {
        const float* w = LOGIC_W2 + i * 40;
        float s = LOGIC_B2[i];
        for (int j = 0; j < 40; ++j) s += w[j] * h1[j];
        h2[i] = gelu(s);
    }
    float o = LOGIC_B3[0];
    for (int j = 0; j < 40; ++j) o += LOGIC_W3[j] * h2[j];
    return (o >= 0.0f) ? 1 : 0;
}

// 1-bit learned Mux neural forward pass: (cond, if_one, if_zero) -> bit
static inline uint8_t neural_mux_bit(uint8_t cond, uint8_t x1, uint8_t x0) {
    const float in[3] = {float(cond), float(x1), float(x0)};
    float h1[24];
    for (int i = 0; i < 24; ++i) {
        const float* w = MUX_W1 + i * 3;
        h1[i] = gelu(MUX_B1[i] + w[0] * in[0] + w[1] * in[1] + w[2] * in[2]);
    }
    float o = MUX_B2[0];
    for (int j = 0; j < 24; ++j) o += MUX_W2[j] * h1[j];
    return (o >= 0.0f) ? 1 : 0;
}

// 32-bit ripple neural add/sub
static inline uint32_t neural_addsub32(uint32_t a, uint32_t b, uint8_t mode, uint8_t& carry_out) {
    uint32_t res = 0;
    uint8_t carry = 0;
    for (int i = 0; i < 32; ++i) {
        uint8_t ob = 0;
        neural_addsub_bit((a >> i) & 1, (b >> i) & 1, carry, mode, ob, carry);
        res |= (uint32_t(ob) << i);
    }
    carry_out = carry;
    return res;
}

static inline uint32_t neural_logic32(uint32_t a, uint32_t b, uint8_t op_id) {
    uint32_t res = 0;
    for (int i = 0; i < 32; ++i) {
        res |= (uint32_t(neural_logic_bit((a >> i) & 1, (b >> i) & 1, op_id)) << i);
    }
    return res;
}

static inline uint32_t neural_mul32(uint32_t a, uint32_t b) {
    uint32_t acc = 0;
    for (int i = 0; i < 32; ++i) {
        if (((b >> i) & 1) == 0) continue;
        uint32_t partial = 0;
        for (int k = 0; k + i < 32; ++k) {
            uint8_t bit = neural_logic_bit((a >> k) & 1, (b >> i) & 1, 0);
            partial |= (uint32_t(bit) << (k + i));
        }
        uint8_t dummy = 0;
        acc = neural_addsub32(acc, partial, 0, dummy);
    }
    return acc;
}

static inline void neural_divmod32(uint32_t a, uint32_t b, uint32_t& q_out, uint32_t& r_out) {
    uint32_t rem = 0, quot = 0;
    for (int pos = 31; pos >= 0; --pos) {
        rem = (rem << 1) | ((a >> pos) & 1);
        uint8_t borrow = 0;
        uint32_t trial = neural_addsub32(rem, b, 1, borrow);
        uint32_t next_rem = 0;
        for (int k = 0; k < 32; ++k) {
            next_rem |= (uint32_t(neural_mux_bit(borrow, (rem >> k) & 1, (trial >> k) & 1)) << k);
        }
        rem = next_rem;
        uint8_t qbit = neural_mux_bit(borrow, 0, 1);
        quot |= (uint32_t(qbit) << pos);
    }
    q_out = quot;
    r_out = rem;
}

struct Instr {
    std::string op;
    std::vector<std::string> args;
};

struct CoreResult {
    int steps = 0;
    double elapsed_ms = 0.0;
    std::vector<uint32_t> outputs;
    uint8_t screen[16][16] = {{0}};
};

class FastNeuralCore {
public:
    uint32_t regs[8] = {0};
    uint32_t ram[512] = {0};
    uint32_t pc = 0;
    uint32_t sp = 511;
    bool zf = false, lt = false, gt = false;

    uint32_t get_val(const std::string& tok) const {
        if (tok.size() == 2 && tok[0] == 'R' && tok[1] >= '0' && tok[1] <= '7') {
            return regs[tok[1] - '0'];
        }
        return static_cast<uint32_t>(std::stoul(tok));
    }

    int reg_idx(const std::string& tok) const { return tok[1] - '0'; }

    void inc_pc() {
        uint8_t dummy = 0;
        pc = neural_addsub32(pc, 1, 0, dummy);
    }

    CoreResult run(const std::string& source, int max_steps = 20000) {
        for (int i = 0; i < 8; ++i) regs[i] = 0;
        for (int i = 0; i < 512; ++i) ram[i] = 0;
        pc = 0; sp = 511; zf = lt = gt = false;

        std::vector<Instr> prog;
        std::unordered_map<std::string, uint32_t> labels;
        std::istringstream iss(source);
        std::string line;
        while (std::getline(iss, line)) {
            auto semi = line.find(';');
            if (semi != std::string::npos) line = line.substr(0, semi);
            for (char& ch : line) if (ch == ',') ch = ' ';
            std::istringstream lss(line);
            std::string first;
            if (!(lss >> first)) continue;
            if (first.back() == ':') {
                labels[first.substr(0, first.size() - 1)] = static_cast<uint32_t>(prog.size());
                continue;
            }
            Instr ins;
            ins.op = first;
            std::string arg;
            while (lss >> arg) ins.args.push_back(arg);
            prog.push_back(std::move(ins));
        }

        CoreResult res;
        auto t0 = std::chrono::steady_clock::now();

        while (res.steps < max_steps && pc < prog.size()) {
            const auto& ins = prog[pc];
            res.steps++;
            uint8_t dummy = 0;

            if (ins.op == "HALT") {
                break;
            } else if (ins.op == "MOV") {
                regs[reg_idx(ins.args[0])] = get_val(ins.args[1]);
                inc_pc();
            } else if (ins.op == "ADD") {
                regs[reg_idx(ins.args[0])] = neural_addsub32(get_val(ins.args[1]), get_val(ins.args[2]), 0, dummy);
                inc_pc();
            } else if (ins.op == "SUB") {
                regs[reg_idx(ins.args[0])] = neural_addsub32(get_val(ins.args[1]), get_val(ins.args[2]), 1, dummy);
                inc_pc();
            } else if (ins.op == "MUL") {
                regs[reg_idx(ins.args[0])] = neural_mul32(get_val(ins.args[1]), get_val(ins.args[2]));
                inc_pc();
            } else if (ins.op == "MOD") {
                uint32_t q = 0, r = 0;
                neural_divmod32(get_val(ins.args[1]), get_val(ins.args[2]), q, r);
                regs[reg_idx(ins.args[0])] = r;
                inc_pc();
            } else if (ins.op == "AND") {
                regs[reg_idx(ins.args[0])] = neural_logic32(get_val(ins.args[1]), get_val(ins.args[2]), 0);
                inc_pc();
            } else if (ins.op == "XOR") {
                regs[reg_idx(ins.args[0])] = neural_logic32(get_val(ins.args[1]), get_val(ins.args[2]), 2);
                inc_pc();
            } else if (ins.op == "CMP") {
                uint32_t a = get_val(ins.args[0]), b = get_val(ins.args[1]);
                uint8_t b_lt = 0, b_gt = 0;
                neural_addsub32(a, b, 1, b_lt);
                neural_addsub32(b, a, 1, b_gt);
                uint8_t b_eq = neural_logic_bit(b_lt, b_gt, 4);  // NOR(lt, gt)
                lt = (b_lt != 0); gt = (b_gt != 0); zf = (b_eq != 0);
                inc_pc();
            } else if (ins.op == "JMP") {
                pc = labels[ins.args[0]];
            } else if (ins.op == "JZ") {
                if (zf) pc = labels[ins.args[0]]; else inc_pc();
            } else if (ins.op == "JGT") {
                if (gt) pc = labels[ins.args[0]]; else inc_pc();
            } else if (ins.op == "PUSH") {
                ram[sp] = get_val(ins.args[0]);
                sp = neural_addsub32(sp, 1, 1, dummy);
                inc_pc();
            } else if (ins.op == "POP") {
                sp = neural_addsub32(sp, 1, 0, dummy);
                regs[reg_idx(ins.args[0])] = ram[sp];
                inc_pc();
            } else if (ins.op == "CALL") {
                uint32_t ret_pc = neural_addsub32(pc, 1, 0, dummy);
                ram[sp] = ret_pc;
                sp = neural_addsub32(sp, 1, 1, dummy);
                pc = labels[ins.args[0]];
            } else if (ins.op == "RET") {
                sp = neural_addsub32(sp, 1, 0, dummy);
                pc = ram[sp];
            } else if (ins.op == "DRAW") {
                uint32_t x = get_val(ins.args[0]), y = get_val(ins.args[1]), c = get_val(ins.args[2]);
                if (x < 16 && y < 16) res.screen[y][x] = static_cast<uint8_t>(c);
                inc_pc();
            } else if (ins.op == "PRINT") {
                res.outputs.push_back(get_val(ins.args[0]));
                inc_pc();
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }
};

static std::string make_sprite_prog(const std::vector<std::string>& rows) {
    std::ostringstream oss;
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            char ch = rows[y][x];
            int c = (ch == '#') ? 1 : (ch == 'W') ? 2 : (ch == '.') ? 3 : 0;
            if (c) oss << "DRAW " << x << ", " << y << ", " << c << "\n";
        }
    }
    oss << "PRINT 1\nHALT\n";
    return oss.str();
}

int main() {
    const std::string prog_xor = R"(
        MOV R1, 0
    loop_y:
        CMP R1, 15
        JGT done
        MOV R0, 0
    loop_x:
        CMP R0, 15
        JGT next_y
        XOR R2, R0, R1
        AND R3, R2, 1
        CMP R3, 0
        JZ skip_draw
        DRAW R0, R1, 1
    skip_draw:
        ADD R0, R0, 1
        JMP loop_x
    next_y:
        ADD R1, R1, 1
        JMP loop_y
    done:
        PRINT 1
        HALT
    )";

    const std::string prog_rec_fact = R"(
        MOV R0, 10
        CALL fact
        PRINT R1
        HALT
    fact:
        CMP R0, 1
        JGT recurse
        MOV R1, 1
        RET
    recurse:
        PUSH R0
        SUB R0, R0, 1
        CALL fact
        POP R0
        MUL R1, R1, R0
        RET
    )";

    const std::string prog_fib = R"(
        MOV R0, 0
        MOV R1, 1
        MOV R2, 20
    loop:
        CMP R2, 0
        JZ done
        ADD R3, R0, R1
        MOV R0, R1
        MOV R1, R3
        SUB R2, R2, 1
        JMP loop
    done:
        PRINT R0
        HALT
    )";

    const std::string prog_gcd = R"(
        MOV R0, 1071
        MOV R1, 462
    loop:
        CMP R1, 0
        JZ done
        MOD R2, R0, R1
        MOV R0, R1
        MOV R1, R2
        JMP loop
    done:
        PRINT R0
        HALT
    )";

    // Benchmark 1: Same 4-core workload (including 2,293-instruction XOR checkerboard!)
    std::string progs[4] = {prog_rec_fact, prog_fib, prog_xor, prog_gcd};
    CoreResult results[4];

    auto t0 = std::chrono::steady_clock::now();
    std::thread threads[4];
    for (int i = 0; i < 4; ++i) {
        threads[i] = std::thread([&, i]() {
            FastNeuralCore core;
            results[i] = core.run(progs[i]);
        });
    }
    for (int i = 0; i < 4; ++i) threads[i].join();
    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int total_steps = 0;
    for (int i = 0; i < 4; ++i) total_steps += results[i].steps;

    // Verify XOR checkerboard pixels
    int xor_ok = 0;
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
            if (results[2].screen[y][x] == ((x ^ y) & 1)) xor_ok++;

    std::cout << "=== NEURAL VM C++ NATIF (MÊMES POIDS NEURONAUX PYTORCH, 4 THREADS) ===\n\n";
    std::cout << "  Core 0 — Factorielle RÉCURSIVE 10! : " << results[0].outputs[0]
              << " [" << (results[0].outputs[0] == 3628800 ? "OK" : "ERR") << "] | "
              << results[0].steps << " instr en " << results[0].elapsed_ms << " ms\n";
    std::cout << "  Core 1 — Fibonacci F(20)           : " << results[1].outputs[0]
              << " [" << (results[1].outputs[0] == 6765 ? "OK" : "ERR") << "] | "
              << results[1].steps << " instr en " << results[1].elapsed_ms << " ms\n";
    std::cout << "  Core 2 — Damier XOR 16x16          : " << xor_ok << "/256 pixels ["
              << (xor_ok == 256 ? "OK" : "ERR") << "] | "
              << results[2].steps << " instr en " << results[2].elapsed_ms << " ms\n";
    std::cout << "  Core 3 — PGCD(1071, 462)           : " << results[3].outputs[0]
              << " [" << (results[3].outputs[0] == 21 ? "OK" : "ERR") << "] | "
              << results[3].steps << " instr en " << results[3].elapsed_ms << " ms\n\n";

    double ips = total_steps / (wall_ms / 1000.0);
    double speedup = 51290.0 / wall_ms;
    std::cout << "Temps réel 4 cœurs C++ : " << wall_ms << " ms (" << total_steps << " instructions)\n";
    std::cout << "Débit neuronal         : " << static_cast<int>(ips) << " instructions/seconde !\n";
    std::cout << "Accélération vs Python : ~" << static_cast<int>(speedup) << "x plus rapide (51,29 s -> "
              << (wall_ms / 1000.0) << " s) !\n";
    return 0;
}
