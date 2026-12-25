// 100% Neural SIMD GPU (C++ -O3, 4 Parallel Warp Threads)
// Renders 3 full 64x64 RGB24 shaders (12,288 pixels) using ONLY trained neural forward passes
// from our exact PyTorch weights (neural_gpu_weights.h: 244 parameters total).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "neural_gpu_weights.h"

struct RGB {
    uint8_t r, g, b;
};

struct ThreadCounter {
    uint64_t passes = 0;
};

// =============================================================================
// Exact 2-Layer ReLU MLP Neural Logic Cells (from trained PyTorch weights)
// =============================================================================
static inline void neural_adder_cell(int a, int b, int cin, int sub, int& sum, int& cout, ThreadCounter& tc) {
    tc.passes++;
    const float x[4] = {float(a), float(b), float(cin), float(sub)};
    float h[12];
    for (int i = 0; i < 12; ++i) {
        float s = ADD_B1[i] + ADD_W1[i][0] * x[0] + ADD_W1[i][1] * x[1] + ADD_W1[i][2] * x[2] + ADD_W1[i][3] * x[3];
        h[i] = s > 0.0f ? s : 0.0f;
    }
    float o0 = ADD_B2[0], o1 = ADD_B2[1];
    for (int i = 0; i < 12; ++i) {
        o0 += ADD_W2[0][i] * h[i];
        o1 += ADD_W2[1][i] * h[i];
    }
    sum = (o0 >= 0.0f) ? 1 : 0;
    cout = (o1 >= 0.0f) ? 1 : 0;
}

static inline int neural_bitwise_cell(int a, int b, int op1, int op0, ThreadCounter& tc) {
    tc.passes++;
    const float x[4] = {float(a), float(b), float(op1), float(op0)};
    float o = BIT_B2[0];
    for (int i = 0; i < 16; ++i) {
        float s = BIT_B1[i] + BIT_W1[i][0] * x[0] + BIT_W1[i][1] * x[1] + BIT_W1[i][2] * x[2] + BIT_W1[i][3] * x[3];
        if (s > 0.0f) o += BIT_W2[0][i] * s;
    }
    return (o >= 0.0f) ? 1 : 0;
}

static inline int neural_mux_cell(int sel, int in0, int in1, ThreadCounter& tc) {
    tc.passes++;
    const float x[3] = {float(sel), float(in0), float(in1)};
    float o = MUX_B2[0];
    for (int i = 0; i < 12; ++i) {
        float s = MUX_B1[i] + MUX_W1[i][0] * x[0] + MUX_W1[i][1] * x[1] + MUX_W1[i][2] * x[2];
        if (s > 0.0f) o += MUX_W2[0][i] * s;
    }
    return (o >= 0.0f) ? 1 : 0;
}

// =============================================================================
// N-bit Neural Pixel ALU Primitives
// =============================================================================
static inline uint32_t neural_addsub(uint32_t a, uint32_t b, int bits, int sub, int& cout_out, ThreadCounter& tc) {
    int cin = sub ? 1 : 0;
    uint32_t res = 0;
    for (int i = 0; i < bits; ++i) {
        int s = 0;
        neural_adder_cell((a >> i) & 1, (b >> i) & 1, cin, sub, s, cin, tc);
        res |= (uint32_t(s) << i);
    }
    cout_out = cin;
    return res & ((1u << bits) - 1u);
}

static inline uint32_t neural_bitwise(uint32_t a, uint32_t b, int bits, int op, ThreadCounter& tc) {
    int op1 = (op >> 1) & 1, op0 = op & 1;
    uint32_t res = 0;
    for (int i = 0; i < bits; ++i) {
        int bit = neural_bitwise_cell((a >> i) & 1, (b >> i) & 1, op1, op0, tc);
        res |= (uint32_t(bit) << i);
    }
    return res;
}

static inline uint8_t neural_mux8(int sel, uint8_t in0, uint8_t in1, ThreadCounter& tc) {
    uint8_t res = 0;
    for (int i = 0; i < 8; ++i) {
        int bit = neural_mux_cell(sel, (in0 >> i) & 1, (in1 >> i) & 1, tc);
        res |= uint8_t(bit << i);
    }
    return res;
}

static inline RGB neural_mux_rgb(int sel, RGB c0, RGB c1, ThreadCounter& tc) {
    return {
        neural_mux8(sel, c0.r, c1.r, tc),
        neural_mux8(sel, c0.g, c1.g, tc),
        neural_mux8(sel, c0.b, c1.b, tc),
    };
}

static inline uint32_t neural_abs_diff8(uint32_t a, uint32_t b, ThreadCounter& tc) {
    int cout = 0;
    uint32_t diff_ab = neural_addsub(a, b, 8, 1, cout, tc);
    uint32_t diff_ba = neural_addsub(b, a, 8, 1, cout, tc);
    // Re-check a < b via borrow (cout==0 on a-b)
    int cout_ab = 0;
    neural_addsub(a, b, 8, 1, cout_ab, tc);
    int a_lt_b = 1 - cout_ab;
    return neural_mux8(a_lt_b, uint8_t(diff_ab), uint8_t(diff_ba), tc);
}

static inline uint32_t neural_mul_u6x6(uint32_t a, uint32_t b, ThreadCounter& tc) {
    uint32_t acc = 0;
    int cout = 0;
    for (int i = 0; i < 6; ++i) {
        if ((b >> i) & 1u) {
            acc = neural_addsub(acc, a << i, 12, 0, cout, tc);
        }
    }
    return acc;
}

static inline int neural_lt_u12(uint32_t a, uint32_t b, ThreadCounter& tc) {
    int cout = 0;
    neural_addsub(a, b, 12, 1, cout, tc);
    return 1 - cout;  // borrow iff a < b
}

// =============================================================================
// 3 Neural Pixel Shaders (64x64 RGB24) + Exact Mathematical Oracles
// =============================================================================
static constexpr int W = 64;
static constexpr int H = 64;

static inline RGB shader_xor_neural(int x, int y, ThreadCounter& tc) {
    int cout = 0;
    uint32_t r = (neural_bitwise(x, y, 6, 2, tc) << 2) & 0xFF;
    uint32_t g = (neural_addsub(x, y, 7, 0, cout, tc) << 1) & 0xFF;
    uint32_t b = (neural_bitwise(x, y, 6, 0, tc) << 2) & 0xFF;
    return {uint8_t(r), uint8_t(g), uint8_t(b)};
}

static inline RGB shader_xor_ref(int x, int y) {
    return {uint8_t(((x ^ y) << 2) & 0xFF), uint8_t(((x + y) << 1) & 0xFF), uint8_t(((x & y) << 2) & 0xFF)};
}

static inline RGB shader_geo_neural(int x, int y, ThreadCounter& tc) {
    int cout = 0;
    uint32_t dx = neural_abs_diff8(x, 32, tc);
    uint32_t dy = neural_abs_diff8(y, 32, tc);
    uint32_t dx2 = neural_mul_u6x6(dx, dx, tc);
    uint32_t dy2 = neural_mul_u6x6(dy, dy, tc);
    uint32_t d2 = neural_addsub(dx2, dy2, 12, 0, cout, tc);

    int in_sun = neural_lt_u12(d2, 169, tc);      // r < 13
    int lt_out = neural_lt_u12(d2, 484, tc);      // r < 22
    int lt_in  = neural_lt_u12(d2, 361, tc);      // r < 19
    int in_ring = neural_bitwise_cell(lt_out, 1 - lt_in, 0, 0, tc);  // AND

    // Sky twilight gradient
    uint32_t bg_b = neural_addsub(48, (y << 1), 8, 0, cout, tc);
    uint32_t bg_g = neural_addsub(18, y, 8, 0, cout, tc);
    RGB bg   = {16, uint8_t(bg_g), uint8_t(bg_b)};
    RGB ring = {32, 232, 255};
    RGB sun  = {255, 208, 48};

    RGB c = neural_mux_rgb(in_ring, bg, ring, tc);
    return neural_mux_rgb(in_sun, c, sun, tc);
}

static inline RGB shader_geo_ref(int x, int y) {
    int dx = x >= 32 ? (x - 32) : (32 - x);
    int dy = y >= 32 ? (y - 32) : (32 - y);
    int d2 = dx * dx + dy * dy;
    if (d2 < 169) return {255, 208, 48};
    if (d2 >= 361 && d2 < 484) return {32, 232, 255};
    return {16, uint8_t((18 + y) & 0xFF), uint8_t((48 + (y << 1)) & 0xFF)};
}

static inline RGB shader_checker_neural(int x, int y, ThreadCounter& tc) {
    int cout = 0;
    int tile = neural_bitwise_cell((x >> 3) & 1, (y >> 3) & 1, 1, 0, tc);  // XOR
    uint32_t dx = neural_abs_diff8(x, 32, tc);
    uint32_t dy = neural_abs_diff8(y, 32, tc);
    uint32_t manh = neural_addsub(dx, dy, 8, 0, cout, tc);
    uint32_t shade = neural_addsub(240, (manh << 1), 8, 1, cout, tc);
    RGB c0 = {uint8_t(shade), uint8_t(shade >> 1), 40};
    RGB c1 = {30, uint8_t(shade >> 1), uint8_t(shade)};
    return neural_mux_rgb(tile, c0, c1, tc);
}

static inline RGB shader_checker_ref(int x, int y) {
    int tile = ((x >> 3) ^ (y >> 3)) & 1;
    int dx = x >= 32 ? (x - 32) : (32 - x);
    int dy = y >= 32 ? (y - 32) : (32 - y);
    uint8_t shade = uint8_t((240 - ((dx + dy) << 1)) & 0xFF);
    return tile ? RGB{30, uint8_t(shade >> 1), shade} : RGB{shade, uint8_t(shade >> 1), 40};
}

// =============================================================================
// Multi-Threaded Warp Renderer + PPM Writer
// =============================================================================
template <typename ShaderFn>
static uint64_t render_frame(std::vector<RGB>& fb, int num_threads, ShaderFn shader) {
    std::vector<std::thread> workers;
    std::vector<ThreadCounter> counters(num_threads);
    int rows_per_thread = H / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        int y0 = t * rows_per_thread;
        int y1 = (t == num_threads - 1) ? H : (y0 + rows_per_thread);
        workers.emplace_back([&, t, y0, y1]() {
            ThreadCounter local;
            for (int y = y0; y < y1; ++y) {
                for (int x = 0; x < W; ++x) {
                    fb[y * W + x] = shader(x, y, local);
                }
            }
            counters[t] = local;
        });
    }
    for (auto& w : workers) w.join();

    uint64_t total_passes = 0;
    for (const auto& c : counters) total_passes += c.passes;
    return total_passes;
}

static void save_ppm(const std::string& path, const std::vector<RGB>& fb) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << W << " " << H << "\n255\n";
    f.write(reinterpret_cast<const char*>(fb.data()), fb.size() * sizeof(RGB));
}

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : ".";
    std::vector<RGB> fb0(W * H), fb1(W * H), fb2(W * H);

    // 1. Single-thread baseline on all 3 shaders (12,288 pixels)
    auto t0 = std::chrono::high_resolution_clock::now();
    uint64_t p0 = render_frame(fb0, 1, shader_xor_neural);
    uint64_t p1 = render_frame(fb1, 1, shader_geo_neural);
    uint64_t p2 = render_frame(fb2, 1, shader_checker_neural);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_1t = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 2. 4-thread parallel Warp execution on all 3 shaders (12,288 pixels)
    auto t2 = std::chrono::high_resolution_clock::now();
    p0 = render_frame(fb0, 4, shader_xor_neural);
    p1 = render_frame(fb1, 4, shader_geo_neural);
    p2 = render_frame(fb2, 4, shader_checker_neural);
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_4t = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // 3. Bit-exact verification of ALL 12,288 pixels (36,864 RGB channels)
    int errors = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGB r0 = shader_xor_ref(x, y);
            RGB r1 = shader_geo_ref(x, y);
            RGB r2 = shader_checker_ref(x, y);
            const RGB& a0 = fb0[y * W + x];
            const RGB& a1 = fb1[y * W + x];
            const RGB& a2 = fb2[y * W + x];
            if (a0.r != r0.r || a0.g != r0.g || a0.b != r0.b) errors++;
            if (a1.r != r1.r || a1.g != r1.g || a1.b != r1.b) errors++;
            if (a2.r != r2.r || a2.g != r2.g || a2.b != r2.b) errors++;
        }
    }

    save_ppm(out_dir + "/frame_xor_fractal.ppm", fb0);
    save_ppm(out_dir + "/frame_geometry_2d.ppm", fb1);
    save_ppm(out_dir + "/frame_checker_light.ppm", fb2);

    uint64_t total_passes = p0 + p1 + p2;
    double px_per_sec = (3.0 * W * H) / (ms_4t / 1000.0);
    double fps = 3.0 / (ms_4t / 1000.0);
    double mpasses_per_sec = (double(total_passes) / 1e6) / (ms_4t / 1000.0);

    std::printf("=== 100%% NEURAL SIMD GPU (C++ -O3, 244 trained params) ===\n");
    std::printf("  Resolution       : 3 x (64x64 RGB24) = 12,288 pixels (36,864 channels)\n");
    std::printf("  Neural passes    : %llu forward passes (XOR=%llu, Geo2D=%llu, Checker=%llu)\n",
                (unsigned long long)total_passes,
                (unsigned long long)p0, (unsigned long long)p1, (unsigned long long)p2);
    std::printf("  1-Thread time    : %.2f ms\n", ms_1t);
    std::printf("  4-Thread time    : %.2f ms (%.2fx speedup)\n", ms_4t, ms_1t / ms_4t);
    std::printf("  Throughput (4T)  : %.0f pixels/s | %.1f FPS (64x64) | %.2f M neural passes/s\n",
                px_per_sec, fps, mpasses_per_sec);
    std::printf("  Verification     : %d/12288 pixels bit-exact (%s)\n",
                12288 - errors, errors == 0 ? "PASS" : "ERR");

    return errors == 0 ? 0 : 1;
}
