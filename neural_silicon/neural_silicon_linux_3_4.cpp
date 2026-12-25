// ============================================================================
// NEURAL SILICON 3/4 — FULL CONTROL + DATAPATH INT8 NEURAL RV32IMA SoC
//                      BOOTING OFFICIAL LINUX 6.5.12 + BUSYBOX
//
// EVERY control & datapath block runs on trained multiplier-free INT8 neurons
// (ZERO float, ZERO lookup tables, W2 in {-2,-1,0,+1,+2}, zero int8 overflow):
//   1. DEC_I8 : 12-bit RV32IMA+Zicsr Instruction Decoder (16 wires, 4096/4096)
//   2. FA_I8  : 32-bit Adder/Subtractor/CMP/PC/AGU + RV32M (4->6->2, 16/16)
//   3. BW_I8  : 32-bit Parallel AND/OR/XOR + EQ Reduction (4->5->1, 16/16)
//   4. MX_I8  : 5-Stage 32-bit Barrel Shifter & Mux Bank (3->4->1, 8/8)
//   5. BR_I8  : RISC-V Conditional Branch Unit (6->H->1, 64/64)
//   6. DFF_I8 : 32-bit Synchronous Register File Flip-Flops (3->H->1, 8/8)
//
// Build (native):   g++ -O3 -march=native -std=c++17 neural_silicon/neural_silicon_linux_3_4.cpp -o /tmp/neural_lx34
// Build (CI port.): g++ -O3 -std=c++17 neural_silicon/neural_silicon_linux_3_4.cpp -o /tmp/neural_lx34
// ============================================================================

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <string>
#include <vector>

#if defined(__AVX512BW__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#include "neural_silicon_int8_weights.h"

// ============================================================================
// 1. MULTIPLIER-FREE INT8 SIMD NEURAL SILICON PRIMITIVES
// ============================================================================

static inline void accum_w2_i16(int& acc, int w, int hv) {
    if      (w ==  1) acc += hv;
    else if (w == -1) acc -= hv;
    else if (w ==  2) acc += hv + hv;
    else if (w == -2) acc -= hv + hv;
}

#if defined(__AVX512BW__)
static inline __m512i v64_accum_w2(__m512i acc, int8_t w, __m512i z) {
    if      (w ==  1) return _mm512_add_epi8(acc, z);
    else if (w == -1) return _mm512_sub_epi8(acc, z);
    else if (w ==  2) return _mm512_add_epi8(_mm512_add_epi8(acc, z), z);
    else if (w == -2) return _mm512_sub_epi8(_mm512_sub_epi8(acc, z), z);
    return acc;
}
#elif defined(__SSE2__)
static inline __m128i sse_mask16(uint32_t m) {
    const __m128i bit_pos = _mm_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, int8_t(0x80),
        1, 2, 4, 8, 16, 32, 64, int8_t(0x80));
    __m128i lo = _mm_set1_epi8(int8_t(m & 0xFFu));
    __m128i hi = _mm_set1_epi8(int8_t((m >> 8) & 0xFFu));
    __m128i sh = _mm_unpacklo_epi64(lo, hi);
    return _mm_cmpeq_epi8(_mm_and_si128(sh, bit_pos), bit_pos);
}

static inline __m128i sse_accum_w2(__m128i acc, int8_t w, __m128i z) {
    if      (w ==  1) return _mm_add_epi8(acc, z);
    else if (w == -1) return _mm_sub_epi8(acc, z);
    else if (w ==  2) return _mm_add_epi8(_mm_add_epi8(acc, z), z);
    else if (w == -2) return _mm_sub_epi8(_mm_sub_epi8(acc, z), z);
    return acc;
}

static inline uint32_t sse_ge_zero_mask16(__m128i v) {
    return uint32_t((~_mm_movemask_epi8(v)) & 0xFFFF);
}
#endif

#if defined(__SSE2__)
static inline __m128i sse_relu_epi8(__m128i x, __m128i zero) {
    return _mm_andnot_si128(_mm_cmpgt_epi8(zero, x), x);
}
#endif

struct NeuralSiliconALU {
    // Per-block neural forward-pass counters
    uint64_t dec_ops = 0;
    uint64_t fa_ops  = 0;
    uint64_t bw_ops  = 0;
    uint64_t mx_ops  = 0;
    uint64_t br_ops  = 0;
    uint64_t dff_ops = 0;
    uint64_t mismatches = 0;
    bool verify = true;

#if defined(__SSE2__)
    // Pre-transposed 6-neuron XMM registers for branchless FA_I8 (zero stack spill!)
    __m128i fa_b1, fa_w0, fa_w1, fa_w2, fa_w3, zero128;
#endif

    NeuralSiliconALU() {
#if defined(__SSE2__)
        auto mk6 = [](int v0, int v1, int v2, int v3, int v4, int v5) {
            return _mm_setr_epi16(
                int16_t(v0), int16_t(v1), int16_t(v2), int16_t(v3),
                int16_t(v4), int16_t(v5), 0, 0);
        };
        fa_b1 = mk6(FA_I8_B1[0], FA_I8_B1[1], FA_I8_B1[2], FA_I8_B1[3], FA_I8_B1[4], FA_I8_B1[5]);
        fa_w0 = mk6(FA_I8_W1[0][0], FA_I8_W1[1][0], FA_I8_W1[2][0], FA_I8_W1[3][0], FA_I8_W1[4][0], FA_I8_W1[5][0]);
        fa_w1 = mk6(FA_I8_W1[0][1], FA_I8_W1[1][1], FA_I8_W1[2][1], FA_I8_W1[3][1], FA_I8_W1[4][1], FA_I8_W1[5][1]);
        fa_w2 = mk6(FA_I8_W1[0][2], FA_I8_W1[1][2], FA_I8_W1[2][2], FA_I8_W1[3][2], FA_I8_W1[4][2], FA_I8_W1[5][2]);
        fa_w3 = mk6(FA_I8_W1[0][3], FA_I8_W1[1][3], FA_I8_W1[2][3], FA_I8_W1[3][3], FA_I8_W1[4][3], FA_I8_W1[5][3]);
        zero128 = _mm_setzero_si128();
#endif
    }

    // ------------------------------------------------------------------------
    // Block 1: FA_I8 (4 -> 6 -> 2, 44p) — Branchless XMM register forward pass
    // ------------------------------------------------------------------------
    inline void fa_1bit(uint32_t a, uint32_t b, uint32_t cin, uint32_t sub,
                        uint32_t& sum, uint32_t& cout) const {
#if defined(__SSE2__)
        // Physical word-line AND gating: V_in & G (zero branches!)
        __m128i ma = _mm_set1_epi16(int16_t(-int32_t(a)));
        __m128i mb = _mm_set1_epi16(int16_t(-int32_t(b)));
        __m128i mc = _mm_set1_epi16(int16_t(-int32_t(cin)));
        __m128i ms = _mm_set1_epi16(int16_t(-int32_t(sub)));
        __m128i z = fa_b1;
        z = _mm_add_epi16(z, _mm_and_si128(fa_w0, ma));
        z = _mm_add_epi16(z, _mm_and_si128(fa_w1, mb));
        z = _mm_add_epi16(z, _mm_and_si128(fa_w2, mc));
        z = _mm_add_epi16(z, _mm_and_si128(fa_w3, ms));
        z = _mm_max_epi16(z, zero128);
        // Multiplier-free W2 accumulation directly from XMM lanes (no stack store!)
        int h0 = int16_t(_mm_extract_epi16(z, 0));
        int h1 = int16_t(_mm_extract_epi16(z, 1));
        int h2 = int16_t(_mm_extract_epi16(z, 2));
        int h3 = int16_t(_mm_extract_epi16(z, 3));
        int h4 = int16_t(_mm_extract_epi16(z, 4));
        int h5 = int16_t(_mm_extract_epi16(z, 5));
        int o0 = FA_I8_B2[0];
        int o1 = FA_I8_B2[1];
        accum_w2_i16(o0, FA_I8_W2[0][0], h0); accum_w2_i16(o1, FA_I8_W2[1][0], h0);
        accum_w2_i16(o0, FA_I8_W2[0][1], h1); accum_w2_i16(o1, FA_I8_W2[1][1], h1);
        accum_w2_i16(o0, FA_I8_W2[0][2], h2); accum_w2_i16(o1, FA_I8_W2[1][2], h2);
        accum_w2_i16(o0, FA_I8_W2[0][3], h3); accum_w2_i16(o1, FA_I8_W2[1][3], h3);
        accum_w2_i16(o0, FA_I8_W2[0][4], h4); accum_w2_i16(o1, FA_I8_W2[1][4], h4);
        accum_w2_i16(o0, FA_I8_W2[0][5], h5); accum_w2_i16(o1, FA_I8_W2[1][5], h5);
        sum  = uint32_t(o0 >= 0);
        cout = uint32_t(o1 >= 0);
#else
        int ma = -int(a), mb = -int(b), mc = -int(cin), ms = -int(sub);
        int o0 = FA_I8_B2[0], o1 = FA_I8_B2[1];
        for (int h = 0; h < FA_I8_H; ++h) {
            int z = FA_I8_B1[h]
                  + (FA_I8_W1[h][0] & ma)
                  + (FA_I8_W1[h][1] & mb)
                  + (FA_I8_W1[h][2] & mc)
                  + (FA_I8_W1[h][3] & ms);
            if (z < 0) z = 0;
            accum_w2_i16(o0, FA_I8_W2[0][h], z);
            accum_w2_i16(o1, FA_I8_W2[1][h], z);
        }
        sum  = uint32_t(o0 >= 0);
        cout = uint32_t(o1 >= 0);
#endif
    }

    // 32-bit ripple-carry Neural ADD / SUB with carry-in, carry-out, and signed overflow
    inline uint32_t add_sub32_flags(uint32_t a, uint32_t b, bool is_sub, uint32_t cin_init,
                                    uint32_t& cout_out, uint32_t& ov_out) {
        uint32_t carry = cin_init & 1u;
        uint32_t sub = is_sub ? 1u : 0u;
        uint32_t res = 0;
        uint32_t c_msb = 0;
        for (int i = 0; i < 32; ++i) {
            if (i == 31) c_msb = carry;
            uint32_t s, c;
            fa_1bit((a >> i) & 1u, (b >> i) & 1u, carry, sub, s, c);
            res |= (s << i);
            carry = c;
        }
        cout_out = carry;
        ov_out = c_msb ^ carry;
        fa_ops++;
        if (verify) {
            uint32_t be = is_sub ? ~b : b;
            uint64_t ref64 = uint64_t(a) + uint64_t(be) + uint64_t(cin_init & 1u);
            uint32_t ref_res = uint32_t(ref64);
            uint32_t ref_co = uint32_t(ref64 >> 32) & 1u;
            uint32_t ref_ov = (((a ^ ref_res) & (be ^ ref_res)) >> 31) & 1u;
            if (res != ref_res || cout_out != ref_co || ov_out != ref_ov) mismatches++;
        }
        return res;
    }

    inline uint32_t add_sub32(uint32_t a, uint32_t b, bool is_sub) {
        uint32_t co = 0, ov = 0;
        return add_sub32_flags(a, b, is_sub, is_sub ? 1u : 0u, co, ov);
    }

    // ------------------------------------------------------------------------
    // Block 2: BW_I8 (4 -> 5 -> 1, 31p) — 32 parallel bits!
    //   op1=0,op0=0 -> AND; op1=0,op0=1 -> OR; op1=1,op0=0 -> XOR
    // ------------------------------------------------------------------------
    inline uint32_t bitwise32(uint32_t a, uint32_t b, int op0, int op1) {
        uint32_t res = 0;
#if defined(__AVX512BW__)
        __m512i out = _mm512_set1_epi8(BW_I8_B2[0]);
        __mmask64 am = __mmask64(a);
        __mmask64 bm = __mmask64(b);
        __mmask64 o0m = op0 ? ~__mmask64(0) : __mmask64(0);
        __mmask64 o1m = op1 ? ~__mmask64(0) : __mmask64(0);
        __m512i z0 = _mm512_setzero_si512();
        for (int h = 0; h < BW_I8_H; ++h) {
            __m512i z = _mm512_set1_epi8(BW_I8_B1[h]);
            if (BW_I8_W1[h][0]) z = _mm512_mask_add_epi8(z, am,  z, _mm512_set1_epi8(BW_I8_W1[h][0]));
            if (BW_I8_W1[h][1]) z = _mm512_mask_add_epi8(z, bm,  z, _mm512_set1_epi8(BW_I8_W1[h][1]));
            if (BW_I8_W1[h][2]) z = _mm512_mask_add_epi8(z, o0m, z, _mm512_set1_epi8(BW_I8_W1[h][2]));
            if (BW_I8_W1[h][3]) z = _mm512_mask_add_epi8(z, o1m, z, _mm512_set1_epi8(BW_I8_W1[h][3]));
            z = _mm512_max_epi8(z, z0);
            out = v64_accum_w2(out, BW_I8_W2[0][h], z);
        }
        res = uint32_t(_mm512_cmpge_epi8_mask(out, z0));
#elif defined(__SSE2__)
        __m128i am0 = sse_mask16(a & 0xFFFFu), am1 = sse_mask16(a >> 16);
        __m128i bm0 = sse_mask16(b & 0xFFFFu), bm1 = sse_mask16(b >> 16);
        __m128i o0m = _mm_set1_epi8(op0 ? int8_t(-1) : 0);
        __m128i o1m = _mm_set1_epi8(op1 ? int8_t(-1) : 0);
        __m128i out0 = _mm_set1_epi8(BW_I8_B2[0]);
        __m128i out1 = out0;
        for (int h = 0; h < BW_I8_H; ++h) {
            __m128i base = _mm_set1_epi8(BW_I8_B1[h]);
            __m128i w0 = _mm_set1_epi8(BW_I8_W1[h][0]);
            __m128i w1 = _mm_set1_epi8(BW_I8_W1[h][1]);
            __m128i w2 = _mm_and_si128(_mm_set1_epi8(BW_I8_W1[h][2]), o0m);
            __m128i w3 = _mm_and_si128(_mm_set1_epi8(BW_I8_W1[h][3]), o1m);
            __m128i common = _mm_add_epi8(_mm_add_epi8(base, w2), w3);
            __m128i z0 = _mm_add_epi8(_mm_add_epi8(common, _mm_and_si128(w0, am0)), _mm_and_si128(w1, bm0));
            __m128i z1 = _mm_add_epi8(_mm_add_epi8(common, _mm_and_si128(w0, am1)), _mm_and_si128(w1, bm1));
            z0 = sse_relu_epi8(z0, zero128);
            z1 = sse_relu_epi8(z1, zero128);
            out0 = sse_accum_w2(out0, BW_I8_W2[0][h], z0);
            out1 = sse_accum_w2(out1, BW_I8_W2[0][h], z1);
        }
        res = sse_ge_zero_mask16(out0) | (sse_ge_zero_mask16(out1) << 16);
#else
        int mo0 = -op0, mo1 = -op1;
        for (int i = 0; i < 32; ++i) {
            int ma = -int((a >> i) & 1u), mb = -int((b >> i) & 1u);
            int out = BW_I8_B2[0];
            for (int h = 0; h < BW_I8_H; ++h) {
                int z = BW_I8_B1[h]
                      + (BW_I8_W1[h][0] & ma) + (BW_I8_W1[h][1] & mb)
                      + (BW_I8_W1[h][2] & mo0) + (BW_I8_W1[h][3] & mo1);
                if (z < 0) z = 0;
                accum_w2_i16(out, BW_I8_W2[0][h], z);
            }
            if (out >= 0) res |= (1u << i);
        }
#endif
        bw_ops++;
        if (verify) {
            uint32_t ref = (op1 == 0 && op0 == 0) ? (a & b)
                         : (op1 == 0 && op0 == 1) ? (a | b)
                         : (op1 == 1 && op0 == 0) ? (a ^ b)
                         : ~(a & b);
            if (res != ref) mismatches++;
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // Block 3: MX_I8 (3 -> 4 -> 1, 21p) — 32 parallel 2:1 mux cells!
    //   out = sel ? b : a (per bit)
    // ------------------------------------------------------------------------
    inline uint32_t mux32(uint32_t sel_mask, uint32_t a, uint32_t b) {
        uint32_t res = 0;
#if defined(__AVX512BW__)
        __m512i out = _mm512_set1_epi8(MX_I8_B2[0]);
        __mmask64 sm = __mmask64(sel_mask);
        __mmask64 am = __mmask64(a);
        __mmask64 bm = __mmask64(b);
        __m512i z0 = _mm512_setzero_si512();
        for (int h = 0; h < MX_I8_H; ++h) {
            __m512i z = _mm512_set1_epi8(MX_I8_B1[h]);
            if (MX_I8_W1[h][0]) z = _mm512_mask_add_epi8(z, sm, z, _mm512_set1_epi8(MX_I8_W1[h][0]));
            if (MX_I8_W1[h][1]) z = _mm512_mask_add_epi8(z, am, z, _mm512_set1_epi8(MX_I8_W1[h][1]));
            if (MX_I8_W1[h][2]) z = _mm512_mask_add_epi8(z, bm, z, _mm512_set1_epi8(MX_I8_W1[h][2]));
            z = _mm512_max_epi8(z, z0);
            out = v64_accum_w2(out, MX_I8_W2[0][h], z);
        }
        res = uint32_t(_mm512_cmpge_epi8_mask(out, z0));
#elif defined(__SSE2__)
        __m128i sm0 = sse_mask16(sel_mask & 0xFFFFu), sm1 = sse_mask16(sel_mask >> 16);
        __m128i am0 = sse_mask16(a & 0xFFFFu),        am1 = sse_mask16(a >> 16);
        __m128i bm0 = sse_mask16(b & 0xFFFFu),        bm1 = sse_mask16(b >> 16);
        __m128i out0 = _mm_set1_epi8(MX_I8_B2[0]);
        __m128i out1 = out0;
        for (int h = 0; h < MX_I8_H; ++h) {
            __m128i base = _mm_set1_epi8(MX_I8_B1[h]);
            __m128i ws = _mm_set1_epi8(MX_I8_W1[h][0]);
            __m128i wa = _mm_set1_epi8(MX_I8_W1[h][1]);
            __m128i wb = _mm_set1_epi8(MX_I8_W1[h][2]);
            __m128i z0 = _mm_add_epi8(_mm_add_epi8(_mm_add_epi8(base, _mm_and_si128(ws, sm0)),
                                      _mm_and_si128(wa, am0)), _mm_and_si128(wb, bm0));
            __m128i z1 = _mm_add_epi8(_mm_add_epi8(_mm_add_epi8(base, _mm_and_si128(ws, sm1)),
                                      _mm_and_si128(wa, am1)), _mm_and_si128(wb, bm1));
            z0 = sse_relu_epi8(z0, zero128);
            z1 = sse_relu_epi8(z1, zero128);
            out0 = sse_accum_w2(out0, MX_I8_W2[0][h], z0);
            out1 = sse_accum_w2(out1, MX_I8_W2[0][h], z1);
        }
        res = sse_ge_zero_mask16(out0) | (sse_ge_zero_mask16(out1) << 16);
#else
        for (int i = 0; i < 32; ++i) {
            int ms = -int((sel_mask >> i) & 1u);
            int ma = -int((a >> i) & 1u);
            int mb = -int((b >> i) & 1u);
            int out = MX_I8_B2[0];
            for (int h = 0; h < MX_I8_H; ++h) {
                int z = MX_I8_B1[h]
                      + (MX_I8_W1[h][0] & ms) + (MX_I8_W1[h][1] & ma) + (MX_I8_W1[h][2] & mb);
                if (z < 0) z = 0;
                accum_w2_i16(out, MX_I8_W2[0][h], z);
            }
            if (out >= 0) res |= (1u << i);
        }
#endif
        mx_ops++;
        if (verify) {
            uint32_t ref = (a & ~sel_mask) | (b & sel_mask);
            if (res != ref) mismatches++;
        }
        return res;
    }

    // 5-stage 32-bit Neural Barrel Shifter (160 MX_I8 cells)
    inline uint32_t shift32(uint32_t val, uint32_t shamt, bool left, bool arith) {
        uint32_t cur = val;
        uint32_t fill = (!left && arith && (val & 0x80000000u)) ? 0xFFFFFFFFu : 0u;
        for (int st = 0; st < 5; ++st) {
            uint32_t sel_mask = ((shamt >> st) & 1u) ? 0xFFFFFFFFu : 0u;
            int step = 1 << st;
            uint32_t shifted = left ? (cur << step) : ((cur >> step) | (fill << (32 - step)));
            cur = mux32(sel_mask, cur, shifted);
        }
        return cur;
    }

    // Hardware neural equality detector (diff == 0) via BW_I8 OR-reduction tree
    inline uint32_t is_zero32(uint32_t diff) {
        uint32_t t = diff;
        t = bitwise32(t, t >> 16, 1, 0); // OR
        t = bitwise32(t, t >> 8,  1, 0);
        t = bitwise32(t, t >> 4,  1, 0);
        t = bitwise32(t, t >> 2,  1, 0);
        t = bitwise32(t, t >> 1,  1, 0);
        return (t & 1u) ^ 1u;
    }

    // ------------------------------------------------------------------------
    // Block 4: DFF_I8 (3 -> H -> 1) — 32 parallel synchronous D flip-flops!
    //   q_next = we ? d : q_prev
    // ------------------------------------------------------------------------
    inline uint32_t dff32(uint32_t we_bit, uint32_t q_prev, uint32_t d) {
        uint32_t res = 0;
#if defined(__AVX512BW__)
        __m512i out = _mm512_set1_epi8(DFF_I8_B2[0]);
        __mmask64 wm = we_bit ? ~__mmask64(0) : __mmask64(0);
        __mmask64 qm = __mmask64(q_prev);
        __mmask64 dm = __mmask64(d);
        __m512i z0 = _mm512_setzero_si512();
        for (int h = 0; h < DFF_I8_H; ++h) {
            __m512i z = _mm512_set1_epi8(DFF_I8_B1[h]);
            if (DFF_I8_W1[h][0]) z = _mm512_mask_add_epi8(z, wm, z, _mm512_set1_epi8(DFF_I8_W1[h][0]));
            if (DFF_I8_W1[h][1]) z = _mm512_mask_add_epi8(z, qm, z, _mm512_set1_epi8(DFF_I8_W1[h][1]));
            if (DFF_I8_W1[h][2]) z = _mm512_mask_add_epi8(z, dm, z, _mm512_set1_epi8(DFF_I8_W1[h][2]));
            z = _mm512_max_epi8(z, z0);
            out = v64_accum_w2(out, DFF_I8_W2[0][h], z);
        }
        res = uint32_t(_mm512_cmpge_epi8_mask(out, z0));
#elif defined(__SSE2__)
        __m128i wm  = _mm_set1_epi8(we_bit ? int8_t(-1) : 0);
        __m128i qm0 = sse_mask16(q_prev & 0xFFFFu), qm1 = sse_mask16(q_prev >> 16);
        __m128i dm0 = sse_mask16(d & 0xFFFFu),      dm1 = sse_mask16(d >> 16);
        __m128i out0 = _mm_set1_epi8(DFF_I8_B2[0]);
        __m128i out1 = out0;
        for (int h = 0; h < DFF_I8_H; ++h) {
            __m128i common = _mm_add_epi8(_mm_set1_epi8(DFF_I8_B1[h]),
                                          _mm_and_si128(_mm_set1_epi8(DFF_I8_W1[h][0]), wm));
            __m128i wq = _mm_set1_epi8(DFF_I8_W1[h][1]);
            __m128i wd = _mm_set1_epi8(DFF_I8_W1[h][2]);
            __m128i z0 = _mm_add_epi8(_mm_add_epi8(common, _mm_and_si128(wq, qm0)), _mm_and_si128(wd, dm0));
            __m128i z1 = _mm_add_epi8(_mm_add_epi8(common, _mm_and_si128(wq, qm1)), _mm_and_si128(wd, dm1));
            z0 = sse_relu_epi8(z0, zero128);
            z1 = sse_relu_epi8(z1, zero128);
            out0 = sse_accum_w2(out0, DFF_I8_W2[0][h], z0);
            out1 = sse_accum_w2(out1, DFF_I8_W2[0][h], z1);
        }
        res = sse_ge_zero_mask16(out0) | (sse_ge_zero_mask16(out1) << 16);
#else
        int mw = -int(we_bit & 1u);
        for (int i = 0; i < 32; ++i) {
            int mq = -int((q_prev >> i) & 1u);
            int md = -int((d >> i) & 1u);
            int out = DFF_I8_B2[0];
            for (int h = 0; h < DFF_I8_H; ++h) {
                int z = DFF_I8_B1[h]
                      + (DFF_I8_W1[h][0] & mw) + (DFF_I8_W1[h][1] & mq) + (DFF_I8_W1[h][2] & md);
                if (z < 0) z = 0;
                accum_w2_i16(out, DFF_I8_W2[0][h], z);
            }
            if (out >= 0) res |= (1u << i);
        }
#endif
        dff_ops++;
        if (verify) {
            uint32_t ref = we_bit ? d : q_prev;
            if (res != ref) mismatches++;
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // Block 5: BR_I8 (6 -> H -> 1) — RISC-V Branch Comparator (zero switch!)
    // ------------------------------------------------------------------------
    inline uint32_t br_eval(uint32_t f3, uint32_t eq, uint32_t lts, uint32_t ltu) {
        int m0 = -int((f3 >> 2) & 1u);
        int m1 = -int((f3 >> 1) & 1u);
        int m2 = -int(f3 & 1u);
        int m3 = -int(eq & 1u);
        int m4 = -int(lts & 1u);
        int m5 = -int(ltu & 1u);
        int out = BR_I8_B2[0];
        for (int h = 0; h < BR_I8_H; ++h) {
            int z = BR_I8_B1[h]
                  + (BR_I8_W1[h][0] & m0) + (BR_I8_W1[h][1] & m1) + (BR_I8_W1[h][2] & m2)
                  + (BR_I8_W1[h][3] & m3) + (BR_I8_W1[h][4] & m4) + (BR_I8_W1[h][5] & m5);
            if (z < 0) z = 0;
            accum_w2_i16(out, BR_I8_W2[0][h], z);
        }
        uint32_t take = uint32_t(out >= 0);
        br_ops++;
        if (verify) {
            uint32_t ref = (f3 == 0) ? eq : (f3 == 1) ? (1u - eq)
                         : (f3 == 4) ? lts : (f3 == 5) ? (1u - lts)
                         : (f3 == 6) ? ltu : (f3 == 7) ? (1u - ltu) : 0u;
            if (take != ref) mismatches++;
        }
        return take;
    }

    // ------------------------------------------------------------------------
    // Block 6: DEC_I8 (12 -> H_k -> 1 x 16 subcells) — Full RV32IMA+Zicsr Decoder
    // ------------------------------------------------------------------------
    inline uint16_t dec_eval(uint32_t ir) {
        int m[12];
        m[0]  = -int((ir >> 0) & 1u);
        m[1]  = -int((ir >> 1) & 1u);
        m[2]  = -int((ir >> 2) & 1u);
        m[3]  = -int((ir >> 3) & 1u);
        m[4]  = -int((ir >> 4) & 1u);
        m[5]  = -int((ir >> 5) & 1u);
        m[6]  = -int((ir >> 6) & 1u);
        m[7]  = -int((ir >> 12) & 1u);
        m[8]  = -int((ir >> 13) & 1u);
        m[9]  = -int((ir >> 14) & 1u);
        m[10] = -int((ir >> 30) & 1u);
        m[11] = -int(((ir >> 25) & 0x7Fu) == 0x01u ? 1u : 0u);

        uint16_t ctrl = 0;
#if defined(__SSE2__)
        alignas(16) int8_t h_act[DEC_I8_PAD_H];
        __m128i mvec[12];
        for (int i = 0; i < 12; ++i) mvec[i] = _mm_set1_epi8(int8_t(m[i]));
        for (int k = 0; k < DEC_I8_PAD_H; k += 16) {
            __m128i z = _mm_load_si128(reinterpret_cast<const __m128i*>(DEC_I8_ALL_B1 + k));
            for (int i = 0; i < 12; ++i) {
                __m128i w = _mm_load_si128(reinterpret_cast<const __m128i*>(DEC_I8_ALL_W1[i] + k));
                z = _mm_add_epi8(z, _mm_and_si128(w, mvec[i]));
            }
            z = sse_relu_epi8(z, zero128);
            _mm_store_si128(reinterpret_cast<__m128i*>(h_act + k), z);
        }
        for (int o = 0; o < 16; ++o) {
            int acc2 = DEC_I8_ALL_B2[o];
            int off = DEC_I8_OFF[o];
            int len = DEC_I8_LEN[o];
            for (int h = 0; h < len; ++h) {
                accum_w2_i16(acc2, DEC_I8_ALL_W2[off + h], h_act[off + h]);
            }
            if (acc2 >= 0) ctrl |= uint16_t(1u << o);
        }
#else
        for (int o = 0; o < 16; ++o) {
            const DecSubCellDesc& c = DEC_I8_CELLS[o];
            int acc2 = c.b2;
            const int8_t* w1 = c.w1;
            for (int h = 0; h < c.hidden; ++h) {
                int z = c.b1[h];
                z += (w1[0] & m[0]) + (w1[1] & m[1]) + (w1[2] & m[2]) + (w1[3] & m[3]);
                z += (w1[4] & m[4]) + (w1[5] & m[5]) + (w1[6] & m[6]) + (w1[7] & m[7]);
                z += (w1[8] & m[8]) + (w1[9] & m[9]) + (w1[10] & m[10]) + (w1[11] & m[11]);
                w1 += 12;
                if (z < 0) z = 0;
                accum_w2_i16(acc2, c.w2[h], z);
            }
            if (acc2 >= 0) ctrl |= uint16_t(1u << o);
        }
#endif
        dec_ops++;
        if (verify) {
            uint32_t is32 = ((ir & 3u) == 3u) ? 1u : 0u;
            uint32_t op = (ir >> 2) & 0x1Fu;
            uint32_t f3 = (ir >> 12) & 7u;
            uint32_t ir30 = (ir >> 30) & 1u;
            uint32_t f7m = (((ir >> 25) & 0x7Fu) == 0x01u) ? 1u : 0u;
            uint16_t ref = 0;
            uint32_t b0  = is32 && (op == 0b01101);
            uint32_t b1  = is32 && (op == 0b00101);
            uint32_t b2  = is32 && (op == 0b11011);
            uint32_t b3  = is32 && (op == 0b11001) && (f3 == 0);
            uint32_t b4  = is32 && (op == 0b11000) && (f3 != 2 && f3 != 3);
            uint32_t b5  = is32 && (op == 0b00000) && (f3 <= 5 && f3 != 3);
            uint32_t b6  = is32 && (op == 0b01000) && (f3 <= 2);
            uint32_t b7  = is32 && (op == 0b00100);
            uint32_t b8  = is32 && (op == 0b01100) && (f7m == 0);
            uint32_t b9  = is32 && (op == 0b01100) && (f7m == 1);
            uint32_t b10 = is32 && (op == 0b00011);
            uint32_t b11 = is32 && (op == 0b01011) && (f3 == 2);
            uint32_t b12 = is32 && (op == 0b11100);
            uint32_t b13 = b0|b1|b2|b3|b5|b7|b8|b9|b11|(b12 && f3!=0);
            uint32_t b14 = b4|(b8 && f3==0 && ir30==1)|((b7|b8) && (f3==2 || f3==3));
            uint32_t b15 = b0|b1|b2|b3|b4|b5|b6|b7|b8|b9|b10|b11|b12;
            ref = uint16_t(b0 | (b1<<1) | (b2<<2) | (b3<<3) | (b4<<4) | (b5<<5) | (b6<<6) | (b7<<7)
                | (b8<<8) | (b9<<9) | (b10<<10) | (b11<<11) | (b12<<12) | (b13<<13) | (b14<<14) | (b15<<15));
            if (ctrl != ref) mismatches++;
        }
        return ctrl;
    }

    // ------------------------------------------------------------------------
    // Hardware RV32M Multiplier & Restoring Divider built on FA_I8 + MX_I8
    // ------------------------------------------------------------------------
    inline void add64(uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                      uint32_t& s_lo, uint32_t& s_hi) {
        uint32_t co = 0, ov = 0;
        s_lo = add_sub32_flags(a_lo, b_lo, false, 0u, co, ov);
        uint32_t co2 = 0, ov2 = 0;
        s_hi = add_sub32_flags(a_hi, b_hi, false, co, co2, ov2);
    }

    inline uint64_t mul_u32(uint32_t a, uint32_t b) {
        uint32_t acc_lo = 0, acc_hi = 0;
        uint32_t mc_lo = a, mc_hi = 0;
        for (int i = 0; i < 32; ++i) {
            uint32_t sel = ((b >> i) & 1u) ? 0xFFFFFFFFu : 0u;
            uint32_t add_lo = mux32(sel, 0u, mc_lo);
            uint32_t add_hi = mux32(sel, 0u, mc_hi);
            add64(acc_lo, acc_hi, add_lo, add_hi, acc_lo, acc_hi);
            // Shift multiplicand left by 1 using neural MX_I8
            uint32_t carry = (mc_lo >> 31) & 1u;
            mc_hi = shift32(mc_hi, 1u, true, false) | carry;
            mc_lo = shift32(mc_lo, 1u, true, false);
        }
        return uint64_t(acc_lo) | (uint64_t(acc_hi) << 32);
    }

    inline uint32_t neg32(uint32_t x) {
        return add_sub32(0u, x, true);
    }

    inline uint32_t mul_exec(uint32_t r1, uint32_t r2, uint32_t f3) {
        if (f3 == 0) return uint32_t(mul_u32(r1, r2));
        if (f3 == 3) return uint32_t(mul_u32(r1, r2) >> 32);
        bool s1_neg = (f3 == 1 || f3 == 2) && (int32_t(r1) < 0);
        bool s2_neg = (f3 == 1) && (int32_t(r2) < 0);
        uint32_t u1 = s1_neg ? neg32(r1) : r1;
        uint32_t u2 = s2_neg ? neg32(r2) : r2;
        uint64_t prod = mul_u32(u1, u2);
        if (s1_neg ^ s2_neg) {
            uint32_t lo = uint32_t(prod), hi = uint32_t(prod >> 32);
            uint32_t co = 0, ov = 0;
            uint32_t inv_lo = bitwise32(lo, 0xFFFFFFFFu, 0, 1); // XOR ~lo
            uint32_t inv_hi = bitwise32(hi, 0xFFFFFFFFu, 0, 1);
            lo = add_sub32_flags(inv_lo, 1u, false, 0u, co, ov);
            hi = add_sub32_flags(inv_hi, 0u, false, co, co, ov);
            return hi;
        }
        return uint32_t(prod >> 32);
    }

    inline void div_rem_u32(uint32_t n, uint32_t d, uint32_t& q, uint32_t& r) {
        if (d == 0u) { q = 0xFFFFFFFFu; r = n; return; }
        uint32_t rem = 0, quo = 0;
        for (int i = 31; i >= 0; --i) {
            rem = (shift32(rem, 1u, true, false)) | ((n >> i) & 1u);
            uint32_t co = 0, ov = 0;
            uint32_t diff = add_sub32_flags(rem, d, true, 1u, co, ov); // co=1 => rem >= d
            uint32_t sel = co ? 0xFFFFFFFFu : 0u;
            rem = mux32(sel, rem, diff);
            quo = (shift32(quo, 1u, true, false)) | co;
        }
        q = quo;
        r = rem;
    }

    inline uint32_t div_exec(uint32_t r1, uint32_t r2, uint32_t f3) {
        uint32_t q = 0, r = 0;
        if (f3 == 5 || f3 == 7) {
            div_rem_u32(r1, r2, q, r);
            return (f3 == 5) ? q : r;
        }
        if (r2 == 0u) return (f3 == 4) ? 0xFFFFFFFFu : r1;
        if (r1 == 0x80000000u && r2 == 0xFFFFFFFFu) return (f3 == 4) ? 0x80000000u : 0u;
        bool n_neg = (int32_t(r1) < 0);
        bool d_neg = (int32_t(r2) < 0);
        div_rem_u32(n_neg ? neg32(r1) : r1, d_neg ? neg32(r2) : r2, q, r);
        if (f3 == 4) return (n_neg ^ d_neg) ? neg32(q) : q;
        return n_neg ? neg32(r) : r;
    }

    // Exhaustive Phase A verification of all 6 INT8 blocks + RV32M edge cases
    bool self_test() {
        uint64_t saved_m = mismatches;
        mismatches = 0;
        bool prev_v = verify;
        verify = true;

        // 1. FA_I8: 16/16
        for (uint32_t s = 0; s < 16; ++s) {
            uint32_t a=(s>>3)&1, b=(s>>2)&1, ci=(s>>1)&1, sub=s&1;
            uint32_t su=0, co=0;
            fa_1bit(a, b, ci, sub, su, co);
            uint32_t be = b ^ sub;
            if (su != (a^be^ci) || co != ((a&be)|(ci&(a^be)))) return false;
        }
        // 2. BW_I8: 16/16
        for (uint32_t s = 0; s < 16; ++s) {
            uint32_t a=(s>>3)&1, b=(s>>2)&1, op0=(s>>1)&1, op1=s&1;
            uint32_t got = bitwise32(a, b, int(op0), int(op1)) & 1u;
            uint32_t ref = (op1==0 && op0==0)?(a&b):(op1==0 && op0==1)?(a|b):(op1==1 && op0==0)?(a^b):(1u-(a&b));
            if (got != ref) return false;
        }
        // 3. MX_I8: 8/8
        for (uint32_t s = 0; s < 8; ++s) {
            uint32_t sel=(s>>2)&1, a=(s>>1)&1, b=s&1;
            uint32_t got = mux32(sel ? ~0u : 0u, a, b) & 1u;
            if (got != (sel ? b : a)) return false;
        }
        // 4. DFF_I8: 8/8
        for (uint32_t s = 0; s < 8; ++s) {
            uint32_t we=(s>>2)&1, qp=(s>>1)&1, d=s&1;
            uint32_t got = dff32(we, qp, d) & 1u;
            if (got != (we ? d : qp)) return false;
        }
        // 5. BR_I8: 64/64
        for (uint32_t s = 0; s < 64; ++s) {
            uint32_t f3=(s>>3)&7, eq=(s>>2)&1, lts=(s>>1)&1, ltu=s&1;
            uint32_t got = br_eval(f3, eq, lts, ltu);
            uint32_t ref = (f3==0)?eq:(f3==1)?(1-eq):(f3==4)?lts:(f3==5)?(1-lts):(f3==6)?ltu:(f3==7)?(1-ltu):0;
            if (got != ref) return false;
        }
        // 6. DEC_I8: 4096/4096
        for (uint32_t s = 0; s < 4096; ++s) {
            uint32_t ir = (s & 3u) | (((s >> 2) & 0x1Fu) << 2) | (((s >> 7) & 7u) << 12)
                        | (((s >> 10) & 1u) << 30) | (((s >> 11) & 1u) << 25);
            dec_eval(ir);
        }
        // 7. Neural RV32M spot & edge-case tests
        struct Pair { int32_t a, b; };
        const Pair pairs[] = {{0,0},{7,3},{-7,3},{7,-3},{-7,-3},{12345,-6789},{INT32_MIN,-1},{INT32_MAX,INT32_MIN},{123456,0}};
        for (auto p : pairs) {
            uint32_t r1 = uint32_t(p.a), r2 = uint32_t(p.b);
            if (mul_exec(r1, r2, 0) != uint32_t(int64_t(p.a)*int64_t(p.b))) return false;
            if (mul_exec(r1, r2, 1) != uint32_t((int64_t(p.a)*int64_t(p.b))>>32)) return false;
            if (mul_exec(r1, r2, 2) != uint32_t((int64_t(p.a)*int64_t(uint64_t(r2)))>>32)) return false;
            if (mul_exec(r1, r2, 3) != uint32_t((uint64_t(r1)*uint64_t(r2))>>32)) return false;
            uint32_t dref = (p.b==0)?0xFFFFFFFFu:(p.a==INT32_MIN&&p.b==-1)?uint32_t(INT32_MIN):uint32_t(p.a/p.b);
            uint32_t rref = (p.b==0)?r1:(p.a==INT32_MIN&&p.b==-1)?0u:uint32_t(p.a%p.b);
            if (div_exec(r1, r2, 4) != dref) return false;
            if (div_exec(r1, r2, 6) != rref) return false;
            if (div_exec(r1, r2, 5) != (r2==0?0xFFFFFFFFu:(r1/r2))) return false;
            if (div_exec(r1, r2, 7) != (r2==0?r1:(r1%r2))) return false;
        }
        bool ok = (mismatches == 0);
        mismatches = saved_m;
        verify = prev_v;
        // Reset boot counters after self-test
        dec_ops = fa_ops = bw_ops = mx_ops = br_ops = dff_ops = 0;
        return ok;
    }
};

// ============================================================================
// 2. COMPLETE RV32IMA + Zicsr + CLINT + UART 8250 + SYSCON LINUX SoC
// ============================================================================

static constexpr uint32_t RAM_BASE = 0x80000000u;
static constexpr uint32_t RAM_SIZE = 64u * 1024u * 1024u;
static constexpr uint32_t DTB_ADDR = 0x83FFC000u;

struct NeuralSiliconSoC {
    uint32_t regs[32] = {};
    uint32_t pc = RAM_BASE;
    uint32_t priv = 3;
    uint32_t mstatus = 0x00001800u;
    uint32_t misa = 0x40001101u; // RV32IMA
    uint32_t mie = 0, mip = 0, mtvec = 0, mscratch = 0, mepc = 0, mcause = 0, mtval = 0;
    uint64_t cycle = 0, mtime = 0, mtimecmp = 0;
    uint32_t lr_addr = 0;
    bool lr_valid = false, wfi_wait = false, halted = false;

    std::vector<uint8_t> ram;
    NeuralSiliconALU alu;

    std::deque<uint8_t> uart_rx;
    std::string line_buf;
    std::deque<std::string> pending_cmds;
    bool echo_stdout = true;
    bool shell_reached = false;

    NeuralSiliconSoC() : ram(RAM_SIZE, 0) {}

    bool load_file(const std::string& path, uint32_t phys_addr) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamsize sz = f.tellg();
        f.seekg(0, std::ios::beg);
        uint32_t off = phys_addr - RAM_BASE;
        if (phys_addr < RAM_BASE || off + uint64_t(sz) > RAM_SIZE) return false;
        f.read(reinterpret_cast<char*>(ram.data() + off), sz);
        return bool(f);
    }

    void reset_for_linux() {
        std::memset(regs, 0, sizeof(regs));
        pc = RAM_BASE;
        regs[10] = 0;
        regs[11] = DTB_ADDR;
        priv = 3;
        mstatus = 0x00001800u;
        mie = mip = mtvec = mscratch = mepc = mcause = mtval = 0;
        cycle = mtime = mtimecmp = 0;
        lr_valid = wfi_wait = halted = false;
    }

    inline uint32_t mem_read(uint32_t addr, int size, bool& fault) {
        if (addr >= RAM_BASE && (addr - RAM_BASE) + uint32_t(size) <= RAM_SIZE) {
            uint32_t off = addr - RAM_BASE;
            if (size == 4) { uint32_t v; std::memcpy(&v, ram.data() + off, 4); return v; }
            if (size == 2) { uint16_t v; std::memcpy(&v, ram.data() + off, 2); return v; }
            return ram[off];
        }
        if (addr >= 0x10000000u && addr < 0x10000100u) {
            uint32_t reg = addr & 0xFFu;
            if (reg == 0x00u) {
                if (!uart_rx.empty()) { uint8_t c = uart_rx.front(); uart_rx.pop_front(); return c; }
                return 0;
            }
            if (reg == 0x05u) return 0x60u | (uart_rx.empty() ? 0u : 1u);
            return 0;
        }
        if (addr >= 0x11000000u && addr < 0x11010000u) {
            if (addr == 0x1100BFF8u) return uint32_t(mtime & 0xFFFFFFFFu);
            if (addr == 0x1100BFFCu) return uint32_t(mtime >> 32);
            if (addr == 0x11004000u) return uint32_t(mtimecmp & 0xFFFFFFFFu);
            if (addr == 0x11004004u) return uint32_t(mtimecmp >> 32);
            return 0;
        }
        if (addr >= 0x11100000u && addr < 0x11101000u) return 0;
        fault = true;
        return 0;
    }

    inline void mem_write(uint32_t addr, uint32_t val, int size, bool& fault) {
        if (addr >= RAM_BASE && (addr - RAM_BASE) + uint32_t(size) <= RAM_SIZE) {
            uint32_t off = addr - RAM_BASE;
            if (size == 4) std::memcpy(ram.data() + off, &val, 4);
            else if (size == 2) { uint16_t v = uint16_t(val); std::memcpy(ram.data() + off, &v, 2); }
            else ram[off] = uint8_t(val);
            return;
        }
        if (addr >= 0x10000000u && addr < 0x10000100u) {
            if ((addr & 0xFFu) == 0x00u) {
                char c = char(val & 0xFFu);
                if (echo_stdout) { std::putchar(c); std::fflush(stdout); }
                if (c == '\n') line_buf.clear();
                else if (c != '\r') line_buf.push_back(c);
                if (line_buf.size() >= 3 &&
                    (line_buf.find("# ") != std::string::npos || line_buf.find("/ #") != std::string::npos)) {
                    shell_reached = true;
                    if (!pending_cmds.empty() && uart_rx.empty()) {
                        std::string cmd = pending_cmds.front();
                        pending_cmds.pop_front();
                        for (char ch : cmd) uart_rx.push_back(uint8_t(ch));
                        uart_rx.push_back('\n');
                        line_buf.clear();
                    }
                }
            }
            return;
        }
        if (addr >= 0x11000000u && addr < 0x11010000u) {
            if (addr == 0x11004000u) { mtimecmp = (mtimecmp & 0xFFFFFFFF00000000ULL) | uint64_t(val); mip &= ~(1u << 7); }
            else if (addr == 0x11004004u) { mtimecmp = (mtimecmp & 0x00000000FFFFFFFFULL) | (uint64_t(val) << 32); mip &= ~(1u << 7); }
            return;
        }
        if (addr == 0x11100000u) {
            if (val == 0x5555u) halted = true;
            else if (val == 0x7777u) reset_for_linux();
            return;
        }
        fault = true;
    }

    inline uint32_t csr_read(uint32_t csr) const {
        switch (csr) {
            case 0xF11: case 0xF12: case 0xF13: case 0xF14: return 0;
            case 0x300: return mstatus;
            case 0x301: return misa;
            case 0x304: return mie;
            case 0x305: return mtvec;
            case 0x340: return mscratch;
            case 0x341: return mepc;
            case 0x342: return mcause;
            case 0x343: return mtval;
            case 0x344: return mip;
            case 0xB00: case 0xC00: case 0xB02: case 0xC02: return uint32_t(cycle & 0xFFFFFFFFu);
            case 0xB80: case 0xC80: case 0xB82: case 0xC82: return uint32_t(cycle >> 32);
            case 0xC01: return uint32_t(mtime & 0xFFFFFFFFu);
            case 0xC81: return uint32_t(mtime >> 32);
            default:    return 0;
        }
    }

    inline void csr_write(uint32_t csr, uint32_t val) {
        switch (csr) {
            case 0x300: mstatus  = val; break;
            case 0x304: mie      = val; break;
            case 0x305: mtvec    = val; break;
            case 0x340: mscratch = val; break;
            case 0x341: mepc     = val; break;
            case 0x342: mcause   = val; break;
            case 0x343: mtval    = val; break;
            case 0x344: mip      = val; break;
            default: break;
        }
    }

    inline void take_trap(uint32_t cause, uint32_t tval, uint32_t trap_pc) {
        mepc = trap_pc;
        mcause = cause;
        mtval = tval;
        uint32_t old_mie = (mstatus >> 3) & 1u;
        mstatus = (mstatus & ~0x1888u) | (old_mie << 7) | ((priv & 3u) << 11);
        priv = 3u;
        pc = mtvec & ~3u;
        wfi_wait = false;
    }

    void run(uint64_t max_cycles) {
        for (uint64_t step = 0; step < max_cycles && !halted; ++step) {
            cycle++;
            if ((cycle & 7u) == 0) mtime++;
            if (mtimecmp != 0 && mtime >= mtimecmp) { mip |= (1u << 7); wfi_wait = false; }
            else mip &= ~(1u << 7);

            if (((priv < 3u) || (mstatus & 0x8u)) && (mie & 0x80u) && (mip & 0x80u)) {
                take_trap(0x80000007u, 0, pc);
                continue;
            }
            if (wfi_wait) {
                mtime = (mtimecmp > mtime) ? mtimecmp : (mtime + 1000);
                wfi_wait = false;
                continue;
            }

            uint32_t inst_pc = pc;
            if (inst_pc < RAM_BASE || (inst_pc - RAM_BASE) + 4u > RAM_SIZE) {
                take_trap(1u, inst_pc, inst_pc);
                continue;
            }
            uint32_t ir;
            std::memcpy(&ir, ram.data() + (inst_pc - RAM_BASE), 4);

            // 1. NEURAL DEC_I8 INSTRUCTION DECODE (16 hardware control wires!)
            uint16_t ctrl = alu.dec_eval(ir);
            if (!(ctrl & (1u << 15))) { // !valid_inst
                take_trap(2u, ir, inst_pc);
                continue;
            }

            // 2. NEURAL FA_I8 PC+4
            uint32_t next_pc = alu.add_sub32(inst_pc, 4u, false);
            uint32_t rd  = (ir >> 7) & 0x1Fu;
            uint32_t f3  = (ir >> 12) & 0x7u;
            uint32_t rs1 = (ir >> 15) & 0x1Fu;
            uint32_t rs2 = (ir >> 20) & 0x1Fu;
            uint32_t f7  = (ir >> 25) & 0x7Fu;
            uint32_t r1  = regs[rs1];
            uint32_t r2  = regs[rs2];
            uint32_t rval = 0;
            bool write_rd = bool(ctrl & (1u << 13));
            bool fault = false;

            if (ctrl & (1u << 0)) { // is_lui
                rval = ir & 0xFFFFF000u;
            } else if (ctrl & (1u << 1)) { // is_auipc
                rval = alu.add_sub32(inst_pc, ir & 0xFFFFF000u, false);
            } else if (ctrl & (1u << 2)) { // is_jal
                int32_t imm = ((ir & 0x80000000u) ? 0xFFF00000u : 0u)
                            | (ir & 0x000FF000u)
                            | ((ir & 0x00100000u) >> 9)
                            | ((ir & 0x7FE00000u) >> 20);
                rval = next_pc;
                next_pc = alu.add_sub32(inst_pc, uint32_t(imm), false);
            } else if (ctrl & (1u << 3)) { // is_jalr
                int32_t imm = int32_t(ir) >> 20;
                rval = next_pc;
                next_pc = alu.add_sub32(r1, uint32_t(imm), false) & ~1u;
            } else if (ctrl & (1u << 4)) { // is_branch (FA_I8 + BW_I8 eq + BR_I8!)
                int32_t imm = ((ir & 0x80000000u) ? 0xFFFFF000u : 0u)
                            | ((ir & 0x00000080u) << 4)
                            | ((ir & 0x7E000000u) >> 20)
                            | ((ir & 0x00000F00u) >> 7);
                uint32_t co = 0, ov = 0;
                uint32_t diff = alu.add_sub32_flags(r1, r2, true, 1u, co, ov);
                uint32_t eq  = alu.is_zero32(diff);
                uint32_t lts = ((diff >> 31) & 1u) ^ ov;
                uint32_t ltu = 1u - co;
                if (alu.br_eval(f3, eq, lts, ltu)) {
                    next_pc = alu.add_sub32(inst_pc, uint32_t(imm), false);
                }
            } else if (ctrl & (1u << 5)) { // is_load (FA_I8 AGU)
                int32_t imm = int32_t(ir) >> 20;
                uint32_t addr = alu.add_sub32(r1, uint32_t(imm), false);
                if      (f3 == 0) rval = uint32_t(int32_t(int8_t(mem_read(addr, 1, fault))));
                else if (f3 == 1) rval = uint32_t(int32_t(int16_t(mem_read(addr, 2, fault))));
                else if (f3 == 2) rval = mem_read(addr, 4, fault);
                else if (f3 == 4) rval = mem_read(addr, 1, fault);
                else              rval = mem_read(addr, 2, fault);
                if (fault) { take_trap(5u, addr, inst_pc); continue; }
            } else if (ctrl & (1u << 6)) { // is_store (FA_I8 AGU)
                int32_t imm = ((ir & 0x80000000u) ? 0xFFFFF000u : 0u)
                            | ((ir >> 20) & 0xFE0u)
                            | ((ir >> 7) & 0x1Fu);
                uint32_t addr = alu.add_sub32(r1, uint32_t(imm), false);
                mem_write(addr, r2, (f3 == 0) ? 1 : (f3 == 1) ? 2 : 4, fault);
                if (fault) { take_trap(7u, addr, inst_pc); continue; }
            } else if (ctrl & (1u << 7)) { // is_op_imm (FA_I8, BW_I8, MX_I8)
                int32_t imm = int32_t(ir) >> 20;
                uint32_t uimm = uint32_t(imm);
                uint32_t shamt = (ir >> 20) & 0x1Fu;
                if      (f3 == 0) rval = alu.add_sub32(r1, uimm, false);
                else if (f3 == 2) { uint32_t co=0, ov=0, d=alu.add_sub32_flags(r1, uimm, true, 1u, co, ov); rval = ((d>>31)&1u)^ov; }
                else if (f3 == 3) { uint32_t co=0, ov=0; (void)alu.add_sub32_flags(r1, uimm, true, 1u, co, ov); rval = 1u - co; }
                else if (f3 == 4) rval = alu.bitwise32(r1, uimm, 0, 1); // XOR
                else if (f3 == 6) rval = alu.bitwise32(r1, uimm, 1, 0); // OR
                else if (f3 == 7) rval = alu.bitwise32(r1, uimm, 0, 0); // AND
                else if (f3 == 1) rval = alu.shift32(r1, shamt, true, false);
                else              rval = alu.shift32(r1, shamt, false, bool(ir & 0x40000000u));
            } else if (ctrl & (1u << 8)) { // is_op_base (FA_I8, BW_I8, MX_I8)
                bool is_sub = bool(ctrl & (1u << 14));
                if      (f3 == 0) rval = alu.add_sub32(r1, r2, is_sub);
                else if (f3 == 1) rval = alu.shift32(r1, r2 & 0x1Fu, true, false);
                else if (f3 == 2) { uint32_t co=0, ov=0, d=alu.add_sub32_flags(r1, r2, true, 1u, co, ov); rval = ((d>>31)&1u)^ov; }
                else if (f3 == 3) { uint32_t co=0, ov=0; (void)alu.add_sub32_flags(r1, r2, true, 1u, co, ov); rval = 1u - co; }
                else if (f3 == 4) rval = alu.bitwise32(r1, r2, 0, 1);
                else if (f3 == 5) rval = alu.shift32(r1, r2 & 0x1Fu, false, f7 == 0x20u);
                else if (f3 == 6) rval = alu.bitwise32(r1, r2, 1, 0);
                else              rval = alu.bitwise32(r1, r2, 0, 0);
            } else if (ctrl & (1u << 9)) { // is_muldiv (100% Neural FA_I8 + MX_I8 RV32M!)
                rval = (f3 < 4u) ? alu.mul_exec(r1, r2, f3) : alu.div_exec(r1, r2, f3);
            } else if (ctrl & (1u << 10)) { // is_fence
                // no-op in single-core sequential model
            } else if (ctrl & (1u << 11)) { // is_amo
                uint32_t f5 = ir >> 27;
                if (f5 == 0x02u) {
                    rval = mem_read(r1, 4, fault);
                    if (fault) { take_trap(5u, r1, inst_pc); continue; }
                    lr_addr = r1; lr_valid = true;
                } else if (f5 == 0x03u) {
                    if (lr_valid && lr_addr == r1) {
                        mem_write(r1, r2, 4, fault);
                        if (fault) { take_trap(7u, r1, inst_pc); continue; }
                        rval = 0;
                    } else rval = 1;
                    lr_valid = false;
                } else {
                    uint32_t oldv = mem_read(r1, 4, fault);
                    if (fault) { take_trap(5u, r1, inst_pc); continue; }
                    uint32_t newv = oldv;
                    switch (f5) {
                        case 0x01u: newv = r2; break;
                        case 0x00u: newv = alu.add_sub32(oldv, r2, false); break;
                        case 0x04u: newv = alu.bitwise32(oldv, r2, 0, 1); break;
                        case 0x0Cu: newv = alu.bitwise32(oldv, r2, 0, 0); break;
                        case 0x08u: newv = alu.bitwise32(oldv, r2, 1, 0); break;
                        case 0x10u: { uint32_t co=0,ov=0,d=alu.add_sub32_flags(oldv,r2,true,1u,co,ov); newv = (((d>>31)&1u)^ov)?oldv:r2; break; }
                        case 0x14u: { uint32_t co=0,ov=0,d=alu.add_sub32_flags(oldv,r2,true,1u,co,ov); newv = (((d>>31)&1u)^ov)?r2:oldv; break; }
                        case 0x18u: { uint32_t co=0,ov=0; (void)alu.add_sub32_flags(oldv,r2,true,1u,co,ov); newv = co?r2:oldv; break; }
                        case 0x1Cu: { uint32_t co=0,ov=0; (void)alu.add_sub32_flags(oldv,r2,true,1u,co,ov); newv = co?oldv:r2; break; }
                        default: take_trap(2u, ir, inst_pc); continue;
                    }
                    mem_write(r1, newv, 4, fault);
                    if (fault) { take_trap(7u, r1, inst_pc); continue; }
                    rval = oldv;
                }
            } else if (ctrl & (1u << 12)) { // is_system
                uint32_t csr = ir >> 20;
                if (f3 == 0) {
                    if (csr == 0x000u) { take_trap((priv == 0u) ? 8u : 11u, 0, inst_pc); continue; }
                    else if (csr == 0x001u) { take_trap(3u, inst_pc, inst_pc); continue; }
                    else if (csr == 0x302u) {
                        uint32_t mpie = (mstatus >> 7) & 1u;
                        priv = (mstatus >> 11) & 3u;
                        mstatus = (mstatus & ~0x1888u) | (mpie << 3) | 0x80u;
                        next_pc = mepc;
                    } else if (csr == 0x105u) wfi_wait = true;
                } else {
                    uint32_t oldv = csr_read(csr);
                    uint32_t src = (f3 & 4u) ? rs1 : r1;
                    uint32_t newv = oldv;
                    bool do_write = true;
                    switch (f3 & 3u) {
                        case 1: newv = src; break;
                        case 2: newv = alu.bitwise32(oldv, src, 1, 0); do_write = (rs1 != 0); break;
                        case 3: newv = alu.bitwise32(oldv, ~src, 0, 0); do_write = (rs1 != 0); break;
                    }
                    if (do_write) csr_write(csr, newv);
                    rval = oldv;
                }
            }

            // 3. NEURAL DFF_I8 SYNCHRONOUS REGISTER FILE WRITEBACK (32 cells!)
            uint32_t we = (write_rd && rd != 0u) ? 1u : 0u;
            regs[rd] = alu.dff32(we, regs[rd], rval);
            pc = next_pc;
        }
    }
};

int main(int argc, char** argv) {
    std::string image_path = "neural_linux/Image";
    std::string dtb_path   = "neural_linux/sixtyfourmb.dtb";
    uint64_t max_cycles    = 250000000ULL;
    bool ci_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--dtb" && i + 1 < argc) dtb_path = argv[++i];
        else if (a == "--max-cycles" && i + 1 < argc) max_cycles = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--ci") { ci_mode = true; max_cycles = 120000000ULL; }
    }

    NeuralSiliconSoC soc;
    // Phase A: Exhaustive verification of all 6 INT8 blocks + RV32M
    if (!soc.alu.self_test()) {
        std::fprintf(stderr, "ERROR: Phase A exhaustive INT8 silicon self-test FAILED!\n");
        return 1;
    }

    if (!soc.load_file(image_path, RAM_BASE) || !soc.load_file(dtb_path, DTB_ADDR)) {
        std::fprintf(stderr, "ERROR: Failed to load Linux kernel (%s) or DTB (%s)\n",
                     image_path.c_str(), dtb_path.c_str());
        return 1;
    }
    soc.reset_for_linux();

    if (ci_mode) {
        soc.pending_cmds.push_back("uname -a");
        soc.pending_cmds.push_back("poweroff");
    } else {
        soc.pending_cmds.push_back("uname -a");
        soc.pending_cmds.push_back("cat /proc/cpuinfo");
        soc.pending_cmds.push_back("echo 'SILICON 3/4: 100% NEURAL CONTROL + DATAPATH LINUX 6.5.12!'");
        soc.pending_cmds.push_back("poweroff");
    }

    std::printf("========================================================================\n");
    std::printf("  NEURAL SILICON 3/4 — 100%% INT8 CONTROL + DATAPATH RV32IMA LINUX BOOT\n");
    std::printf("  Phase A : DEC_I8 4096/4096 | BR_I8 64/64 | FA/BW 16/16 | MX/DFF 8/8\n");
    std::printf("  Kernel  : %s + %s\n", image_path.c_str(), dtb_path.c_str());
    std::printf("  Engine  : ZERO float, ZERO LUT, ZERO multiplications (W2 in {-2..2})\n");
    std::printf("========================================================================\n\n");

    auto t0 = std::chrono::high_resolution_clock::now();
    soc.run(max_cycles);
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    uint64_t total_cell_passes =
        soc.alu.dec_ops * 16ULL +
        soc.alu.fa_ops  * 32ULL +
        soc.alu.bw_ops  * 32ULL +
        soc.alu.mx_ops  * 32ULL +
        soc.alu.br_ops  +
        soc.alu.dff_ops * 32ULL;

    std::printf("\n========================================================================\n");
    std::printf("  NEURAL SILICON 3/4 — LINUX 6.5.12 BOOT SUMMARY\n");
    std::printf("  Boot Time     : %.3f s (%.2f M instr/s)\n", sec, (soc.cycle / 1e6) / sec);
    std::printf("  Total Cycles  : %llu\n", (unsigned long long)soc.cycle);
    std::printf("  DEC_I8 ops    : %llu (16 wires/instr)\n", (unsigned long long)soc.alu.dec_ops);
    std::printf("  FA_I8  ops    : %llu (x32 ripple bits)\n", (unsigned long long)soc.alu.fa_ops);
    std::printf("  BW_I8  ops    : %llu (x32 parallel)\n", (unsigned long long)soc.alu.bw_ops);
    std::printf("  MX_I8  ops    : %llu (x32 barrel/RV32M)\n", (unsigned long long)soc.alu.mx_ops);
    std::printf("  BR_I8  ops    : %llu (branch unit)\n", (unsigned long long)soc.alu.br_ops);
    std::printf("  DFF_I8 ops    : %llu (x32 regfile FF)\n", (unsigned long long)soc.alu.dff_ops);
    std::printf("  Total Passes  : %.2f M cell passes (%.2f M/s)\n",
                total_cell_passes / 1e6, (total_cell_passes / 1e6) / sec);
    std::printf("  Accuracy      : %s (%llu mismatches)\n",
                soc.alu.mismatches == 0 ? "100.000000% BIT-EXACT" : "FAILED",
                (unsigned long long)soc.alu.mismatches);
    std::printf("  BusyBox Shell : %s\n", soc.shell_reached ? "REACHED & EXECUTED" : "NOT REACHED");
    std::printf("  Clean Poweroff: %s\n", soc.halted ? "YES (syscon 0x5555)" : "NO");
    std::printf("========================================================================\n");

    if (soc.alu.mismatches != 0) return 2;
    if (!soc.shell_reached) return 3;
    if (!soc.halted) return 4;
    return 0;
}
