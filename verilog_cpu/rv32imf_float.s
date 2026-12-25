# Standard RISC-V RV32IMF Program (Integer + M + IEEE-754 Single-Precision Floating-Point!):
# Preloaded FP32 constants in DMEM[0..5]:
#   DMEM[0] = 3.5f      (0x40600000)   DMEM[1] = 2.25f    (0x40100000)
#   DMEM[2] = -1.75f    (0xBFE00000)   DMEM[3] = 4.0f     (0x40800000)
#   DMEM[4] = 3.1415927 (0x40490FDB)   DMEM[5] = 3.0f     (0x40400000)
# Computes:
#   1. FP32 Dot Product: fa0 = (3.5 * 2.25) + (-1.75 * 4.0) = 7.875 - 7.0 = 0.875f (0x3F600000)
#   2. Circle Area:      fa1 = pi * r^2 = 3.1415927 * (3.0 * 3.0) = 28.274334f     (0x41E231D6)
#   3. Stores results via FSW to DMEM[8], DMEM[9], moves fa0 bits -> a0 via FMV.X.W, prints "RV32IMF OK\n"!

main:
    flw    ft0, 0(zero)     # ft0 = 3.5f
    flw    ft1, 4(zero)     # ft1 = 2.25f
    flw    ft2, 8(zero)     # ft2 = -1.75f
    flw    ft3, 12(zero)    # ft3 = 4.0f
    fmul.s ft4, ft0, ft1    # ft4 = 7.875f
    fmul.s ft5, ft2, ft3    # ft5 = -7.0f
    fadd.s fa0, ft4, ft5    # fa0 = 0.875f (0x3F600000)!
    fsw    fa0, 32(zero)    # DMEM[8] = 0x3F600000
    fmv.x.w a0, fa0         # Copy raw IEEE-754 bits to integer a0

    flw    ft0, 16(zero)    # ft0 = pi (3.1415927f)
    flw    ft1, 20(zero)    # ft1 = r  (3.0f)
    fmul.s ft2, ft1, ft1    # ft2 = r^2 = 9.0f
    fmul.s fa1, ft0, ft2    # fa1 = pi * 9.0 = 28.274334f (0x41E231D6)!
    fsw    fa1, 36(zero)    # DMEM[9] = 0x41E231D6

    # Print "RV32IMF OK\n" over UART 0x10000000
    lui    t1, 0x10000
    li     t2, 82           # 'R'
    sw     t2, 0(t1)
    li     t2, 86           # 'V'
    sw     t2, 0(t1)
    li     t2, 51           # '3'
    sw     t2, 0(t1)
    li     t2, 50           # '2'
    sw     t2, 0(t1)
    li     t2, 73           # 'I'
    sw     t2, 0(t1)
    li     t2, 77           # 'M'
    sw     t2, 0(t1)
    li     t2, 70           # 'F'
    sw     t2, 0(t1)
    li     t2, 32           # ' '
    sw     t2, 0(t1)
    li     t2, 79           # 'O'
    sw     t2, 0(t1)
    li     t2, 75           # 'K'
    sw     t2, 0(t1)
    li     t2, 10           # '\n'
    sw     t2, 0(t1)
    ebreak
