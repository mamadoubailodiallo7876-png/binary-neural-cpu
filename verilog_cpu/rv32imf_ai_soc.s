# Standard RISC-V RV32IMF Firmware driving the Quad-Tile 1,024-MAC NPU + VGA + IEEE-754 FPU!
#   1. Launches 4-channel DMA + 1,024-MAC NPU on 64 noisy digits (MMIO 0x20000000)
#   2. Collects all 64 Hardware Argmax predictions into DMEM[0..63]
#   3. Renders image #0 prediction on Hardware VGA (0x20000018)
#   4. Computes IEEE-754 FP32 score scaling (64.0f * 1.5625f = 100.0f = 0x42C80000) in fa0!
#   5. Prints "RV32+NPU OK\n" over UART (0x10000000)

main:
    lui    s0, 0x20000       # s0 = 0x20000000 (NPU + VGA MMIO base)
    li     t0, 64
    sw     t0, 0(s0)         # K_DIM = 64
    li     t0, 1
    sw     t0, 4(s0)         # RELU = 1
    sw     t0, 8(s0)         # NPU START!

wait_npu:
    lw     t1, 12(s0)        # STATUS (bit 1 = done)
    li     t2, 2
    bne    t1, t2, wait_npu

    # Sweep all 64 images across all 4 tiles -> store into DMEM[0..63] (byte addr 0, 4, 8...)
    li     t0, 0             # idx = 0
    li     t1, 0             # byte_addr = 0
    li     t2, 64
sweep_loop:
    bge    t0, t2, sweep_done
    sw     t0, 16(s0)        # TILE_SEL = idx
    lw     t3, 20(s0)        # t3 = Hardware Argmax class
    sw     t3, 0(t1)         # DMEM[idx] = pred
    addi   t0, t0, 1
    addi   t1, t1, 4
    j      sweep_loop
sweep_done:
    lw     a0, 0(zero)       # a0 = prediction for image #0
    sw     a0, 24(s0)        # Draw predicted digit on Hardware VGA Framebuffer!

    # IEEE-754 FP32 calculation: fa0 = 64.0f (DMEM[100]) * 1.5625f (DMEM[101]) = 100.0f (0x42C80000)
    flw    ft0, 400(zero)
    flw    ft1, 404(zero)
    fmul.s fa0, ft0, ft1

    # Print "RV32+NPU OK\n" over UART (0x10000000)
    lui    s1, 0x10000
    li     t2, 82            # 'R'
    sw     t2, 0(s1)
    li     t2, 86            # 'V'
    sw     t2, 0(s1)
    li     t2, 51            # '3'
    sw     t2, 0(s1)
    li     t2, 50            # '2'
    sw     t2, 0(s1)
    li     t2, 43            # '+'
    sw     t2, 0(s1)
    li     t2, 78            # 'N'
    sw     t2, 0(s1)
    li     t2, 80            # 'P'
    sw     t2, 0(s1)
    li     t2, 85            # 'U'
    sw     t2, 0(s1)
    li     t2, 32            # ' '
    sw     t2, 0(s1)
    li     t2, 79            # 'O'
    sw     t2, 0(s1)
    li     t2, 75            # 'K'
    sw     t2, 0(s1)
    li     t2, 10            # '\n'
    sw     t2, 0(s1)
    ebreak
