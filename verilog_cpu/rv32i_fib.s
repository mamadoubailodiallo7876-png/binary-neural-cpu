# Standard RISC-V RV32I Assembly Program:
#   1. Recursive Fibonacci fib(10) = 55 using official RISC-V stack ABI (sp, ra, s0, a0)!
#   2. Stores result in DMEM[0], computes bitwise checksum in a1, prints "RV32I OK\n" over UART 0x10000000!

main:
    li   sp, 1024          # Initialize stack pointer at top of 4 KB DMEM
    li   a0, 10            # Compute fib(10) = 55 recursively!
    call fib
    sw   a0, 0(zero)       # Save fib(10)=55 to DMEM[0]

    # Bitwise / shift test: a1 = ((55 << 2) ^ 0xFF) + 1 = (220 ^ 255) + 1 = 35 + 1 = 36
    slli t0, a0, 2
    xori t0, t0, 0xFF
    addi a1, t0, 1

    # Print "RV32I OK\n" to MMIO UART at 0x10000000
    lui  t1, 0x10000
    li   t2, 82            # 'R'
    sw   t2, 0(t1)
    li   t2, 86            # 'V'
    sw   t2, 0(t1)
    li   t2, 51            # '3'
    sw   t2, 0(t1)
    li   t2, 50            # '2'
    sw   t2, 0(t1)
    li   t2, 73            # 'I'
    sw   t2, 0(t1)
    li   t2, 32            # ' '
    sw   t2, 0(t1)
    li   t2, 79            # 'O'
    sw   t2, 0(t1)
    li   t2, 75            # 'K'
    sw   t2, 0(t1)
    li   t2, 10            # '\n'
    sw   t2, 0(t1)
    ebreak

# Recursive fib(a0) -> a0 (Official RISC-V calling convention!)
fib:
    li   t0, 2
    blt  a0, t0, fib_base
    addi sp, sp, -12
    sw   ra, 8(sp)
    sw   s0, 4(sp)
    sw   a0, 0(sp)

    addi a0, a0, -1
    call fib
    mv   s0, a0            # s0 = fib(n-1)

    lw   a0, 0(sp)
    addi a0, a0, -2
    call fib               # a0 = fib(n-2)
    add  a0, s0, a0        # a0 = fib(n-1) + fib(n-2)

    lw   s0, 4(sp)
    lw   ra, 8(sp)
    addi sp, sp, 12
    ret

fib_base:
    ret
