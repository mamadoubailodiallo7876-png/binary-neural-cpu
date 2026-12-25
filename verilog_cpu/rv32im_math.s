# Standard RISC-V RV32IM Program:
#   1. Count all prime numbers <= 100 using hardware REM (expected: 25 primes) -> DMEM[0] & a0
#   2. Compute 10! = 3,628,800 using hardware MUL -> DMEM[1] & a1
#   3. Verify signed DIV (-100 / 7 = -14) & official RISC-V div-by-0 (42 / 0 = -1) -> DMEM[2], DMEM[3]
#   4. Print "RV32IM OK\n" over UART 0x10000000

main:
    # ---- 1. Count primes in [2..100] using hardware REM ----
    li   s0, 0             # prime_count = 0
    li   t0, 2             # n = 2
    li   t6, 101           # limit = 101
prime_outer:
    bge  t0, t6, prime_done
    li   t1, 2             # d = 2
prime_inner:
    mul  t2, t1, t1        # t2 = d * d
    blt  t0, t2, is_prime  # if n < d*d -> prime!
    rem  t3, t0, t1        # t3 = n % d (hardware REM!)
    beq  t3, zero, not_prime
    addi t1, t1, 1
    j    prime_inner
is_prime:
    addi s0, s0, 1
not_prime:
    addi t0, t0, 1
    j    prime_outer
prime_done:
    sw   s0, 0(zero)       # DMEM[0] = 25
    mv   a0, s0

    # ---- 2. Compute 10! = 3,628,800 using hardware MUL ----
    li   s1, 1             # acc = 1
    li   t0, 1             # i = 1
    li   t6, 11
fact_loop:
    bge  t0, t6, fact_done
    mul  s1, s1, t0        # acc *= i
    addi t0, t0, 1
    j    fact_loop
fact_done:
    sw   s1, 4(zero)       # DMEM[1] = 3628800
    mv   a1, s1

    # ---- 3. Verify signed DIV & official RISC-V div-by-zero (-1) ----
    li   t0, -100
    li   t1, 7
    div  t2, t0, t1        # -100 / 7 = -14
    sw   t2, 8(zero)       # DMEM[2] = -14
    li   t0, 42
    div  t3, t0, zero      # 42 / 0 = -1 (0xFFFFFFFF per RISC-V spec!)
    sw   t3, 12(zero)      # DMEM[3] = 0xFFFFFFFF

    # ---- 4. Print "RV32IM OK\n" over UART 0x10000000 ----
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
    li   t2, 77            # 'M'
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
