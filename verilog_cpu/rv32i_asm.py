"""Standard RISC-V RV32I Assembler -> 32-bit Hex ROM for riscv_rv32i.v.

Supports official RV32I instructions + common ABI register names (zero, ra, sp, t0..t6, a0..a7, s0..s1)
and pseudo-instructions (li, mv, j, call, ret).
"""

from __future__ import annotations

import argparse
from pathlib import Path

REG_MAP = {f"x{i}": i for i in range(32)}
REG_MAP.update({
    "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
    "t0": 5, "t1": 6, "t2": 7, "s0": 8, "fp": 8, "s1": 9,
    "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15, "a6": 16, "a7": 17,
    "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23, "s8": 24, "s9": 25,
    "s10": 26, "s11": 27, "t3": 28, "t4": 29, "t5": 30, "t6": 31,
})

FREG_MAP = {f"f{i}": i for i in range(32)}
FREG_MAP.update({
    "ft0": 0, "ft1": 1, "ft2": 2, "ft3": 3, "ft4": 4, "ft5": 5, "ft6": 6, "ft7": 7,
    "fs0": 8, "fs1": 9, "fa0": 10, "fa1": 11, "fa2": 12, "fa3": 13, "fa4": 14, "fa5": 15,
    "fa6": 16, "fa7": 17, "fs2": 18, "fs3": 19, "fs4": 20, "fs5": 21,
})


def r(tok: str) -> int:
    t = tok.lower().strip()
    if t not in REG_MAP:
        raise ValueError(f"Registre RV32I inconnu : {tok}")
    return REG_MAP[t]


def fr(tok: str) -> int:
    t = tok.lower().strip()
    if t not in FREG_MAP:
        raise ValueError(f"Registre FP32 RV32F inconnu : {tok}")
    return FREG_MAP[t]


def enc_r(funct7: int, rs2: int, rs1: int, funct3: int, rd: int, op: int = 0b0110011) -> int:
    return ((funct7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((funct3 & 7) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def enc_i(imm: int, rs1: int, funct3: int, rd: int, op: int) -> int:
    return ((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | ((funct3 & 7) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def enc_s(imm: int, rs2: int, rs1: int, funct3: int, op: int = 0b0100011) -> int:
    imm &= 0xFFF
    return (((imm >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((funct3 & 7) << 12) | ((imm & 0x1F) << 7) | (op & 0x7F)


def enc_b(imm: int, rs2: int, rs1: int, funct3: int, op: int = 0b1100011) -> int:
    imm &= 0x1FFF
    b12 = (imm >> 12) & 1
    b10_5 = (imm >> 5) & 0x3F
    b4_1 = (imm >> 1) & 0xF
    b11 = (imm >> 11) & 1
    return (b12 << 31) | (b10_5 << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((funct3 & 7) << 12) | (b4_1 << 8) | (b11 << 7) | (op & 0x7F)


def enc_u(imm20: int, rd: int, op: int) -> int:
    return ((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def enc_j(imm: int, rd: int, op: int = 0b1101111) -> int:
    imm &= 0x1FFFFF
    b20 = (imm >> 20) & 1
    b10_1 = (imm >> 1) & 0x3FF
    b11 = (imm >> 11) & 1
    b19_12 = (imm >> 12) & 0xFF
    return (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def parse_mem(tok: str) -> tuple[int, int]:
    # e.g. "-4(sp)" or "0(t0)"
    idx = tok.index("(")
    off = int(tok[:idx], 0) if idx > 0 else 0
    base = r(tok[idx + 1 : tok.index(")")])
    return off, base


def assemble(src: str) -> list[int]:
    labels: dict[str, int] = {}
    items: list[tuple[str, list[str]]] = []

    for raw in src.splitlines():
        line = raw.split("#")[0].split(";")[0].strip()
        if not line:
            continue
        if line.endswith(":"):
            labels[line[:-1].strip()] = len(items) * 4
            continue
        parts = line.replace(",", " ").split()
        op = parts[0].lower()
        args = parts[1:]
        # Expand simple pseudo-instructions
        if op == "mv":
            items.append(("addi", [args[0], args[1], "0"]))
        elif op == "li":
            items.append(("addi", [args[0], "zero", args[1]]))
        elif op == "ret":
            items.append(("jalr", ["zero", "ra", "0"]))
        elif op == "j":
            items.append(("jal", ["zero", args[0]]))
        elif op == "call":
            items.append(("jal", ["ra", args[0]]))
        else:
            items.append((op, args))

    words: list[int] = []
    for idx, (op, a) in enumerate(items):
        pc = idx * 4
        if op == "add":   words.append(enc_r(0x00, r(a[2]), r(a[1]), 0, r(a[0])))
        elif op == "sub": words.append(enc_r(0x20, r(a[2]), r(a[1]), 0, r(a[0])))
        elif op == "sll": words.append(enc_r(0x00, r(a[2]), r(a[1]), 1, r(a[0])))
        elif op == "slt": words.append(enc_r(0x00, r(a[2]), r(a[1]), 2, r(a[0])))
        elif op == "xor": words.append(enc_r(0x00, r(a[2]), r(a[1]), 4, r(a[0])))
        elif op == "srl": words.append(enc_r(0x00, r(a[2]), r(a[1]), 5, r(a[0])))
        elif op == "sra": words.append(enc_r(0x20, r(a[2]), r(a[1]), 5, r(a[0])))
        elif op == "or":  words.append(enc_r(0x00, r(a[2]), r(a[1]), 6, r(a[0])))
        elif op == "and": words.append(enc_r(0x00, r(a[2]), r(a[1]), 7, r(a[0])))
        elif op == "mul":    words.append(enc_r(0x01, r(a[2]), r(a[1]), 0, r(a[0])))
        elif op == "mulh":   words.append(enc_r(0x01, r(a[2]), r(a[1]), 1, r(a[0])))
        elif op == "mulhsu": words.append(enc_r(0x01, r(a[2]), r(a[1]), 2, r(a[0])))
        elif op == "mulhu":  words.append(enc_r(0x01, r(a[2]), r(a[1]), 3, r(a[0])))
        elif op == "div":    words.append(enc_r(0x01, r(a[2]), r(a[1]), 4, r(a[0])))
        elif op == "divu":   words.append(enc_r(0x01, r(a[2]), r(a[1]), 5, r(a[0])))
        elif op == "rem":    words.append(enc_r(0x01, r(a[2]), r(a[1]), 6, r(a[0])))
        elif op == "remu":   words.append(enc_r(0x01, r(a[2]), r(a[1]), 7, r(a[0])))
        elif op == "addi": words.append(enc_i(int(a[2], 0), r(a[1]), 0, r(a[0]), 0b0010011))
        elif op == "slti": words.append(enc_i(int(a[2], 0), r(a[1]), 2, r(a[0]), 0b0010011))
        elif op == "xori": words.append(enc_i(int(a[2], 0), r(a[1]), 4, r(a[0]), 0b0010011))
        elif op == "ori":  words.append(enc_i(int(a[2], 0), r(a[1]), 6, r(a[0]), 0b0010011))
        elif op == "andi": words.append(enc_i(int(a[2], 0), r(a[1]), 7, r(a[0]), 0b0010011))
        elif op == "slli": words.append(enc_i(int(a[2], 0) & 0x1F, r(a[1]), 1, r(a[0]), 0b0010011))
        elif op == "srli": words.append(enc_i(int(a[2], 0) & 0x1F, r(a[1]), 5, r(a[0]), 0b0010011))
        elif op == "lui":   words.append(enc_u(int(a[1], 0), r(a[0]), 0b0110111))
        elif op == "auipc": words.append(enc_u(int(a[1], 0), r(a[0]), 0b0010111))
        elif op == "lw":
            off, base = parse_mem(a[1])
            words.append(enc_i(off, base, 2, r(a[0]), 0b0000011))
        elif op == "sw":
            off, base = parse_mem(a[1])
            words.append(enc_s(off, r(a[0]), base, 2))
        elif op in ("beq", "bne", "blt", "bge", "bltu", "bgeu"):
            f3 = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}[op]
            target = labels[a[2]] if a[2] in labels else int(a[2], 0)
            words.append(enc_b(target - pc, r(a[1]), r(a[0]), f3))
        elif op == "jal":
            target = labels[a[1]] if a[1] in labels else int(a[1], 0)
            words.append(enc_j(target - pc, r(a[0])))
        elif op == "jalr":
            words.append(enc_i(int(a[2], 0), r(a[1]), 0, r(a[0]), 0b1100111))
        elif op == "flw":
            off, base = parse_mem(a[1])
            words.append(enc_i(off, base, 2, fr(a[0]), 0b0000111))
        elif op == "fsw":
            off, base = parse_mem(a[1])
            words.append(enc_s(off, fr(a[0]), base, 2, 0b0100111))
        elif op == "fadd.s":
            words.append(enc_r(0x00, fr(a[2]), fr(a[1]), 0, fr(a[0]), 0b1010011))
        elif op == "fsub.s":
            words.append(enc_r(0x04, fr(a[2]), fr(a[1]), 0, fr(a[0]), 0b1010011))
        elif op == "fmul.s":
            words.append(enc_r(0x08, fr(a[2]), fr(a[1]), 0, fr(a[0]), 0b1010011))
        elif op == "fmv.x.w":
            words.append(enc_r(0x70, 0, fr(a[1]), 0, r(a[0]), 0b1010011))
        elif op == "fmv.w.x":
            words.append(enc_r(0x78, 0, r(a[1]), 0, fr(a[0]), 0b1010011))
        elif op == "ebreak":
            words.append(0x00100073)
        else:
            raise ValueError(f"Instruction RV32I inconnue : {op}")
    return words


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble standard RISC-V RV32I .s -> .hex")
    parser.add_argument("input_s", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("rv32i_prog.hex"))
    args = parser.parse_args()
    words = assemble(args.input_s.read_text(encoding="utf-8"))
    padded = words + [0x00100073] * (1024 - len(words))
    args.output.write_text("\n".join(f"{w:08X}" for w in padded) + "\n", encoding="utf-8")
    print(f"RV32I assembled {args.input_s.name} -> {args.output.name} ({len(words)} instructions, {len(words)*4} bytes)")


if __name__ == "__main__":
    main()
