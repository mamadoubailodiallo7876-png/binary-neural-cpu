"""Firmware Assembler / Compiler for the Verilog AI SoC (soc_ai_chip.v).

Compiles human-readable .asm (with high-level NPU macros) into 32-bit hex machine code
loaded directly by Verilog via $readmemh("firmware.hex", dut.imem).
"""

from __future__ import annotations

import argparse
from pathlib import Path

OPCODES = {
    "HALT":  0,
    "MOVI":  1,
    "MOV":   2,
    "ADD":   3,
    "ADDI":  4,
    "SUB":   5,
    "LOAD":  15,
    "STORE": 16,
    "CMPI":  18,
    "JMP":   19,
    "JZ":    20,
    "JNZ":   21,
    "WFI":   22,
    "IRET":  23,
}


def reg_id(tok: str) -> int:
    tok = tok.upper()
    if not (len(tok) == 2 and tok[0] == "R" and tok[1].isdigit() and 0 <= int(tok[1]) <= 7):
        raise ValueError(f"Registre invalide : {tok} (attendu R0..R7)")
    return int(tok[1])


def parse_int(tok: str) -> int:
    return int(tok, 0)


def pack(op: int, rd: int = 0, ra: int = 0, rb: int = 0, imm: int = 0) -> int:
    return ((op & 0x1F) << 27) | ((rd & 0x7) << 24) | ((ra & 0x7) << 21) | ((rb & 0x7) << 18) | (imm & 0x3FFFF)


def expand_macros(lines: list[str]) -> list[str]:
    """Expand high-level NPU, UART, and IRQ macros into native SoC MMIO instructions."""
    out: list[str] = []
    macro_id = 0
    for raw in lines:
        clean = raw.split(";")[0].strip()
        if not clean:
            continue
        parts = clean.replace(",", " ").split()
        op = parts[0].upper()

        if op == "NPU_CFG":
            k_dim, relu_en = parts[1], parts[2]
            out += [
                f"MOVI R4, {k_dim}",
                "MOVI R5, 0xF0",
                "STORE R4, R5",
                f"MOVI R4, {relu_en}",
                "MOVI R5, 0xF1",
                "STORE R4, R5",
            ]
        elif op == "NPU_START":
            out += [
                "MOVI R4, 1",
                "MOVI R5, 0xF2",
                "STORE R4, R5",
            ]
        elif op == "NPU_WAIT":
            cnt_reg = parts[1]
            lbl = f"__npu_wait_{macro_id}"
            macro_id += 1
            out += [
                f"MOVI {cnt_reg}, 0",
                "MOVI R5, 0xF3",
                f"{lbl}:",
                f"ADDI {cnt_reg}, {cnt_reg}, 1",
                "LOAD R6, R5",
                "CMPI R6, 2",
                f"JNZ {lbl}",
            ]
        elif op == "NPU_ARGMAX":
            cls_reg, score_reg = parts[1], parts[2]
            out += [
                "MOVI R5, 0xF4",
                f"LOAD {cls_reg}, R5",
                "MOVI R5, 0xF5",
                f"LOAD {score_reg}, R5",
            ]
        elif op == "IRQ_SET":
            # IRQ_SET isr_label -> register ISR vector (0xF7) and enable IRQ (0xF8)
            isr_lbl = parts[1]
            out += [
                f"MOVI R4, {isr_lbl}",
                "MOVI R5, 0xF7",
                "STORE R4, R5",
                "MOVI R4, 1",
                "MOVI R5, 0xF8",
                "STORE R4, R5",
            ]
        elif op == "TIMER_START":
            # TIMER_START period -> set MMIO 0xF9 and enable 0xFA
            period = parts[1]
            out += [
                f"MOVI R4, {period}",
                "MOVI R5, 0xF9",
                "STORE R4, R5",
                "MOVI R4, 1",
                "MOVI R5, 0xFA",
                "STORE R4, R5",
            ]
        elif op == "IRQ_CAUSE":
            # IRQ_CAUSE Rd -> read MMIO 0xFB (1=NPU, 2=TIMER)
            dst_reg = parts[1]
            out += [
                "MOVI R5, 0xFB",
                f"LOAD {dst_reg}, R5",
            ]
        elif op == "UART_PRINT":
            q1 = clean.find('"')
            q2 = clean.rfind('"')
            text = clean[q1 + 1 : q2].replace("\\n", "\n")
            out.append("MOVI R5, 0xF6")
            for ch in text:
                out.append(f"MOVI R4, {ord(ch)}")
                out.append("STORE R4, R5")
        elif op == "UART_PUTR":
            src_reg = parts[1]
            out += [
                "MOVI R5, 0xF6",
                f"STORE {src_reg}, R5",
            ]
        elif op == "NPU_SELECT":
            # NPU_SELECT Rx_or_imm -> select image 0..63 ({tile[1:0], row[3:0]}) at MMIO 0xFC
            arg = parts[1]
            if arg.upper().startswith("R") and len(arg) == 2 and arg[1].isdigit():
                out += [
                    "MOVI R5, 0xFC",
                    f"STORE {arg.upper()}, R5",
                ]
            else:
                out += [
                    f"MOVI R4, {arg}",
                    "MOVI R5, 0xFC",
                    "STORE R4, R5",
                ]
        elif op == "FB_PIXEL":
            # FB_PIXEL Rx -> write {color[3:0], y[3:0], x[3:0]} to MMIO 0xFD
            src_reg = parts[1]
            out += [
                "MOVI R5, 0xFD",
                f"STORE {src_reg}, R5",
            ]
        elif op == "FB_DIGIT":
            # FB_DIGIT Rx -> render hardware 5x7 digit glyph (0..9) at MMIO 0xFE
            src_reg = parts[1]
            out += [
                "MOVI R5, 0xFE",
                f"STORE {src_reg}, R5",
            ]
        elif op == "FB_CLEAR":
            out += [
                "MOVI R4, 1",
                "MOVI R5, 0xFF",
                "STORE R4, R5",
            ]
        elif op == "NPU_WBANK":
            bank = parts[1]
            out += [
                f"MOVI R4, {bank}",
                "MOVI R5, 0xEE",
                "STORE R4, R5",
            ]
        elif op == "NPU_REQUANT":
            shift = parts[1]
            out += [
                f"MOVI R4, {shift}",
                "MOVI R5, 0xEF",
                "STORE R4, R5",
            ]
        elif op == "LLM_CLEAR":
            out += [
                "MOVI R4, 1",
                "MOVI R5, 0xE8",
                "STORE R4, R5",
            ]
        elif op == "LLM_PUSH":
            arg = parts[1]
            if arg.upper().startswith("R") and len(arg) == 2 and arg[1].isdigit():
                out += [
                    "MOVI R5, 0xE9",
                    f"STORE {arg.upper()}, R5",
                ]
            else:
                out += [
                    f"MOVI R4, {arg}",
                    "MOVI R5, 0xE9",
                    "STORE R4, R5",
                ]
        elif op == "LLM_STEP":
            out += [
                "MOVI R4, 1",
                "MOVI R5, 0xEA",
                "STORE R4, R5",
            ]
        elif op == "LLM_WAIT":
            lbl = f"__llm_wait_{macro_id}"
            macro_id += 1
            out += [
                "MOVI R5, 0xEB",
                f"{lbl}:",
                "LOAD R6, R5",
                "CMPI R6, 2",
                f"JNZ {lbl}",
            ]
        else:
            out.append(clean)
    return out


def compile_asm(source: str) -> list[int]:
    expanded = expand_macros(source.splitlines())
    labels: dict[str, int] = {}
    instructions: list[tuple[str, list[str]]] = []

    for line in expanded:
        if line.endswith(":"):
            labels[line[:-1].strip()] = len(instructions)
            continue
        parts = line.replace(",", " ").split()
        instructions.append((parts[0].upper(), parts[1:]))

    words: list[int] = []
    for op_name, args in instructions:
        if op_name not in OPCODES:
            raise ValueError(f"Instruction inconnue : {op_name}")
        op = OPCODES[op_name]
        if op_name in ("HALT", "WFI", "IRET"):
            words.append(pack(op))
        elif op_name == "MOVI":
            val = labels[args[1]] if args[1] in labels else parse_int(args[1])
            words.append(pack(op, rd=reg_id(args[0]), imm=val))
        elif op_name == "MOV":
            words.append(pack(op, rd=reg_id(args[0]), ra=reg_id(args[1])))
        elif op_name in ("ADD", "SUB"):
            words.append(pack(op, rd=reg_id(args[0]), ra=reg_id(args[1]), rb=reg_id(args[2])))
        elif op_name == "ADDI":
            words.append(pack(op, rd=reg_id(args[0]), ra=reg_id(args[1]), imm=parse_int(args[2])))
        elif op_name == "LOAD":
            words.append(pack(op, rd=reg_id(args[0]), ra=reg_id(args[1])))
        elif op_name == "STORE":
            words.append(pack(op, ra=reg_id(args[0]), rb=reg_id(args[1])))
        elif op_name == "CMPI":
            words.append(pack(op, ra=reg_id(args[0]), imm=parse_int(args[1])))
        elif op_name in ("JMP", "JZ", "JNZ"):
            target = labels[args[0]] if args[0] in labels else parse_int(args[0])
            words.append(pack(op, imm=target))
    return words


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile .asm firmware into 32-bit hex for Verilog SoC")
    parser.add_argument("input_asm", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("firmware.hex"))
    args = parser.parse_args()

    words = compile_asm(args.input_asm.read_text(encoding="utf-8"))
    # Pad ROM to 256 words with HALT (0x00000000)
    padded = words + [0] * (256 - len(words))
    args.output.write_text("\n".join(f"{w:08X}" for w in padded) + "\n", encoding="utf-8")
    print(f"Compiled {args.input_asm.name} -> {args.output.name} ({len(words)} instructions, {len(words)*4} bytes)")


if __name__ == "__main__":
    main()
