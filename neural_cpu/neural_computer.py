"""Upgraded Multi-Core Neural Computer:
- Stack (PUSH/POP) + Recursive Functions (CALL/RET) with neural SP
- Virtual 16x16 Pixel Screen (DRAW x, y, color)
- 4-Core parallel execution sharing the trained NeuralCPU weights
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import torch

from neural_cpu import NeuralCPU, decode_lsb, encode_lsb
from neural_vm import NeuralVM


class NeuralCore(NeuralVM):
    """Enhanced 32-bit Neural CPU Core with Stack (PUSH/POP), Functions (CALL/RET), and Pixel Display."""

    def __init__(self, core_id: int, cpu: NeuralCPU, bits: int = 32, ram_size: int = 512, screen_size: int = 16) -> None:
        self.core_id = core_id
        self.screen_size = screen_size
        super().__init__(cpu=cpu, bits=bits, ram_size=ram_size)

    def reset(self) -> None:
        super().reset()
        self.sp = encode_lsb([self.ram_size - 1], 16)  # Stack grows downward from top of RAM
        self.screen = [[0 for _ in range(self.screen_size)] for _ in range(self.screen_size)]

    def _push_tensor(self, val_lsb: torch.Tensor) -> None:
        sp_idx = decode_lsb(self.sp)[0]
        self.ram[sp_idx] = val_lsb.clone()
        one = encode_lsb([1], 16)
        self.sp, _ = self.cpu._ripple_addsub_lsb(self.sp, one, mode_val=1.0)

    def _pop_tensor(self) -> torch.Tensor:
        one = encode_lsb([1], 16)
        self.sp, _ = self.cpu._ripple_addsub_lsb(self.sp, one, mode_val=0.0)
        sp_idx = decode_lsb(self.sp)[0]
        return self.ram[sp_idx].clone()

    @torch.no_grad()
    def run(self, source: str, max_steps: int = 10000, trace: bool = False) -> dict:
        self.reset()
        program, labels = self.assemble(source)
        t0 = time.time()

        while self.steps < max_steps:
            pc_idx = decode_lsb(self.pc)[0]
            if pc_idx >= len(program):
                break
            op, args = program[pc_idx]
            self.steps += 1

            if op == "HALT":
                break
            elif op == "PUSH":
                self._push_tensor(self._get_reg(args[0]))
                self._inc_pc()
            elif op == "POP":
                self.regs[args[0]] = self._pop_tensor()
                self._inc_pc()
            elif op == "CALL":
                # Push return address (PC + 1) onto stack using neural adder
                one = encode_lsb([1], 16)
                ret_pc, _ = self.cpu._ripple_addsub_lsb(self.pc, one, mode_val=0.0)
                ret_32 = encode_lsb([decode_lsb(ret_pc)[0]], self.bits)
                self._push_tensor(ret_32)
                self._set_pc(labels[args[0]])
            elif op == "RET":
                ret_32 = self._pop_tensor()
                self._set_pc(decode_lsb(ret_32)[0])
            elif op == "DRAW":
                # DRAW x, y, color (0 = off, 1 = █, 2 = ▓, 3 = ░)
                x = decode_lsb(self._get_reg(args[0]))[0]
                y = decode_lsb(self._get_reg(args[1]))[0]
                c = decode_lsb(self._get_reg(args[2]))[0]
                if 0 <= x < self.screen_size and 0 <= y < self.screen_size:
                    self.screen[y][x] = c
                self._inc_pc()
            elif op == "MOV":
                self.regs[args[0]] = self._get_reg(args[1]).clone()
                self._inc_pc()
            elif op == "LOAD":
                addr = decode_lsb(self._get_reg(args[1]))[0]
                self.regs[args[0]] = self.ram[addr].clone()
                self._inc_pc()
            elif op == "STORE":
                addr = decode_lsb(self._get_reg(args[1]))[0]
                self.ram[addr] = self._get_reg(args[0]).clone()
                self._inc_pc()
            elif op == "ADD":
                res, _ = self.cpu._ripple_addsub_lsb(self._get_reg(args[1]), self._get_reg(args[2]), mode_val=0.0)
                self.regs[args[0]] = res
                self._inc_pc()
            elif op == "SUB":
                res, _ = self.cpu._ripple_addsub_lsb(self._get_reg(args[1]), self._get_reg(args[2]), mode_val=1.0)
                self.regs[args[0]] = res
                self._inc_pc()
            elif op == "MUL":
                self.regs[args[0]] = self.cpu._mul_trunc_lsb(self._get_reg(args[1]), self._get_reg(args[2]), self.bits)
                self._inc_pc()
            elif op == "DIV":
                q, _ = self.cpu._divmod_lsb(self._get_reg(args[1]), self._get_reg(args[2]))
                self.regs[args[0]] = q
                self._inc_pc()
            elif op == "MOD":
                _, r = self.cpu._divmod_lsb(self._get_reg(args[1]), self._get_reg(args[2]))
                self.regs[args[0]] = r
                self._inc_pc()
            elif op == "SQRT":
                a_val = decode_lsb(self._get_reg(args[1]))[0]
                self.regs[args[0]] = encode_lsb([self.cpu.neural_sqrt([a_val], bits=self.bits)[0]], self.bits)
                self._inc_pc()
            elif op in ("AND", "OR", "XOR"):
                op_id = {"AND": 0, "OR": 1, "XOR": 2}[op]
                self.regs[args[0]] = self.cpu.logic.forward_bits(self._get_reg(args[1]), self._get_reg(args[2]), op_id)
                self._inc_pc()
            elif op == "CMP":
                a, b = self._get_reg(args[0]), self._get_reg(args[1])
                _, lt = self.cpu._ripple_addsub_lsb(a, b, mode_val=1.0)
                _, gt = self.cpu._ripple_addsub_lsb(b, a, mode_val=1.0)
                eq = self.cpu.logic.forward_bits(lt, gt, 4)
                self.lt = bool(lt.item() >= 0.5)
                self.gt = bool(gt.item() >= 0.5)
                self.zf = bool(eq.item() >= 0.5)
                self._inc_pc()
            elif op == "JMP":
                self._set_pc(labels[args[0]])
            elif op == "JZ":
                self._set_pc(labels[args[0]]) if self.zf else self._inc_pc()
            elif op == "JNZ":
                self._set_pc(labels[args[0]]) if not self.zf else self._inc_pc()
            elif op == "JLT":
                self._set_pc(labels[args[0]]) if self.lt else self._inc_pc()
            elif op == "JGT":
                self._set_pc(labels[args[0]]) if self.gt else self._inc_pc()
            elif op == "PRINT":
                self.output_log.append(decode_lsb(self._get_reg(args[0]))[0])
                self._inc_pc()
            else:
                raise ValueError(f"Instruction inconnue : {op}")

        return {
            "core_id": self.core_id,
            "steps": self.steps,
            "elapsed_s": round(time.time() - t0, 3),
            "outputs": self.output_log,
            "screen": self.screen,
        }


def render_screen(screen: list[list[int]]) -> str:
    palette = {0: "  ", 1: "██", 2: "▓▓", 3: "░░"}
    border = "+" + "--" * len(screen[0]) + "+"
    lines = [border]
    for row in screen:
        lines.append("|" + "".join(palette.get(c, "??") for c in row) + "|")
    lines.append(border)
    return "\n".join(lines)


def main() -> None:
    torch.set_num_threads(4)
    ckpt = torch.load(Path(__file__).resolve().parent / "best_neural_cpu.pt", map_location="cpu", weights_only=False)
    cpu = NeuralCPU()
    cpu.load_state_dict(ckpt["model_state_dict"])
    cpu.eval()

    # Core 0: RECURSIVE Factorial(7) = 5040 using CALL / RET / PUSH / POP!
    prog_rec_fact = """
        MOV R0, 7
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
    """

    # Core 1: Fibonacci F(14) = 377
    prog_fib = """
        MOV R0, 0
        MOV R1, 1
        MOV R2, 14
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
    """

    # Core 2: Function-based Sum of Squares 1^2 + 2^2 + ... + 10^2 = 385 using CALL/RET
    prog_sum_sq = """
        MOV R0, 1
        MOV R2, 0
    loop:
        CMP R0, 10
        JGT done
        CALL square
        ADD R2, R2, R1
        ADD R0, R0, 1
        JMP loop
    done:
        PRINT R2
        HALT

    square:
        MUL R1, R0, R0
        RET
    """

    # Core 3: Draw a 16x16 pixel Robot/Smiley face + border onto the virtual screen using neural loops!
    prog_draw = """
        ; Draw top & bottom border (y=0 and y=15)
        MOV R0, 0
    hb:
        CMP R0, 15
        JGT hb_done
        DRAW R0, 0, 1
        DRAW R0, 15, 1
        DRAW 0, R0, 1
        DRAW 15, R0, 1
        ADD R0, R0, 1
        JMP hb
    hb_done:
        ; Draw 2x2 eyes at (4..5, 4..5) and (10..11, 4..5)
        DRAW 4, 4, 2
        DRAW 5, 4, 2
        DRAW 4, 5, 2
        DRAW 5, 5, 2
        DRAW 10, 4, 2
        DRAW 11, 4, 2
        DRAW 10, 5, 2
        DRAW 11, 5, 2
        ; Draw nose at (7..8, 7..8)
        DRAW 7, 7, 3
        DRAW 8, 7, 3
        ; Draw smile (y=11, x=4..11) + corners (3,10) and (12,10)
        DRAW 3, 10, 1
        DRAW 12, 10, 1
        MOV R0, 4
    smile:
        CMP R0, 11
        JGT done
        DRAW R0, 11, 1
        ADD R0, R0, 1
        JMP smile
    done:
        PRINT 1
        HALT
    """

    programs = [
        ("Core 0 — Factorielle RÉCURSIVE 7! (CALL/RET/PUSH/POP)", prog_rec_fact, [5040]),
        ("Core 1 — Fibonacci F(14)", prog_fib, [377]),
        ("Core 2 — Somme des carrés 1²..10² (CALL/RET)", prog_sum_sq, [385]),
        ("Core 3 — Rendu graphique 16x16 pixels (DRAW)", prog_draw, [1]),
    ]

    print("=== LANCEMENT PARALLÈLE SUR 4 CŒURS NEURONAUX (NeuralComputer) ===\n")
    t_par = time.time()
    cores = [NeuralCore(i, cpu, bits=32, ram_size=512, screen_size=16) for i in range(4)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(cores[i].run, programs[i][1]) for i in range(4)]
        results = [f.result() for f in futures]

    wall_time = time.time() - t_par
    total_steps = sum(r["steps"] for r in results)

    for (title, _, expected), res in zip(programs, results):
        ok = res["outputs"] == expected
        print(f"  {title}")
        print(f"    Sortie : {res['outputs']} (attendu {expected}) [{'OK' if ok else 'ERREUR'}] | {res['steps']} instructions en {res['elapsed_s']}s")

    print(f"\nTotal 4 cœurs en parallèle : {total_steps} instructions en {wall_time:.2f}s (temps réel)")
    print("\n=== ÉCRAN VIRTUEL 16x16 DESSINÉ PAR LE CORE 3 ===")
    print(render_screen(results[3]["screen"]))


if __name__ == "__main__":
    main()
