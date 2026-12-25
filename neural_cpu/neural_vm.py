"""Programmable 32-bit Neural Virtual CPU executing mini-assembly using learned NeuralCPU cells."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from neural_cpu import NeuralCPU, decode_lsb, encode_lsb


class NeuralVM:
    """32-bit programmable CPU whose ALU, logic, comparisons, and PC increment run on NeuralCPU."""

    def __init__(self, cpu: NeuralCPU, bits: int = 32, ram_size: int = 256) -> None:
        self.cpu = cpu
        self.bits = bits
        self.ram_size = ram_size
        self.reset()

    def reset(self) -> None:
        self.regs = {f"R{i}": encode_lsb([0], self.bits) for i in range(8)}
        self.ram = [encode_lsb([0], self.bits) for _ in range(self.ram_size)]
        self.pc = encode_lsb([0], 16)
        self.zf = False
        self.lt = False
        self.gt = False
        self.steps = 0
        self.output_log: list[int] = []

    def _get_reg(self, name: str) -> torch.Tensor:
        if name in self.regs:
            return self.regs[name]
        # Immediate integer literal
        val = int(name)
        return encode_lsb([val], self.bits)

    def _reg_int(self, name: str) -> int:
        return decode_lsb(self.regs[name])[0]

    def _inc_pc(self) -> None:
        one = encode_lsb([1], 16)
        self.pc, _ = self.cpu._ripple_addsub_lsb(self.pc, one, mode_val=0.0)

    def _set_pc(self, addr: int) -> None:
        self.pc = encode_lsb([addr], 16)

    def assemble(self, source: str) -> tuple[list[tuple[str, list[str]]], dict[str, int]]:
        """Parse mini-assembly source into instructions and label -> PC address map."""
        instructions: list[tuple[str, list[str]]] = []
        labels: dict[str, int] = {}

        for raw_line in source.splitlines():
            line = raw_line.split(";")[0].strip()
            if not line:
                continue
            if line.endswith(":"):
                labels[line[:-1].strip()] = len(instructions)
                continue
            parts = line.replace(",", " ").split()
            op = parts[0].upper()
            args = parts[1:]
            instructions.append((op, args))
        return instructions, labels

    @torch.no_grad()
    def run(self, source: str, max_steps: int = 5000, trace: bool = False) -> dict:
        self.reset()
        program, labels = self.assemble(source)
        t0 = time.time()

        while self.steps < max_steps:
            pc_idx = decode_lsb(self.pc)[0]
            if pc_idx >= len(program):
                break
            op, args = program[pc_idx]
            self.steps += 1

            if trace:
                print(f"  PC={pc_idx:2d} | {op:6s} {', '.join(args)}")

            if op == "HALT":
                break
            elif op == "MOV":
                self.regs[args[0]] = self._get_reg(args[1]).clone()
                self._inc_pc()
            elif op == "LOAD":
                # LOAD Rd, addr_or_reg
                addr = decode_lsb(self._get_reg(args[1]))[0]
                self.regs[args[0]] = self.ram[addr].clone()
                self._inc_pc()
            elif op == "STORE":
                # STORE Rs, addr_or_reg
                addr = decode_lsb(self._get_reg(args[1]))[0]
                self.ram[addr] = self._get_reg(args[0]).clone()
                self._inc_pc()
            elif op == "ADD":
                a, b = self._get_reg(args[1]), self._get_reg(args[2])
                res, _ = self.cpu._ripple_addsub_lsb(a, b, mode_val=0.0)
                self.regs[args[0]] = res
                self._inc_pc()
            elif op == "SUB":
                a, b = self._get_reg(args[1]), self._get_reg(args[2])
                res, _ = self.cpu._ripple_addsub_lsb(a, b, mode_val=1.0)
                self.regs[args[0]] = res
                self._inc_pc()
            elif op == "MUL":
                a, b = self._get_reg(args[1]), self._get_reg(args[2])
                self.regs[args[0]] = self.cpu._mul_trunc_lsb(a, b, self.bits)
                self._inc_pc()
            elif op == "DIV":
                a, b = self._get_reg(args[1]), self._get_reg(args[2])
                q, _ = self.cpu._divmod_lsb(a, b)
                self.regs[args[0]] = q
                self._inc_pc()
            elif op == "MOD":
                a, b = self._get_reg(args[1]), self._get_reg(args[2])
                _, r = self.cpu._divmod_lsb(a, b)
                self.regs[args[0]] = r
                self._inc_pc()
            elif op == "SQRT":
                a_val = decode_lsb(self._get_reg(args[1]))[0]
                r_val = self.cpu.neural_sqrt([a_val], bits=self.bits)[0]
                self.regs[args[0]] = encode_lsb([r_val], self.bits)
                self._inc_pc()
            elif op in ("AND", "OR", "XOR"):
                op_id = {"AND": 0, "OR": 1, "XOR": 2}[op]
                a, b = self._get_reg(args[1]), self._get_reg(args[2])
                self.regs[args[0]] = self.cpu.logic.forward_bits(a, b, op_id)
                self._inc_pc()
            elif op == "CMP":
                a, b = self._get_reg(args[0]), self._get_reg(args[1])
                _, lt = self.cpu._ripple_addsub_lsb(a, b, mode_val=1.0)
                _, gt = self.cpu._ripple_addsub_lsb(b, a, mode_val=1.0)
                eq = self.cpu.logic.forward_bits(lt, gt, 4)  # NOR(lt, gt)
                self.lt = bool(lt.item() >= 0.5)
                self.gt = bool(gt.item() >= 0.5)
                self.zf = bool(eq.item() >= 0.5)
                self._inc_pc()
            elif op == "JMP":
                self._set_pc(labels[args[0]])
            elif op == "JZ":
                if self.zf:
                    self._set_pc(labels[args[0]])
                else:
                    self._inc_pc()
            elif op == "JNZ":
                if not self.zf:
                    self._set_pc(labels[args[0]])
                else:
                    self._inc_pc()
            elif op == "JLT":
                if self.lt:
                    self._set_pc(labels[args[0]])
                else:
                    self._inc_pc()
            elif op == "JGT":
                if self.gt:
                    self._set_pc(labels[args[0]])
                else:
                    self._inc_pc()
            elif op == "PRINT":
                self.output_log.append(decode_lsb(self._get_reg(args[0]))[0])
                self._inc_pc()
            else:
                raise ValueError(f"Instruction inconnue : {op}")

        return {
            "steps": self.steps,
            "elapsed_s": round(time.time() - t0, 3),
            "regs": {k: self._reg_int(k) for k in self.regs},
            "outputs": self.output_log,
        }


def demo_programs() -> None:
    torch.set_num_threads(4)
    ckpt = torch.load(Path(__file__).resolve().parent / "best_neural_cpu.pt", map_location="cpu", weights_only=False)
    cpu = NeuralCPU()
    cpu.load_state_dict(ckpt["model_state_dict"])
    cpu.eval()

    vm = NeuralVM(cpu, bits=32, ram_size=256)
    print("=== EXÉCUTION DE 4 PROGRAMMES ASSEMBLEUR SUR LE NEURAL VM (32 bits) ===\n")

    # Program 1: Fibonacci F(15) = 610
    prog_fib = """
        MOV R0, 0       ; a = 0
        MOV R1, 1       ; b = 1
        MOV R2, 15      ; compteur n = 15
    loop:
        CMP R2, 0
        JZ done
        ADD R3, R0, R1  ; c = a + b
        MOV R0, R1      ; a = b
        MOV R1, R3      ; b = c
        SUB R2, R2, 1   ; n -= 1
        JMP loop
    done:
        PRINT R0        ; résultat dans R0 = F(15) = 610
        HALT
    """
    r1 = vm.run(prog_fib)
    print(f"[1] Programme Fibonacci F(15) : R0 = {r1['outputs'][0]} (attendu 610) [{'OK' if r1['outputs'][0] == 610 else 'ERREUR'}] | {r1['steps']} instructions en {r1['elapsed_s']}s")

    # Program 2: Factorial 10! = 3,628,800
    prog_fact = """
        MOV R0, 1       ; resultat = 1
        MOV R1, 10      ; n = 10
    loop:
        CMP R1, 1
        JZ done
        MUL R0, R0, R1  ; resultat *= n
        SUB R1, R1, 1   ; n -= 1
        JMP loop
    done:
        PRINT R0        ; 10! = 3628800
        HALT
    """
    r2 = vm.run(prog_fact)
    print(f"[2] Programme Factorielle 10! : R0 = {r2['outputs'][0]} (attendu 3628800) [{'OK' if r2['outputs'][0] == 3628800 else 'ERREUR'}] | {r2['steps']} instructions en {r2['elapsed_s']}s")

    # Program 3: Euclid GCD(1071, 462) = 21
    prog_gcd = """
        MOV R0, 1071
        MOV R1, 462
    loop:
        CMP R1, 0
        JZ done
        MOD R2, R0, R1  ; r = a % b
        MOV R0, R1      ; a = b
        MOV R1, R2      ; b = r
        JMP loop
    done:
        PRINT R0        ; gcd(1071, 462) = 21
        HALT
    """
    r3 = vm.run(prog_gcd)
    print(f"[3] Programme PGCD(1071, 462) : R0 = {r3['outputs'][0]} (attendu 21) [{'OK' if r3['outputs'][0] == 21 else 'ERREUR'}] | {r3['steps']} instructions en {r3['elapsed_s']}s")

    # Program 4: Store 5 numbers in RAM, loop through RAM with LOAD and compute their sum + sqrt(sum)
    prog_ram = """
        MOV R0, 100
        STORE R0, 0
        MOV R0, 250
        STORE R0, 1
        MOV R0, 400
        STORE R0, 2
        MOV R0, 125
        STORE R0, 3
        MOV R0, 25
        STORE R0, 4

        MOV R1, 0       ; index i = 0
        MOV R2, 0       ; somme = 0
    loop:
        CMP R1, 5
        JZ done
        LOAD R3, R1     ; R3 = RAM[i]
        ADD R2, R2, R3  ; somme += R3
        ADD R1, R1, 1   ; i += 1
        JMP loop
    done:
        SQRT R4, R2     ; R4 = floor(sqrt(900)) = 30
        PRINT R2        ; somme = 900
        PRINT R4        ; sqrt(900) = 30
        HALT
    """
    r4 = vm.run(prog_ram)
    ok4 = r4["outputs"] == [900, 30]
    print(f"[4] Programme RAM + Boucle + SQRT : somme = {r4['outputs'][0]}, √somme = {r4['outputs'][1]} (attendu 900, 30) [{'OK' if ok4 else 'ERREUR'}] | {r4['steps']} instructions en {r4['elapsed_s']}s")


if __name__ == "__main__":
    demo_programs()
