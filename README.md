# Binary Neural CPU & 4-Core Verilog Processor

Projet complet explorant le calcul binaire de l'IA jusqu'au matériel :
1. **IA Arithmétique Binaire 8 bits & 16 bits** (MLP résiduel avec boucle d'auto-amélioration)
2. **Neural ALU N-bits (8 → 512 bits)** : **1 640 paramètres**, **100,00 % exact** sur `+`, `-`, `×`, `÷`, `%`, `√`, `^` et `powmod`
3. **Neural CPU & Neural Computer 4 cœurs** : 5 modules neuronaux appris (Logique, Comparaisons & Tri, Théorie des nombres, Virgule fixe Q16.16 + `sin/cos/exp/ln`, Correction d'erreurs Hamming(7,4)), registres, RAM, pile (`CALL`/`RET`/`PUSH`/`POP`) et écran virtuel 16×16
4. **Processeur Matériel 32 bits & 4 Cœurs en Verilog** : synthétisable FPGA, simulé avec Icarus Verilog (`4.00x` speedup, `4.0 IPC`)

## Structure du dépôt

```text
binary_ai/
├── dataset.py / model.py / train_self_improve.py / predict.py   # MLP 8 bits auto-améliorant (98,02% exact)
├── v16/                                                         # MLP 16 bits auto-améliorant
├── neural_alu/
│   ├── neural_alu.py            # Neural ALU 16 bits (1 640 paramètres, 100% exact)
│   ├── neural_alu_nbit.py       # Généralisation N-bits (testé 100% exact en 8..512 bits)
│   ├── neural_alu_extended.py   # Modulo (%), Racine carrée (√), Puissance (^), PowMod
│   ├── stress_test.py           # Stress test sévère (1 043/1 043 exact + test au bruit)
│   └── best_neural_alu_16bit.pt # Poids entraînés (1 640 paramètres)
├── neural_cpu/
│   ├── neural_cpu.py            # 5 modules neuronaux (AddSub, Logic, Mux, Hamming ECC, SciNet)
│   ├── train_cpu.py / test_cpu.py
│   ├── neural_vm.py             # Mini-CPU programmable 32 bits (assembleur + RAM)
│   ├── neural_computer.py       # Neural Computer 4 cœurs + pile CALL/RET + écran 16×16
│   └── best_neural_cpu.pt       # Poids entraînés du NeuralCPU
└── verilog_cpu/
    ├── alu32.v                  # ALU matérielle 32 bits synthétisable
    ├── cpu32.v                  # Cœur RISC 32 bits (28 instructions, 8 registres, pile)
    ├── multicore_cpu32.v        # Processeur matériel 4 cœurs + barrière + réducteur
    ├── tb_cpu32.v               # Banc de test monocœur (4/4 PASS)
    └── tb_multicore_cpu32.v     # Banc de test 4 cœurs (2/2 PASS, 4.00x speedup)
```

## Exécution rapide

### Python (PyTorch)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy

# Neural ALU 256 bits (1 640 paramètres, 100% exact)
python3 neural_alu/neural_alu_nbit.py --bits 256

# Neural Computer 4 cœurs + écran 16x16
python3 neural_cpu/neural_computer.py
```

### Simulation matérielle Verilog (Icarus Verilog)
```bash
cd verilog_cpu
iverilog -g2012 -o multicore_sim alu32.v cpu32.v multicore_cpu32.v tb_multicore_cpu32.v
vvp multicore_sim
```
