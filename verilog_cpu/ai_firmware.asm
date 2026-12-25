; Firmware IA pour le SoC Verilog (CPU 32-bit + Bus MMIO + DMA + NPU 16x16 + Argmax)
; Compilé avec : python3 soc_compiler.py ai_firmware.asm -o firmware.hex

    NPU_CFG 64, 1        ; Configurer NPU : K=64, ReLU matériel activé
    NPU_START            ; Lancer le DMA + les 256 MAC du NPU 16x16
    NPU_WAIT R2          ; Attendre la fin tout en comptant le travail CPU parallèle dans R2
    NPU_ARGMAX R0, R1    ; Lire la classe gagnante -> R0 et le score -> R1
    HALT
