; Bootloader Firmware pour le SoC IA Verilog (CPU 32-bit + UART TX + DMA + NPU 16x16 + Argmax)
; Compilé avec : python3 soc_compiler.py bootloader.asm -o bootloader.hex

    UART_PRINT "=== BINARY NEURAL SOC v1.0 ===\n"
    UART_PRINT "NPU 16x16: START\n"
    NPU_CFG 64, 1
    NPU_START
    NPU_WAIT R2
    NPU_ARGMAX R0, R1
    UART_PRINT "NPU DONE! DIGIT="
    ADDI R3, R0, 48      ; Convertir chiffre 0..9 en ASCII '0'..'9'
    UART_PUTR R3
    UART_PRINT "\nREADY.\n"
    HALT
