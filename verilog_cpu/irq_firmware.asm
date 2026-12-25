; Interrupt-Driven Firmware (WFI low-power sleep + Hardware NPU_DONE IRQ + IRET!)
; Compilé avec : python3 soc_compiler.py irq_firmware.asm -o irq_firmware.hex

    IRQ_SET isr_npu_done   ; Enregistrer l'ISR matériel sur MMIO 0xF7 & activer IRQ (0xF8)
    UART_PRINT "CPU: SLEEP (WFI)\n"
    NPU_CFG 64, 1          ; Configurer NPU 16x16 (K=64, ReLU=1)
    NPU_START              ; Démarrer DMA + 256 MAC
    WFI                    ; CPU en veille basse conso jusqu'à l'interruption matérielle !
    ; --- Reprise automatique après IRET ---
    MOVI R2, 777           ; Prouve que le CPU est bien revenu après IRET !
    UART_PRINT "CPU: RESUMED OK\n"
    HALT

isr_npu_done:
    NPU_ARGMAX R0, R1      ; Lire le chiffre reconnu par le NPU
    UART_PRINT "IRQ! DIGIT="
    ADDI R3, R0, 48
    UART_PUTR R3
    UART_PRINT "\n"
    IRET                   ; Retour matériel au PC sauvegardé dans EPC !
