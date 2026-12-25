; Multi-IRQ Real-Time OS Demo Firmware (Periodic Hardware Timer + 16x16 NPU IRQ!)
; R7 = flag NPU terminé (0 -> 1), R2 = compteur de ticks Timer, R0 = chiffre reconnu

    MOVI R7, 0
    MOVI R2, 0
    IRQ_SET isr_dispatch
    TIMER_START 35        ; Interruption Timer matérielle tous les 35 cycles !
    NPU_CFG 64, 1         ; Configurer NPU 16x16 (K=64, ReLU=1)
    NPU_START             ; Démarrer NPU en parallèle du Timer

wait_loop:
    WFI                   ; Dort jusqu'à la prochaine interruption (Timer OU NPU)
    CMPI R7, 1            ; NPU terminé ?
    JNZ wait_loop         ; Si c'était juste un TICK Timer, retourne dormir !
    HALT

isr_dispatch:
    IRQ_CAUSE R6          ; Lire la source matérielle (1 = NPU_DONE, 2 = TIMER_TICK)
    CMPI R6, 1
    JZ isr_npu
    ; --- Source 2 : TIMER_TICK ---
    ADDI R2, R2, 1
    UART_PRINT "TICK\n"
    IRET

isr_npu:
    ; --- Source 1 : NPU_DONE ---
    NPU_ARGMAX R0, R1
    UART_PRINT "NPU="
    ADDI R3, R0, 48
    UART_PUTR R3
    UART_PRINT "\n"
    MOVI R7, 1
    IRET
