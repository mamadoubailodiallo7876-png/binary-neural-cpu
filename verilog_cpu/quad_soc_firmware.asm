; Firmware for Quad-Tile 1,024-MAC INT8 AI SoC (soc_ai_chip_quad.v)
; Launches 4-channel DMA across 64 images, sleeps in WFI, wakes on NPU_DONE IRQ,
; collects all 64 hardware Argmax predictions into DMEM[0..63], and prints status over UART.

    MOVI R3, 0              ; R3 = IRQ counter
    IRQ_SET isr_done        ; Register ISR and enable hardware IRQs
    NPU_CFG 64, 1           ; K=64 features, ReLU=ON
    NPU_START               ; Launch 4-channel skewed DMA -> 1,024 parallel INT8 MACs!
    WFI                     ; Low-power sleep until NPU_DONE IRQ wakes CPU

    ; Collect all 64 Argmax predictions (4 tiles x 16 rows) into dmem[0..63]
    MOVI R0, 0
loop_read:
    NPU_SELECT R0           ; Select {tile[1:0], row[3:0]} via MMIO 0xFC
    NPU_ARGMAX R1, R2       ; Read hardware Argmax class -> R1, score -> R2
    STORE R1, R0            ; Store prediction into dmem[R0]
    ADDI R0, R0, 1
    CMPI R0, 64
    JNZ loop_read

    ; Keep last image (idx 63) class in R1, total count 64 in R0, IRQ count in R3
    UART_PRINT "QUAD64 OK\n"
    HALT

isr_done:
    ADDI R3, R3, 1
    IRET
