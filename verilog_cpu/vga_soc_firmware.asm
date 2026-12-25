; Firmware: Run Quad-Tile NPU inference, pick predicted digit for image #0,
; render it directly to the Hardware VGA Framebuffer (MMIO 0xFE), and draw a gold corner pixel (0xFD).

    IRQ_SET isr_done
    NPU_CFG 64, 1
    NPU_START
    WFI

    NPU_SELECT 0            ; Select image #0 (Tile 0, Row 0)
    NPU_ARGMAX R0, R1       ; R0 = predicted digit, R1 = score
    FB_DIGIT R0             ; Hardware 5x7 blitter draws predicted digit into 16x16 VRAM!
    MOVI R2, 0x522          ; Color=5 (Gold), Y=2, X=2
    FB_PIXEL R2             ; Draw gold indicator pixel at (2, 2)
    UART_PRINT "VGA OK\n"
    HALT

isr_done:
    IRET
