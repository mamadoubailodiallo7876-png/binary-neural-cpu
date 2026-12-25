// Application Mini-C : Inférence Deep Learning 2 Couches (MLP 64 -> 16 ReLU -> 10)
// exécutée nativement sur notre SoC IA Quad-Tile 1 024-MAC + Re-Quantizer Matériel + VGA !
void main() {
    // ---- COUCHE 1 : X[64x64] x W1[64x16] -> ReLU (131 072 MACs en 1 passe) ----
    npu_wbank(0);
    npu_config(64, 1);
    npu_start();
    npu_wait();

    // ---- RE-QUANTIZER MATÉRIEL (INT32 >> 8 -> INT8) + WRITEBACK 4 TUILES EN 1 CYCLE ----
    npu_requant(8);

    // ---- COUCHE 2 : H[64x16] x W2[16x16] -> 10 classes (32 768 MACs en 1 passe) ----
    npu_wbank(1);
    npu_config(16, 0);
    npu_start();
    npu_wait();

    // ---- COLLECTE DES 64 PRÉDICTIONS ARGMAX EN RAM (DMEM[0..63]) ----
    int i = 0;
    while (i != 64) {
        npu_select(i);
        dmem[i] = npu_argmax();
        i = i + 1;
    }

    // Afficher le chiffre reconnu de l'image #5 sur l'écran VGA matériel + UART
    npu_select(5);
    int d = npu_argmax();
    fb_digit(d);
    uart_print("MLP2L OK D=");
    uart_putc(d + 48);
    uart_putc(10);
    halt();
}
