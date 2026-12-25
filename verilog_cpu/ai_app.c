// Application Mini-C complète exécutée directement sur notre SoC IA Quad-Tile 1 024-MAC + VGA !
void main() {
    // 1. Configurer et lancer le cluster NPU Quad-Tile (64 images en 1 passe matérielle)
    npu_config(64, 1);
    npu_start();
    npu_wait();

    // 2. Boucle C sur 16 images : lire Hardware Argmax, sauvegarder en RAM et sommer
    int i = 0;
    int sum = 0;
    while (i != 16) {
        npu_select(i);
        int pred = npu_argmax();
        dmem[i] = pred;
        sum = sum + pred;
        i = i + 1;
    }

    // 3. Afficher le chiffre reconnu de l'image #0 sur l'écran VGA matériel + pixel or
    npu_select(0);
    int d = npu_argmax();
    fb_digit(d);
    fb_pixel(0x522);

    // 4. Sauvegarder la somme en DMEM[20] et vérifier par if/else + sortie UART
    dmem[20] = sum;
    if (i == 16) {
        uart_print("MINIC OK D=");
        uart_putc(d + 48);
        uart_putc(10);
    } else {
        uart_print("ERR\n");
    }
    halt();
}
