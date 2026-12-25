// Programme Mini-C exécuté sur le SoC Flagship Hétérogène (CPU + NPU 1024-MAC + Mini-LLM KV-Cache + VGA + UART) !
void main() {
    // 1. VISION : Lancer le cluster NPU Quad-Tile 1 024-MAC et afficher le chiffre reconnu sur VGA + UART
    npu_config(64, 1);
    npu_start();
    npu_wait();
    npu_select(0);
    int d = npu_argmax();
    fb_digit(d);
    dmem[0] = d;
    uart_print("V=");
    uart_putc(d + 48);
    uart_putc(32);

    // 2. LANGAGE (LLM) : Prompt "AI " (tokens 1, 4, 0) -> génération autorégressive avec KV-Cache O(1) !
    llm_clear();
    llm_push(1);
    llm_push(4);
    llm_push(0);
    uart_print("AI ");
    int i = 0;
    while (i != 5) {
        llm_step();
        llm_wait();
        int tok = llm_tok();
        int ch = llm_ascii();
        llm_push(tok);
        uart_putc(ch);
        i = i + 1;
    }

    // 3. LANGAGE (LLM) : Prompt "NPU" (tokens 7, 9, 12) -> génération autorégressive avec KV-Cache O(1) !
    llm_clear();
    llm_push(7);
    llm_push(9);
    llm_push(12);
    uart_print("NPU");
    int j = 0;
    while (j != 5) {
        llm_step();
        llm_wait();
        int tok2 = llm_tok();
        int ch2 = llm_ascii();
        llm_push(tok2);
        uart_putc(ch2);
        j = j + 1;
    }

    halt();
}
