"""4-Core Neural VM Pixel-Art Gallery: 4 assembly programs drawing 16x16 images in parallel."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import torch

from neural_computer import NeuralCore, render_screen
from neural_cpu import NeuralCPU


def make_sprite_program(rows: list[str]) -> str:
    """Compile a 16x16 ASCII sprite (' '=0, '#'=1, 'W'=2, '.'=3) into Neural VM assembly DRAW instructions."""
    charmap = {" ": 0, "#": 1, "W": 2, ".": 3}
    lines = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            c = charmap.get(ch, 0)
            if c != 0:
                lines.append(f"DRAW {x}, {y}, {c}")
    lines.append("PRINT 1")
    lines.append("HALT")
    return "\n".join(lines)


def main() -> None:
    torch.set_num_threads(4)
    ckpt = torch.load(Path(__file__).resolve().parent / "best_neural_cpu.pt", map_location="cpu", weights_only=False)
    cpu = NeuralCPU()
    cpu.load_state_dict(ckpt["model_state_dict"])
    cpu.eval()

    # Core 0: Heart pixel art
    heart_sprite = [
        "                ",
        "   ###    ###   ",
        "  #####  #####  ",
        " ##WWW####WWW## ",
        " #WWWW####WWWW# ",
        " #WW########WW# ",
        " #############  ",
        "  ############  ",
        "   ##########   ",
        "    ########    ",
        "     ######     ",
        "      ####      ",
        "       ##       ",
        "                ",
        "                ",
        "                ",
    ]
    prog_heart = make_sprite_program(heart_sprite)

    # Core 1: Classic Space Invader alien
    invader_sprite = [
        "                ",
        "    #      #    ",
        "     #    #     ",
        "    ########    ",
        "   ##WW##WW##   ",
        "  ############  ",
        "  ############  ",
        "  # ######## #  ",
        "  # #      # #  ",
        "     ##  ##     ",
        "                ",
        "   .   ..   .   ",
        "     .    .     ",
        "  .     .    .  ",
        "                ",
        "                ",
    ]
    prog_invader = make_sprite_program(invader_sprite)

    # Core 2: Algorithmic checkerboard generated dynamically by NEURAL XOR + AND loops!
    prog_xor_pattern = """
        MOV R1, 0       ; y = 0
    loop_y:
        CMP R1, 15
        JGT done
        MOV R0, 0       ; x = 0
    loop_x:
        CMP R0, 15
        JGT next_y
        XOR R2, R0, R1  ; R2 = x XOR y (neural logic cell!)
        AND R3, R2, 1   ; R3 = (x XOR y) & 1
        CMP R3, 0
        JZ skip_draw
        DRAW R0, R1, 1
    skip_draw:
        ADD R0, R0, 1
        JMP loop_x
    next_y:
        ADD R1, R1, 1
        JMP loop_y
    done:
        PRINT 1
        HALT
    """

    # Core 3: Space Rocket with flames
    rocket_sprite = [
        "       ##       ",
        "      ####      ",
        "     ##WW##     ",
        "     #WWWW#     ",
        "    ##WWWW##    ",
        "    ########    ",
        "    ########    ",
        "   ##########   ",
        "  ### #### ###  ",
        " ##   ####   ## ",
        " #   ######   # ",
        "      W..W      ",
        "     .WWWW.     ",
        "      .WW.      ",
        "       ..       ",
        "                ",
    ]
    prog_rocket = make_sprite_program(rocket_sprite)

    tasks = [
        ("Core 0 — Cœur pixel-art", prog_heart),
        ("Core 1 — Space Invader", prog_invader),
        ("Core 2 — Damier algorithmique (x XOR y) en boucle neurale", prog_xor_pattern),
        ("Core 3 — Fusée spatiale", prog_rocket),
    ]

    t0 = time.time()
    cores = [NeuralCore(i, cpu, bits=32, ram_size=512, screen_size=16) for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(cores[i].run, tasks[i][1], 5000) for i in range(4)]
        results = [f.result() for f in futures]

    print(f"=== 4 IMAGES DESSINÉES EN PARALLÈLE SUR LE NEURAL VM ({time.time()-t0:.2f}s) ===")
    for (title, _), res in zip(tasks, results):
        print(f"\n--- {title} ({res['steps']} instructions) ---")
        print(render_screen(res["screen"]))


if __name__ == "__main__":
    main()
