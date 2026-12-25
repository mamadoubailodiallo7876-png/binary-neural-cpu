#!/usr/bin/env python3
"""
Train 100.00% EXACT Multiplier-Free INT8 Neural Control & State Blocks for Silicon 3/4:
  - DFF_I8: 3 -> 4 -> 1 (Synchronous D Flip-Flop / Register Cell, 8/8 states)
  - BR_I8 : 6 -> 12 -> 1 (RISC-V Branch Comparator Unit, 64/64 states)
  - DEC_I8: 12-input RV32IMA + Zicsr Instruction Decoder (4096/4096 states, 16 control wires)
            Trained as 16 dedicated compact INT8 sub-cells (12 -> H_k -> 1) so every
            intermediate accumulator stays strictly inside [-127, +127] with zero overflow
            and W2 in {-2, -1, 0, +1, +2} (ZERO multiplications).

Reuses FA_I8, BW_I8, MX_I8 from neural_alu/neural_extreme_int8_weights.h and exports:
  - neural_silicon/neural_silicon_int8_weights.h
  - neural_silicon/neural_silicon_weights.json
"""
import json
import os
import re
import numpy as np
import torch
import torch.nn as nn


def ste_round_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    q = torch.clamp(torch.round(x), lo, hi)
    return x + (q - x).detach()


class Int8MultiplierFreeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 w1_lim: int = 6, b1_lim: int = 20, w2_lim: int = 2, b2_lim: int = 32):
        super().__init__()
        self.w1_lim = w1_lim
        self.b1_lim = b1_lim
        self.w2_lim = w2_lim
        self.b2_lim = b2_lim
        self.w1 = nn.Parameter(torch.randn(hidden, in_dim) * 1.8)
        self.b1 = nn.Parameter(torch.randn(hidden) * 2.0)
        self.w2 = nn.Parameter(torch.randn(out_dim, hidden) * 1.0)
        self.b2 = nn.Parameter(torch.randn(out_dim) * 1.5)

    def forward(self, x):
        qw1 = ste_round_clamp(self.w1, -float(self.w1_lim), float(self.w1_lim))
        qb1 = ste_round_clamp(self.b1, -float(self.b1_lim), float(self.b1_lim))
        qw2 = ste_round_clamp(self.w2, -float(self.w2_lim), float(self.w2_lim))
        qb2 = ste_round_clamp(self.b2, -float(self.b2_lim), float(self.b2_lim))
        h = torch.relu(x @ qw1.t() + qb1)
        return h @ qw2.t() + qb2

    def export_int8(self):
        return (
            torch.clamp(torch.round(self.w1), -self.w1_lim, self.w1_lim).detach().cpu().numpy().astype(np.int32),
            torch.clamp(torch.round(self.b1), -self.b1_lim, self.b1_lim).detach().cpu().numpy().astype(np.int32),
            torch.clamp(torch.round(self.w2), -self.w2_lim, self.w2_lim).detach().cpu().numpy().astype(np.int32),
            torch.clamp(torch.round(self.b2), -self.b2_lim, self.b2_lim).detach().cpu().numpy().astype(np.int32),
        )


def verify_int8_exact_np(qw1, qb1, qw2, qb2, X_np, Y_np):
    """Vectorized exact integer verification checking strict [-127, 127] bounds at every step."""
    # Layer 1 step-by-step overflow check
    H, IN = qw1.shape
    OUT = qw2.shape[0]
    N = X_np.shape[0]
    acc1 = np.broadcast_to(qb1[None, :], (N, H)).copy()
    max_abs = int(np.max(np.abs(acc1)))
    if max_abs > 127:
        return False, max_abs, 0
    for i in range(IN):
        acc1 += X_np[:, i:i+1] * qw1[None, :, i]
        cur_max = int(np.max(np.abs(acc1)))
        if cur_max > max_abs:
            max_abs = cur_max
        if cur_max > 127:
            return False, max_abs, 0
    h_vals = np.maximum(0, acc1)

    # Layer 2 multiplier-free step-by-step check
    min_margin = 10**9
    for o in range(OUT):
        acc2 = np.full(N, int(qb2[o]), dtype=np.int32)
        cur_max = int(np.max(np.abs(acc2)))
        if cur_max > max_abs:
            max_abs = cur_max
        if cur_max > 127:
            return False, max_abs, 0
        for h in range(H):
            w = int(qw2[o, h])
            hv = h_vals[:, h]
            if w == 1:
                acc2 = acc2 + hv
            elif w == -1:
                acc2 = acc2 - hv
            elif w == 2:
                acc2 = acc2 + hv
                cur_max = int(np.max(np.abs(acc2)))
                if cur_max > max_abs:
                    max_abs = cur_max
                if cur_max > 127:
                    return False, max_abs, 0
                acc2 = acc2 + hv
            elif w == -2:
                acc2 = acc2 - hv
                cur_max = int(np.max(np.abs(acc2)))
                if cur_max > max_abs:
                    max_abs = cur_max
                if cur_max > 127:
                    return False, max_abs, 0
                acc2 = acc2 - hv
            cur_max = int(np.max(np.abs(acc2)))
            if cur_max > max_abs:
                max_abs = cur_max
            if cur_max > 127:
                return False, max_abs, 0
        pred = (acc2 >= 0).astype(np.int32)
        if not np.array_equal(pred, Y_np[:, o]):
            return False, max_abs, 0
        # Margin: for pred=1 require acc2 >= 1; for pred=0 require acc2 <= -1
        signed_m = np.where(pred == 1, acc2, -acc2)
        cur_min = int(np.min(signed_m))
        if cur_min < min_margin:
            min_margin = cur_min
    return (max_abs <= 127 and min_margin >= 1), max_abs, min_margin


def train_int8_cell(name, X_np, Y_np, hidden_candidates,
                    w1_lim=6, b1_lim=20, w2_lim=2, b2_lim=32,
                    epochs=1200, max_restarts=40, lr=0.09, seed_base=1000):
    X_t = torch.tensor(X_np, dtype=torch.float32)
    Y_t = torch.tensor(Y_np, dtype=torch.float32)
    in_dim, out_dim = X_np.shape[1], Y_np.shape[1]
    # Handle class imbalance gently for sparse decoder outputs
    pos_cnt = float(np.sum(Y_np))
    neg_cnt = float(Y_np.size - pos_cnt)
    pw = None
    if out_dim == 1 and pos_cnt > 0 and neg_cnt > 0:
        ratio = max(1.0, min(32.0, neg_cnt / pos_cnt))
        pw = torch.tensor([ratio], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    for hidden in hidden_candidates:
        for seed in range(max_restarts):
            torch.manual_seed(seed_base + hidden * 1009 + seed * 131)
            model = Int8MultiplierFreeMLP(in_dim, hidden, out_dim, w1_lim, b1_lim, w2_lim, b2_lim)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            for epoch in range(epochs):
                opt.zero_grad()
                logits = model(X_t)
                loss = loss_fn(logits, Y_t) + 0.0002 * (model.w1.pow(2).mean() + model.b1.pow(2).mean())
                loss.backward()
                opt.step()
                if (epoch + 1) % 50 == 0:
                    qw1, qb1, qw2, qb2 = model.export_int8()
                    ok, max_abs, margin = verify_int8_exact_np(qw1, qb1, qw2, qb2, X_np, Y_np)
                    if ok:
                        n_params = int(qw1.size + qb1.size + qw2.size + qb2.size)
                        print(
                            f"[PASS] {name:16s} | {in_dim:2d}->{hidden:2d}->{out_dim} ({n_params:3d}p) | "
                            f"exact={len(X_np):4d}/{len(X_np):4d} | max_abs={max_abs:3d}/127 | margin>={margin}"
                        )
                        return qw1, qb1, qw2, qb2, max_abs, margin
    raise RuntimeError(f"Failed to train exact INT8 cell: {name}")


def parse_existing_int8_header(path):
    """Parse FA_I8, BW_I8, MX_I8 from neural_alu/neural_extreme_int8_weights.h."""
    txt = open(path, "r").read()
    blocks = {}
    for prefix in ("FA_I8", "BW_I8", "MX_I8"):
        h = int(re.search(rf"{prefix}_H\s*=\s*(\d+)", txt).group(1))

        def parse_arr(name):
            m = re.search(rf"{prefix}_{name}\[[^\]]+\](?:\[[^\]]+\])?\s*=\s*\{{(.*?)\}};", txt, re.S)
            body = m.group(1)
            rows = re.findall(r"\{([^{}]+)\}", body)
            if rows:
                return [[int(x.strip()) for x in r.split(",") if x.strip()] for r in rows]
            return [int(x.strip()) for x in body.split(",") if x.strip()]

        w1 = parse_arr("W1")
        b1 = parse_arr("B1")
        w2 = parse_arr("W2")
        b2 = parse_arr("B2")
        blocks[prefix] = {
            "in_dim": len(w1[0]),
            "hidden": h,
            "out_dim": len(w2),
            "W1": w1, "B1": b1, "W2": w2, "B2": b2,
        }
    return blocks


def build_dec_table():
    """Exhaustive 4096-row truth table for the 12-input RV32IMA+Zicsr decoder."""
    xs, ys = [], []
    names = [
        "is_lui", "is_auipc", "is_jal", "is_jalr",
        "is_branch", "is_load", "is_store", "is_op_imm",
        "is_op_base", "is_muldiv", "is_fence", "is_amo",
        "is_system", "reg_write", "alu_sub", "valid_inst",
    ]
    for s in range(4096):
        ir0  = (s >> 0) & 1
        ir1  = (s >> 1) & 1
        op   = (s >> 2) & 0x1F
        f3   = (s >> 7) & 0x7
        ir30 = (s >> 10) & 1
        f7_m = (s >> 11) & 1

        is32 = (ir0 == 1 and ir1 == 1)
        is_lui     = int(is32 and op == 0b01101)
        is_auipc   = int(is32 and op == 0b00101)
        is_jal     = int(is32 and op == 0b11011)
        is_jalr    = int(is32 and op == 0b11001 and f3 == 0)
        is_branch  = int(is32 and op == 0b11000 and f3 in (0, 1, 4, 5, 6, 7))
        is_load    = int(is32 and op == 0b00000 and f3 in (0, 1, 2, 4, 5))
        is_store   = int(is32 and op == 0b01000 and f3 in (0, 1, 2))
        is_op_imm  = int(is32 and op == 0b00100)
        is_op_base = int(is32 and op == 0b01100 and f7_m == 0)
        is_muldiv  = int(is32 and op == 0b01100 and f7_m == 1)
        is_fence   = int(is32 and op == 0b00011)
        is_amo     = int(is32 and op == 0b01011 and f3 == 2)
        is_system  = int(is32 and op == 0b11100)

        reg_write  = int(bool(
            is_lui or is_auipc or is_jal or is_jalr or is_load or
            is_op_imm or is_op_base or is_muldiv or is_amo or
            (is_system and f3 != 0)
        ))
        alu_sub = int(bool(
            is_branch or (is_op_base and f3 == 0 and ir30 == 1) or
            ((is_op_imm or is_op_base) and (f3 == 2 or f3 == 3))
        ))
        valid_inst = int(bool(
            is_lui or is_auipc or is_jal or is_jalr or is_branch or
            is_load or is_store or is_op_imm or is_op_base or
            is_muldiv or is_fence or is_amo or is_system
        ))

        xs.append([(s >> b) & 1 for b in range(12)])
        ys.append([
            is_lui, is_auipc, is_jal, is_jalr,
            is_branch, is_load, is_store, is_op_imm,
            is_op_base, is_muldiv, is_fence, is_amo,
            is_system, reg_write, alu_sub, valid_inst,
        ])
    return names, np.array(xs, dtype=np.int32), np.array(ys, dtype=np.int32)


def fmt_c_cell(prefix, qw1, qb1, qw2, qb2, comment):
    H, IN = qw1.shape
    OUT = qw2.shape[0]
    lines = [f"// {comment} ({IN}->{H}->{OUT}, {qw1.size + qb1.size + qw2.size + qb2.size} params)"]
    lines.append(f"static constexpr int {prefix}_H = {H};")
    lines.append(f"static constexpr int8_t {prefix}_W1[{H}][{IN}] = {{")
    for r in range(H):
        lines.append("    {" + ", ".join(str(int(v)) for v in qw1[r]) + "},")
    lines.append("};")
    lines.append(f"static constexpr int8_t {prefix}_B1[{H}] = {{" + ", ".join(str(int(v)) for v in qb1) + "};")
    lines.append(f"static constexpr int8_t {prefix}_W2[{OUT}][{H}] = {{")
    for r in range(OUT):
        lines.append("    {" + ", ".join(str(int(v)) for v in qw2[r]) + "},")
    lines.append("};")
    lines.append(f"static constexpr int8_t {prefix}_B2[{OUT}] = {{" + ", ".join(str(int(v)) for v in qb2) + "};")
    return "\n".join(lines)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    existing_h = os.path.join(root, "neural_alu", "neural_extreme_int8_weights.h")
    base_blocks = parse_existing_int8_header(existing_h)

    # Verify FA_I8, BW_I8, MX_I8 from existing header
    fa_x, fa_y = [], []
    for s in range(16):
        a, b, cin, sub = (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1
        be = b ^ sub
        fa_x.append([a, b, cin, sub])
        fa_y.append([a ^ be ^ cin, (a & be) | (cin & (a ^ be))])
    ok, ma, mg = verify_int8_exact_np(
        np.array(base_blocks["FA_I8"]["W1"], np.int32),
        np.array(base_blocks["FA_I8"]["B1"], np.int32),
        np.array(base_blocks["FA_I8"]["W2"], np.int32),
        np.array(base_blocks["FA_I8"]["B2"], np.int32),
        np.array(fa_x, np.int32), np.array(fa_y, np.int32),
    )
    assert ok, "FA_I8 failed verification!"
    print(f"[REUSED] FA_I8 | 4->6->2 (44p) | exact=16/16 | max_abs={ma}/127 | margin>={mg}")

    bw_x, bw_y = [], []
    for op1 in (0, 1):
        for op0 in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    res = (a & b) if (op1 == 0 and op0 == 0) else (
                        (a | b) if (op1 == 0 and op0 == 1) else (
                            (a ^ b) if (op1 == 1 and op0 == 0) else (1 - (a & b))
                        )
                    )
                    bw_x.append([a, b, op0, op1])
                    bw_y.append([res])
    ok, ma, mg = verify_int8_exact_np(
        np.array(base_blocks["BW_I8"]["W1"], np.int32),
        np.array(base_blocks["BW_I8"]["B1"], np.int32),
        np.array(base_blocks["BW_I8"]["W2"], np.int32),
        np.array(base_blocks["BW_I8"]["B2"], np.int32),
        np.array(bw_x, np.int32), np.array(bw_y, np.int32),
    )
    assert ok, "BW_I8 failed verification!"
    print(f"[REUSED] BW_I8 | 4->5->1 (31p) | exact=16/16 | max_abs={ma}/127 | margin>={mg}")

    mx_x, mx_y = [], []
    for sel in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                mx_x.append([sel, a, b])
                mx_y.append([b if sel else a])
    ok, ma, mg = verify_int8_exact_np(
        np.array(base_blocks["MX_I8"]["W1"], np.int32),
        np.array(base_blocks["MX_I8"]["B1"], np.int32),
        np.array(base_blocks["MX_I8"]["W2"], np.int32),
        np.array(base_blocks["MX_I8"]["B2"], np.int32),
        np.array(mx_x, np.int32), np.array(mx_y, np.int32),
    )
    assert ok, "MX_I8 failed verification!"
    print(f"[REUSED] MX_I8 | 3->4->1 (21p) | exact=8/8 | max_abs={ma}/127 | margin>={mg}")

    # 1. DFF_I8: (we, q_prev, d) -> d if we else q_prev
    dff_x, dff_y = [], []
    for s in range(8):
        we, qp, d = (s >> 2) & 1, (s >> 1) & 1, s & 1
        dff_x.append([we, qp, d])
        dff_y.append([d if we else qp])
    dff_q = train_int8_cell("DFF_I8", np.array(dff_x, np.int32), np.array(dff_y, np.int32),
                            hidden_candidates=[4, 5, 6], w1_lim=6, b1_lim=16, w2_lim=2, b2_lim=24,
                            epochs=1200, max_restarts=30, seed_base=2000)

    # 2. BR_I8: (f3_2, f3_1, f3_0, eq, lt_s, lt_u) -> take_branch
    br_x, br_y = [], []
    for s in range(64):
        f3 = (s >> 3) & 7
        eq, lts, ltu = (s >> 2) & 1, (s >> 1) & 1, s & 1
        if f3 == 0:   take = eq
        elif f3 == 1: take = 1 - eq
        elif f3 == 4: take = lts
        elif f3 == 5: take = 1 - lts
        elif f3 == 6: take = ltu
        elif f3 == 7: take = 1 - ltu
        else:         take = 0
        br_x.append([(f3 >> 2) & 1, (f3 >> 1) & 1, f3 & 1, eq, lts, ltu])
        br_y.append([take])
    br_q = train_int8_cell("BR_I8", np.array(br_x, np.int32), np.array(br_y, np.int32),
                           hidden_candidates=[12, 16], w1_lim=12, b1_lim=24, w2_lim=2, b2_lim=48,
                           epochs=1000, max_restarts=25, lr=0.12, seed_base=3000)

    # 3. DEC_I8: 16 dedicated compact sub-cells (12 -> H_k -> 1), exhaustive 4096/4096
    dec_names, dec_x, dec_y = build_dec_table()
    dec_cells = {}
    total_dec_params = 0

    def train_boosted(cname, y_col, hidden, w1_lim, b1_lim, w2_lim, b2_lim, seeds):
        X_t = torch.tensor(dec_x, dtype=torch.float32)
        Y_t = torch.tensor(y_col, dtype=torch.float32)
        for seed in seeds:
            torch.manual_seed(seed)
            m = Int8MultiplierFreeMLP(12, hidden, 1, w1_lim, b1_lim, w2_lim, b2_lim)
            opt = torch.optim.Adam(m.parameters(), lr=0.08)
            sw = torch.ones_like(Y_t)
            for ep in range(1000):
                opt.zero_grad()
                logits = m(X_t)
                bce = nn.functional.binary_cross_entropy_with_logits(logits, Y_t, reduction="none")
                loss = (bce * sw).mean() + 0.0003 * (m.w1.pow(2).mean() + m.b1.pow(2).mean())
                loss.backward()
                opt.step()
                if (ep + 1) % 25 == 0:
                    qw1, qb1, qw2, qb2 = m.export_int8()
                    ok, ma, mg = verify_int8_exact_np(qw1, qb1, qw2, qb2, dec_x, y_col)
                    if ok:
                        n_params = int(qw1.size + qb1.size + qw2.size + qb2.size)
                        print(
                            f"[PASS] DEC_{cname:12s} | 12->{hidden:2d}->1 ({n_params:3d}p) | "
                            f"exact=4096/4096 | max_abs={ma:3d}/127 | margin>={mg} (boost ep={ep+1} seed={seed})"
                        )
                        return qw1, qb1, qw2, qb2, ma, mg
                    with torch.no_grad():
                        h = np.maximum(0, dec_x @ qw1.T + qb1)
                        pred = ((h @ qw2.T + qb2) >= 0).astype(np.int32)
                        wrong = torch.tensor((pred != y_col).astype(np.float32))
                        sw = torch.clamp(sw * (1.0 + 1.5 * wrong), 1.0, 200.0)
                        sw = sw / sw.mean()
        raise RuntimeError(f"Failed boosted INT8 training for DEC_{cname}")

    boost_cfg = {
        13: (22, 5, 16, 2, 24, [1462] + [777 + s * 137 for s in range(15)]),
        14: (14, 5, 16, 2, 24, [777]  + [777 + s * 137 for s in range(1, 15)]),
        15: (28, 4, 14, 2, 18, [1462] + [777 + s * 137 for s in range(15)]),
    }

    for idx, cname in enumerate(dec_names):
        if idx in boost_cfg:
            h, w1l, b1l, w2l, b2l, seeds = boost_cfg[idx]
            q = train_boosted(cname, dec_y[:, idx:idx+1], h, w1l, b1l, w2l, b2l, seeds)
        else:
            if idx in (0, 1, 2, 7, 8, 9, 10, 12):
                hcands = [2, 4]
            else:
                hcands = [4, 6]
            q = train_int8_cell(
                f"DEC_{cname}", dec_x, dec_y[:, idx:idx+1],
                hidden_candidates=hcands,
                w1_lim=10, b1_lim=32, w2_lim=2, b2_lim=48,
                epochs=800, max_restarts=20, lr=0.12, seed_base=5000 + idx * 173,
            )
        dec_cells[cname] = q
        total_dec_params += int(q[0].size + q[1].size + q[2].size + q[3].size)

    # Also construct unified DEC_I8 block summary for JSON export
    dec_json_sub = []
    for cname in dec_names:
        qw1, qb1, qw2, qb2, ma, mg = dec_cells[cname]
        dec_json_sub.append({
            "name": cname,
            "in_dim": 12,
            "hidden": int(qw1.shape[0]),
            "out_dim": 1,
            "max_abs": int(ma),
            "min_margin": int(mg),
            "W1": qw1.tolist(),
            "B1": qb1.tolist(),
            "W2": qw2.tolist(),
            "B2": qb2.tolist(),
        })

    # Write C++ header neural_silicon/neural_silicon_int8_weights.h
    header_lines = [
        "#pragma once",
        "#include <cstdint>",
        "// Auto-generated by neural_silicon/train_silicon_int8_chip.py",
        "// 100.00% EXACT Multiplier-Free INT8 Neural Silicon 3/4 Weight Bank!",
        "// Every weight W1, B1, B2 is strict int8_t, W2 in {-2,-1,0,+1,+2},",
        "// and EVERY intermediate accumulator stays strictly inside [-127, +127].",
        '#include "../neural_alu/neural_extreme_int8_weights.h"',
        "",
        fmt_c_cell("DFF_I8", dff_q[0], dff_q[1], dff_q[2], dff_q[3],
                   "DFF_I8: Synchronous D Flip-Flop (we, q_prev, d) -> q_next, 8/8 exact"),
        "",
        fmt_c_cell("BR_I8", br_q[0], br_q[1], br_q[2], br_q[3],
                   "BR_I8: RISC-V Branch Comparator (f3[2:0], eq, lt_s, lt_u) -> take, 64/64 exact"),
        "",
        f"// DEC_I8: 12-input RV32IMA+Zicsr Instruction Decoder (16 sub-cells, {total_dec_params} total params, 4096/4096 exact)",
        "static constexpr int DEC_I8_NUM_OUT = 16;",
    ]
    for idx, cname in enumerate(dec_names):
        qw1, qb1, qw2, qb2, _, _ = dec_cells[cname]
        header_lines.append("")
        header_lines.append(fmt_c_cell(f"DEC_I8_{idx}", qw1, qb1, qw2, qb2,
                                       f"DEC_I8[{idx}] {cname}: 4096/4096 exact"))
    header_lines.append("")

    # Build generic descriptor table for easy verification/inspection
    header_lines.append("struct DecSubCellDesc {")
    header_lines.append("    const char* name;")
    header_lines.append("    int hidden;")
    header_lines.append("    const int8_t* w1;")
    header_lines.append("    const int8_t* b1;")
    header_lines.append("    const int8_t* w2;")
    header_lines.append("    int8_t b2;")
    header_lines.append("};")
    header_lines.append("static constexpr DecSubCellDesc DEC_I8_CELLS[16] = {")
    for idx, cname in enumerate(dec_names):
        header_lines.append(
            f'    {{"{cname}", DEC_I8_{idx}_H, &DEC_I8_{idx}_W1[0][0], DEC_I8_{idx}_B1, &DEC_I8_{idx}_W2[0][0], DEC_I8_{idx}_B2[0]}},'
        )
    header_lines.append("};")
    header_lines.append("")

    # Build 16-byte aligned packed arrays for vectorized SSE2 DEC_I8 forward pass
    dec_offs = []
    dec_lens = []
    all_b1 = []
    all_w2 = []
    all_b2 = []
    all_w1_t = [[] for _ in range(12)]
    cur_off = 0
    for cname in dec_names:
        qw1, qb1, qw2, qb2, _, _ = dec_cells[cname]
        h_cnt = int(qw1.shape[0])
        dec_offs.append(cur_off)
        dec_lens.append(h_cnt)
        for h in range(h_cnt):
            all_b1.append(int(qb1[h]))
            all_w2.append(int(qw2[0, h]))
            for i in range(12):
                all_w1_t[i].append(int(qw1[h, i]))
        all_b2.append(int(qb2[0]))
        cur_off += h_cnt

    tot_h = cur_off
    pad_h = ((tot_h + 15) // 16) * 16
    pad_cnt = pad_h - tot_h
    all_b1.extend([0] * pad_cnt)
    all_w2.extend([0] * pad_cnt)
    for i in range(12):
        all_w1_t[i].extend([0] * pad_cnt)

    header_lines.append(f"// Packed 16-byte aligned arrays for SSE2 vectorized DEC_I8 evaluation")
    header_lines.append(f"static constexpr int DEC_I8_TOT_H = {tot_h};")
    header_lines.append(f"static constexpr int DEC_I8_PAD_H = {pad_h};")
    header_lines.append(f"static constexpr int DEC_I8_OFF[16] = {{" + ", ".join(str(v) for v in dec_offs) + "};")
    header_lines.append(f"static constexpr int DEC_I8_LEN[16] = {{" + ", ".join(str(v) for v in dec_lens) + "};")
    header_lines.append(f"alignas(16) static constexpr int8_t DEC_I8_ALL_B1[{pad_h}] = {{" + ", ".join(str(v) for v in all_b1) + "};")
    header_lines.append(f"alignas(16) static constexpr int8_t DEC_I8_ALL_W1[12][{pad_h}] = {{")
    for i in range(12):
        header_lines.append("    {" + ", ".join(str(v) for v in all_w1_t[i]) + "},")
    header_lines.append("};")
    header_lines.append(f"static constexpr int8_t DEC_I8_ALL_W2[{pad_h}] = {{" + ", ".join(str(v) for v in all_w2) + "};")
    header_lines.append(f"static constexpr int8_t DEC_I8_ALL_B2[16] = {{" + ", ".join(str(v) for v in all_b2) + "};")
    header_lines.append("")

    header_path = os.path.join(here, "neural_silicon_int8_weights.h")
    with open(header_path, "w") as f:
        f.write("\n".join(header_lines))

    # Write JSON export for Python stdlib ReRAM/CMOS physics simulator
    payload = {
        "meta": {
            "description": "Multiplier-Free INT8 Neural Silicon 3/4 Weights (100% bit-exact, zero overflow)",
            "w2_domain": [-2, -1, 0, 1, 2],
            "dec_total_params": total_dec_params,
            "dec_output_names": dec_names,
        },
        "blocks": {
            "FA_I8": base_blocks["FA_I8"],
            "BW_I8": base_blocks["BW_I8"],
            "MX_I8": base_blocks["MX_I8"],
            "DFF_I8": {
                "in_dim": 3, "hidden": int(dff_q[0].shape[0]), "out_dim": 1,
                "max_abs": int(dff_q[4]), "min_margin": int(dff_q[5]),
                "W1": dff_q[0].tolist(), "B1": dff_q[1].tolist(),
                "W2": dff_q[2].tolist(), "B2": dff_q[3].tolist(),
            },
            "BR_I8": {
                "in_dim": 6, "hidden": int(br_q[0].shape[0]), "out_dim": 1,
                "max_abs": int(br_q[4]), "min_margin": int(br_q[5]),
                "W1": br_q[0].tolist(), "B1": br_q[1].tolist(),
                "W2": br_q[2].tolist(), "B2": br_q[3].tolist(),
            },
            "DEC_I8": {
                "in_dim": 12, "out_dim": 16,
                "total_params": total_dec_params,
                "subcells": dec_json_sub,
            },
        },
    }
    json_path = os.path.join(here, "neural_silicon_weights.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    tot_params = 44 + 31 + 21 + int(dff_q[0].size + dff_q[1].size + dff_q[2].size + dff_q[3].size) \
        + int(br_q[0].size + br_q[1].size + br_q[2].size + br_q[3].size) + total_dec_params
    print(f"\nExported {header_path}")
    print(f"Exported {json_path}")
    print(f"Total unique trained INT8 parameters across all 6 silicon blocks: {tot_params}")


if __name__ == "__main__":
    main()
