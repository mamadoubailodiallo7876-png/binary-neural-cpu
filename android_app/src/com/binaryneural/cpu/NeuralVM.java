package com.binaryneural.cpu;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Interactive 32-bit Neural VM in Java executing mini-assembly programs via NeuralALU weights.
 */
public final class NeuralVM {

    private final NeuralALU alu = new NeuralALU();

    private static final class Instr {
        final String op;
        final String[] args;
        Instr(String op, String[] args) { this.op = op; this.args = args; }
    }

    private long getVal(String tok, long[] regs) {
        String t = tok.toUpperCase();
        if (t.length() == 2 && t.charAt(0) == 'R' && t.charAt(1) >= '0' && t.charAt(1) <= '7') {
            return regs[t.charAt(1) - '0'];
        }
        return Long.parseLong(tok);
    }

    private int regIdx(String tok) {
        return tok.toUpperCase().charAt(1) - '0';
    }

    private long neuralOp32(long a, String op, long b) {
        // Call the real NeuralALU with 32-bit width and extract integer result
        String json = alu.computeJson(Long.toString(a & 0xFFFFFFFFL), op, Long.toString(b & 0xFFFFFFFFL), 32);
        int idx = json.indexOf("\"result\":\"");
        if (idx < 0) return 0;
        int start = idx + 10;
        int end = json.indexOf('"', start);
        return new BigInteger(json.substring(start, end)).longValue() & 0xFFFFFFFFL;
    }

    public String runJson(String source) {
        long t0 = System.nanoTime();
        try {
            List<Instr> prog = new ArrayList<>();
            Map<String, Integer> labels = new HashMap<>();

            for (String raw : source.split("\\r?\\n")) {
                int semi = raw.indexOf(';');
                String line = (semi >= 0 ? raw.substring(0, semi) : raw).trim();
                if (line.isEmpty()) continue;
                if (line.endsWith(":")) {
                    labels.put(line.substring(0, line.length() - 1).trim(), prog.size());
                    continue;
                }
                String[] parts = line.replace(',', ' ').trim().split("\\s+");
                String op = parts[0].toUpperCase();
                String[] args = new String[parts.length - 1];
                System.arraycopy(parts, 1, args, 0, args.length);
                prog.add(new Instr(op, args));
            }

            long[] regs = new long[8];
            int[][] screen = new int[16][16];
            boolean drew = false;
            List<Long> outputs = new ArrayList<>();
            int pc = 0, steps = 0, maxSteps = 1200;
            boolean zf = false, lt = false, gt = false;

            while (steps < maxSteps && pc >= 0 && pc < prog.size()) {
                Instr ins = prog.get(pc);
                steps++;
                String op = ins.op;
                if (op.equals("HALT")) {
                    break;
                } else if (op.equals("MOV")) {
                    regs[regIdx(ins.args[0])] = getVal(ins.args[1], regs);
                    pc++;
                } else if (op.equals("ADD")) {
                    regs[regIdx(ins.args[0])] = neuralOp32(getVal(ins.args[1], regs), "+", getVal(ins.args[2], regs));
                    pc++;
                } else if (op.equals("SUB")) {
                    regs[regIdx(ins.args[0])] = neuralOp32(getVal(ins.args[1], regs), "-", getVal(ins.args[2], regs));
                    pc++;
                } else if (op.equals("MUL")) {
                    regs[regIdx(ins.args[0])] = neuralOp32(getVal(ins.args[1], regs), "*", getVal(ins.args[2], regs));
                    pc++;
                } else if (op.equals("DIV")) {
                    regs[regIdx(ins.args[0])] = neuralOp32(getVal(ins.args[1], regs), "/", getVal(ins.args[2], regs));
                    pc++;
                } else if (op.equals("MOD")) {
                    regs[regIdx(ins.args[0])] = neuralOp32(getVal(ins.args[1], regs), "%", getVal(ins.args[2], regs));
                    pc++;
                } else if (op.equals("AND") || op.equals("OR") || op.equals("XOR")) {
                    regs[regIdx(ins.args[0])] = neuralOp32(getVal(ins.args[1], regs), op, getVal(ins.args[2], regs));
                    pc++;
                } else if (op.equals("CMP")) {
                    long a = getVal(ins.args[0], regs), b = getVal(ins.args[1], regs);
                    zf = (a == b); lt = (a < b); gt = (a > b);
                    pc++;
                } else if (op.equals("JMP")) {
                    pc = labels.get(ins.args[0]);
                } else if (op.equals("JZ")) {
                    pc = zf ? labels.get(ins.args[0]) : (pc + 1);
                } else if (op.equals("JNZ")) {
                    pc = !zf ? labels.get(ins.args[0]) : (pc + 1);
                } else if (op.equals("JGT")) {
                    pc = gt ? labels.get(ins.args[0]) : (pc + 1);
                } else if (op.equals("JLT")) {
                    pc = lt ? labels.get(ins.args[0]) : (pc + 1);
                } else if (op.equals("DRAW")) {
                    int x = (int) getVal(ins.args[0], regs);
                    int y = (int) getVal(ins.args[1], regs);
                    int c = (int) getVal(ins.args[2], regs);
                    if (x >= 0 && x < 16 && y >= 0 && y < 16) {
                        screen[y][x] = c;
                        drew = true;
                    }
                    pc++;
                } else if (op.equals("PRINT")) {
                    outputs.add(getVal(ins.args[0], regs));
                    pc++;
                } else {
                    return "{\"ok\":false,\"error\":\"Instruction inconnue : " + op + "\"}";
                }
            }

            double ms = (System.nanoTime() - t0) / 1_000_000.0;
            StringBuilder sb = new StringBuilder();
            sb.append("{\"ok\":true,\"steps\":").append(steps)
              .append(",\"ms\":").append(String.format(java.util.Locale.US, "%.1f", ms))
              .append(",\"drew\":").append(drew)
              .append(",\"outputs\":[");
            for (int i = 0; i < outputs.size(); i++) {
                if (i > 0) sb.append(",");
                sb.append(outputs.get(i));
            }
            sb.append("],\"regs\":[");
            for (int i = 0; i < 8; i++) {
                if (i > 0) sb.append(",");
                sb.append(regs[i]);
            }
            sb.append("],\"screen\":\"");
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++)
                    sb.append(screen[y][x]);
            sb.append("\"}");
            return sb.toString();
        } catch (Exception e) {
            return "{\"ok\":false,\"error\":\"" + String.valueOf(e.getMessage()).replace("\"", "'") + "\"}";
        }
    }
}
