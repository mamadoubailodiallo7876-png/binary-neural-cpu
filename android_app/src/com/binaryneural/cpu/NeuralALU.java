package com.binaryneural.cpu;

import java.math.BigInteger;

/**
 * Offline N-bit Neural ALU running exact exported PyTorch neural weights (AddSub, Logic, Mux).
 */
public final class NeuralALU {

    private long cellCalls = 0;

    private static float gelu(float x) {
        double d = x;
        return (float) (0.5 * d * (1.0 + Math.tanh(0.7978845608028654 * (d + 0.044715 * d * d * d))));
    }

    private int addSubBit(int a, int b, int c, int m, int[] carryOut) {
        cellCalls++;
        final float[] w1 = NeuralWeights.ADDSUB_W1;
        final float[] b1 = NeuralWeights.ADDSUB_B1;
        final float[] w2 = NeuralWeights.ADDSUB_W2;
        final float[] b2 = NeuralWeights.ADDSUB_B2;
        final float[] w3 = NeuralWeights.ADDSUB_W3;
        final float[] b3 = NeuralWeights.ADDSUB_B3;

        float[] h1 = new float[32];
        for (int i = 0; i < 32; i++) {
            int o = i * 4;
            h1[i] = gelu(b1[i] + w1[o] * a + w1[o + 1] * b + w1[o + 2] * c + w1[o + 3] * m);
        }
        float[] h2 = new float[32];
        for (int i = 0; i < 32; i++) {
            int o = i * 32;
            float s = b2[i];
            for (int j = 0; j < 32; j++) s += w2[o + j] * h1[j];
            h2[i] = gelu(s);
        }
        float o0 = b3[0], o1 = b3[1];
        for (int j = 0; j < 32; j++) {
            o0 += w3[j] * h2[j];
            o1 += w3[32 + j] * h2[j];
        }
        carryOut[0] = (o1 >= 0.0f) ? 1 : 0;
        return (o0 >= 0.0f) ? 1 : 0;
    }

    private int logicBit(int a, int b, int opId) {
        cellCalls++;
        final float[] w1 = NeuralWeights.LOGIC_W1;
        final float[] b1 = NeuralWeights.LOGIC_B1;
        final float[] w2 = NeuralWeights.LOGIC_W2;
        final float[] b2 = NeuralWeights.LOGIC_B2;
        final float[] w3 = NeuralWeights.LOGIC_W3;
        final float[] b3 = NeuralWeights.LOGIC_B3;

        int o2 = (opId >> 2) & 1, o1 = (opId >> 1) & 1, o0 = opId & 1;
        float[] h1 = new float[40];
        for (int i = 0; i < 40; i++) {
            int o = i * 5;
            h1[i] = gelu(b1[i] + w1[o] * a + w1[o + 1] * b + w1[o + 2] * o2 + w1[o + 3] * o1 + w1[o + 4] * o0);
        }
        float[] h2 = new float[40];
        for (int i = 0; i < 40; i++) {
            int o = i * 40;
            float s = b2[i];
            for (int j = 0; j < 40; j++) s += w2[o + j] * h1[j];
            h2[i] = gelu(s);
        }
        float out = b3[0];
        for (int j = 0; j < 40; j++) out += w3[j] * h2[j];
        return (out >= 0.0f) ? 1 : 0;
    }

    private int muxBit(int cond, int x1, int x0) {
        cellCalls++;
        final float[] w1 = NeuralWeights.MUX_W1;
        final float[] b1 = NeuralWeights.MUX_B1;
        final float[] w2 = NeuralWeights.MUX_W2;
        final float[] b2 = NeuralWeights.MUX_B2;

        float[] h1 = new float[24];
        for (int i = 0; i < 24; i++) {
            int o = i * 3;
            h1[i] = gelu(b1[i] + w1[o] * cond + w1[o + 1] * x1 + w1[o + 2] * x0);
        }
        float out = b2[0];
        for (int j = 0; j < 24; j++) out += w2[j] * h1[j];
        return (out >= 0.0f) ? 1 : 0;
    }

    private static int[] toBitsLsb(BigInteger v, int width) {
        int[] bits = new int[width];
        for (int i = 0; i < width; i++) {
            bits[i] = v.testBit(i) ? 1 : 0;
        }
        return bits;
    }

    private static BigInteger fromBitsLsb(int[] bits) {
        BigInteger v = BigInteger.ZERO;
        for (int i = bits.length - 1; i >= 0; i--) {
            v = v.shiftLeft(1);
            if (bits[i] != 0) v = v.or(BigInteger.ONE);
        }
        return v;
    }

    private static String toBinStr(BigInteger v, int width) {
        String s = v.abs().toString(2);
        if (s.length() < width) {
            StringBuilder sb = new StringBuilder(width);
            for (int i = 0; i < width - s.length(); i++) sb.append('0');
            sb.append(s);
            s = sb.toString();
        }
        return (v.signum() < 0 ? "-" : "") + s;
    }

    private int[] rippleAddSub(int[] a, int[] b, int mode, int[] carryOut) {
        int w = a.length;
        int[] out = new int[w];
        int[] c = new int[]{0};
        for (int i = 0; i < w; i++) {
            out[i] = addSubBit(a[i], b[i], c[0], mode, c);
        }
        carryOut[0] = c[0];
        return out;
    }

    private int[] mulTrunc(int[] a, int[] b, int outWidth) {
        int[] acc = new int[outWidth];
        int[] dummy = new int[1];
        for (int i = 0; i < Math.min(b.length, outWidth); i++) {
            if (b[i] == 0) continue;
            int maxK = Math.min(a.length, outWidth - i);
            int segLen = Math.min(maxK + 1, outWidth - i);
            int[] segAcc = new int[segLen];
            int[] segPart = new int[segLen];
            System.arraycopy(acc, i, segAcc, 0, segLen);
            for (int k = 0; k < maxK; k++) {
                segPart[k] = logicBit(a[k], b[i], 0); // learned AND
            }
            int[] updated = rippleAddSub(segAcc, segPart, 0, dummy);
            System.arraycopy(updated, 0, acc, i, segLen);
        }
        return acc;
    }

    private int[][] divMod(int[] a, int[] b) {
        int w = a.length;
        int[] bExt = new int[w + 1];
        System.arraycopy(b, 0, bExt, 0, w);
        int[] rem = new int[w + 1];
        int[] quot = new int[w];
        int[] borrow = new int[1];

        for (int pos = w - 1; pos >= 0; pos--) {
            for (int k = w; k >= 1; k--) rem[k] = rem[k - 1];
            rem[0] = a[pos];
            int[] trial = rippleAddSub(rem, bExt, 1, borrow);
            for (int k = 0; k <= w; k++) {
                rem[k] = muxBit(borrow[0], rem[k], trial[k]);
            }
            quot[pos] = muxBit(borrow[0], 0, 1);
        }
        int[] remOut = new int[w];
        System.arraycopy(rem, 0, remOut, 0, w);
        return new int[][]{quot, remOut};
    }

    private int[] neuralSqrt(int[] a, int bits) {
        int half = bits / 2;
        int remW = half + 3;
        int[] rem = new int[remW];
        int[] root = new int[half];
        int[] sub = new int[remW];
        int[] borrow = new int[1];

        for (int k = half - 1; k >= 0; k--) {
            for (int j = remW - 1; j >= 2; j--) rem[j] = rem[j - 2];
            rem[1] = a[2 * k + 1];
            rem[0] = a[2 * k];

            sub[0] = 1;
            sub[1] = 0;
            System.arraycopy(root, 0, sub, 2, half);
            sub[remW - 1] = 0;

            int[] trial = rippleAddSub(rem, sub, 1, borrow);
            for (int j = 0; j < remW; j++) {
                rem[j] = muxBit(borrow[0], rem[j], trial[j]);
            }
            int qbit = muxBit(borrow[0], 0, 1);
            for (int j = half - 1; j >= 1; j--) root[j] = root[j - 1];
            root[0] = qbit;
        }
        return root;
    }

    private int[] neuralPow(BigInteger aVal, int exp, int outBits) {
        int expBits = Math.max(1, 32 - Integer.numberOfLeadingZeros(exp));
        int[] base = toBitsLsb(aVal, outBits);
        int[] res = toBitsLsb(BigInteger.ONE, outBits);
        for (int i = 0; i < expBits; i++) {
            int eb = (exp >> i) & 1;
            if (eb == 1) {
                int[] prod = mulTrunc(res, base, outBits);
                for (int k = 0; k < outBits; k++) {
                    res[k] = muxBit(eb, prod[k], res[k]);
                }
            }
            if (i < expBits - 1) {
                base = mulTrunc(base, base, outBits);
            }
        }
        return res;
    }

    public String computeJson(String aStr, String op, String bStr, int bits) {
        long t0 = System.nanoTime();
        cellCalls = 0;
        try {
            BigInteger maxVal = BigInteger.ONE.shiftLeft(bits).subtract(BigInteger.ONE);
            BigInteger a = new BigInteger(aStr.trim());
            BigInteger b = op.equals("sqrt") ? BigInteger.ZERO : new BigInteger(bStr.trim());

            if (a.signum() < 0 || a.compareTo(maxVal) > 0) {
                return errJson("A doit être entre 0 et 2^" + bits + "-1");
            }
            if (!op.equals("sqrt") && (b.signum() < 0 || b.compareTo(maxVal) > 0)) {
                return errJson("B doit être entre 0 et 2^" + bits + "-1");
            }
            if ((op.equals("/") || op.equals("%")) && b.equals(BigInteger.ZERO)) {
                return errJson("Division par zéro impossible");
            }

            int[] aBits = toBitsLsb(a, bits);
            int[] bBits = toBitsLsb(b, bits);
            BigInteger result;
            int outWidth = bits;

            if (op.equals("+")) {
                int[] c = new int[1];
                int[] sum = rippleAddSub(aBits, bBits, 0, c);
                int[] full = new int[bits + 1];
                System.arraycopy(sum, 0, full, 0, bits);
                full[bits] = c[0];
                result = fromBitsLsb(full);
                outWidth = bits + 1;
            } else if (op.equals("-")) {
                int[] br = new int[1];
                int[] d1 = rippleAddSub(aBits, bBits, 1, br);
                int[] d2 = rippleAddSub(bBits, aBits, 1, new int[1]);
                int[] mag = new int[bits];
                for (int i = 0; i < bits; i++) mag[i] = muxBit(br[0], d2[i], d1[i]);
                result = fromBitsLsb(mag);
                if (br[0] == 1) result = result.negate();
            } else if (op.equals("*")) {
                outWidth = bits * 2;
                result = fromBitsLsb(mulTrunc(aBits, bBits, outWidth));
            } else if (op.equals("/")) {
                result = fromBitsLsb(divMod(aBits, bBits)[0]);
            } else if (op.equals("%")) {
                result = fromBitsLsb(divMod(aBits, bBits)[1]);
            } else if (op.equals("sqrt")) {
                result = fromBitsLsb(neuralSqrt(aBits, bits));
                outWidth = bits / 2;
            } else if (op.equals("^")) {
                int exp = b.intValue();
                if (b.compareTo(BigInteger.valueOf(255)) > 0) {
                    return errJson("Pour A^B, choisis un exposant B <= 255");
                }
                outWidth = Math.min(256, Math.max(bits, 64));
                result = fromBitsLsb(neuralPow(a, exp, outWidth));
            } else if (op.equals("AND") || op.equals("OR") || op.equals("XOR")) {
                int lid = op.equals("AND") ? 0 : (op.equals("OR") ? 1 : 2);
                int[] out = new int[bits];
                for (int i = 0; i < bits; i++) out[i] = logicBit(aBits[i], bBits[i], lid);
                result = fromBitsLsb(out);
            } else {
                return errJson("Opération inconnue: " + op);
            }

            double ms = (System.nanoTime() - t0) / 1_000_000.0;
            return "{\"ok\":true"
                    + ",\"result\":\"" + result.toString() + "\""
                    + ",\"aBin\":\"" + toBinStr(a, bits) + "\""
                    + ",\"bBin\":\"" + toBinStr(b, bits) + "\""
                    + ",\"resBin\":\"" + toBinStr(result, outWidth) + "\""
                    + ",\"cells\":" + cellCalls
                    + ",\"ms\":" + String.format(java.util.Locale.US, "%.2f", ms)
                    + "}";
        } catch (Exception e) {
            return errJson("Entrée invalide: " + e.getMessage());
        }
    }

    private static String errJson(String msg) {
        return "{\"ok\":false,\"error\":\"" + msg.replace("\"", "'") + "\"}";
    }
}
