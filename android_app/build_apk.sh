#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
SDK="${ANDROID_HOME:-/opt/android-sdk}"
BT="${SDK}/build-tools/35.0.0"
PLATFORM="${SDK}/platforms/android-35/android.jar"
BUILD="${APP_DIR}/build"

rm -rf "${BUILD}"
mkdir -p "${BUILD}/res_flat" "${BUILD}/gen" "${BUILD}/classes" "${BUILD}/dex"

echo "[1/6] Compiling Android resources with aapt2..."
"${BT}/aapt2" compile --dir "${APP_DIR}/res" -o "${BUILD}/res_flat/"

echo "[2/6] Linking resources and manifest with aapt2..."
"${BT}/aapt2" link \
  -I "${PLATFORM}" \
  --manifest "${APP_DIR}/AndroidManifest.xml" \
  --java "${BUILD}/gen" \
  -A "${APP_DIR}/assets" \
  -o "${BUILD}/unsigned.apk" \
  "${BUILD}"/res_flat/*.flat

echo "[3/6] Compiling Java sources (target Java 11 bytecode for Android API 24+)..."
javac --release 11 \
  -classpath "${PLATFORM}" \
  -d "${BUILD}/classes" \
  "${BUILD}/gen/com/binaryneural/cpu/R.java" \
  "${APP_DIR}/src/com/binaryneural/cpu/NeuralWeights.java" \
  "${APP_DIR}/src/com/binaryneural/cpu/NeuralALU.java" \
  "${APP_DIR}/src/com/binaryneural/cpu/DigitClassifier.java" \
  "${APP_DIR}/src/com/binaryneural/cpu/MainActivity.java"

echo "[4/6] Running quick JVM sanity test on NeuralALU.java & DigitClassifier.java..."
python3 -c '
code = """
import com.binaryneural.cpu.NeuralALU;
import com.binaryneural.cpu.DigitClassifier;
public class QuickTest {
  public static void main(String[] args) {
    NeuralALU alu = new NeuralALU();
    System.out.println(alu.computeJson("65535", "*", "65535", 16));
    String digit0 = "0011110001100110110000111100001111000011110000110110011000111100";
    System.out.println(DigitClassifier.classifyJson(digit0));
  }
}
"""
open("/tmp/QuickTest.java", "w").write(code)
'
javac -cp "${BUILD}/classes" /tmp/QuickTest.java -d /tmp
java -cp "${BUILD}/classes:/tmp" QuickTest
rm -f /tmp/QuickTest.java /tmp/QuickTest.class

echo "[5/6] Converting .class to classes.dex with d8..."
"${BT}/d8" \
  --min-api 24 \
  --lib "${PLATFORM}" \
  --output "${BUILD}/dex" \
  "${BUILD}"/classes/com/binaryneural/cpu/*.class

# Add classes.dex into unsigned.apk
(cd "${BUILD}/dex" && zip -q -u "${BUILD}/unsigned.apk" classes.dex)

echo "[6/6] Aligning and signing APK..."
"${BT}/zipalign" -f 4 "${BUILD}/unsigned.apk" "${BUILD}/aligned.apk"

KEYSTORE="${APP_DIR}/debug.keystore"
if [ ! -f "${KEYSTORE}" ]; then
  keytool -genkeypair -noprompt \
    -keystore "${KEYSTORE}" \
    -storepass android -keypass android \
    -alias binaryneural \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Binary Neural CPU, OU=Dev, O=BinaryNeural, L=Dakar, C=SN"
fi

OUT_APK="${APP_DIR}/BinaryNeuralCPU-v1.1.0.apk"
"${BT}/apksigner" sign \
  --ks "${KEYSTORE}" \
  --ks-key-alias binaryneural \
  --ks-pass pass:android \
  --key-pass pass:android \
  --out "${OUT_APK}" \
  "${BUILD}/aligned.apk"

"${BT}/apksigner" verify --verbose "${OUT_APK}" | head -n 6
ls -lh "${OUT_APK}"
