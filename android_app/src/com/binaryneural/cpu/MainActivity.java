package com.binaryneural.cpu;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;

public class MainActivity extends Activity {

    private final NeuralALU neuralAlu = new NeuralALU();
    private final NeuralVM neuralVm = new NeuralVM();

    private final class NeuralBridge {
        @JavascriptInterface
        public String compute(String a, String op, String b, int bits) {
            return neuralAlu.computeJson(a, op, b, bits);
        }

        @JavascriptInterface
        public String classifyDigit(String bits64) {
            return DigitClassifier.classifyJson(bits64);
        }

        @JavascriptInterface
        public String runAsm(String source) {
            return neuralVm.runJson(source);
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        if (android.os.Build.VERSION.SDK_INT >= 21) {
            getWindow().setStatusBarColor(Color.parseColor("#0B1020"));
            getWindow().setNavigationBarColor(Color.parseColor("#0B1020"));
        }

        WebView webView = new WebView(this);
        webView.setBackgroundColor(Color.parseColor("#0B1020"));
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setBuiltInZoomControls(false);

        webView.addJavascriptInterface(new NeuralBridge(), "NeuralBridge");
        webView.loadUrl("file:///android_asset/index.html");
        setContentView(webView);
    }
}
