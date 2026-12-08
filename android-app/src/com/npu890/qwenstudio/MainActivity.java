package com.npu890.qwenstudio;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.view.View;
import android.view.Window;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

public class MainActivity extends Activity implements GenerationService.Listener {
    private static final int REQ_PICK_IMAGE = 2001;
    private static final String VIRTUAL_HOST = "appassets.local";

    private WebView webView;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final Runnable telemetryTicker = new Runnable() {
        @Override
        public void run() {
            pushJs("window.onTelemetry && window.onTelemetry(" + TelemetryHelper.getSystemState(MainActivity.this).toString() + ");");
            mainHandler.postDelayed(this, 2500);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        getWindow().setStatusBarColor(0xFF11100F);
        getWindow().setNavigationBarColor(0xFF11100F);

        webView = new WebView(this);
        webView.setBackgroundColor(0xFF11100F);
        webView.setOverScrollMode(View.OVER_SCROLL_NEVER);
        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setAllowFileAccess(false);
        ws.setBuiltInZoomControls(false);
        ws.setDisplayZoomControls(false);
        ws.setMediaPlaybackRequiresUserGesture(false);

        webView.addJavascriptInterface(new AppBridge(), "AndroidBridge");
        webView.setWebChromeClient(new WebChromeClient());
        webView.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (uri != null && VIRTUAL_HOST.equals(uri.getHost())) {
                    String path = uri.getPath();
                    if (path == null) return null;
                    try {
                        if (path.equals("/") || path.equals("/index.html")) {
                            InputStream is = getAssets().open("ui/index.html");
                            return new WebResourceResponse("text/html", "UTF-8", is);
                        }
                        if (path.startsWith("/img/")) {
                            String name = new File(path.substring(5)).getName();
                            File f = new File(TelemetryHelper.OUTPUT_DIR, name);
                            if (f.exists() && f.isFile()) {
                                String mime = name.endsWith(".jpg") || name.endsWith(".jpeg") ? "image/jpeg" : "image/png";
                                return new WebResourceResponse(mime, null, new FileInputStream(f));
                            }
                        }
                        if (path.startsWith("/ref/")) {
                            String name = new File(path.substring(5)).getName();
                            File f = new File(new File(getCacheDir(), "refs"), name);
                            if (f.exists() && f.isFile()) {
                                return new WebResourceResponse("image/png", null, new FileInputStream(f));
                            }
                        }
                    } catch (Throwable ignored) {}
                }
                return super.shouldInterceptRequest(view, request);
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                super.onPageFinished(view, url);
                pushJs("window.onTelemetry && window.onTelemetry(" + TelemetryHelper.getSystemState(MainActivity.this).toString() + ");");
                pushJs("window.onGenState && window.onGenState(" + GenerationService.getLastState().toString() + ");");
            }
        });

        setContentView(webView);
        webView.loadUrl("https://" + VIRTUAL_HOST + "/index.html");
        GenerationService.setListener(this);

        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 1001);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        GenerationService.setListener(this);
        mainHandler.removeCallbacks(telemetryTicker);
        mainHandler.post(telemetryTicker);
    }

    @Override
    protected void onPause() {
        super.onPause();
        mainHandler.removeCallbacks(telemetryTicker);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        GenerationService.setListener(null);
    }

    @Override
    public void onStateUpdate(JSONObject state) {
        pushJs("window.onGenState && window.onGenState(" + state.toString() + ");");
    }

    private void pushJs(final String js) {
        mainHandler.post(() -> {
            if (webView != null) {
                webView.evaluateJavascript(js, null);
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_IMAGE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri uri = data.getData();
            try {
                File refDir = new File(getCacheDir(), "refs");
                if (!refDir.exists()) refDir.mkdirs();
                String name = "ref_" + System.currentTimeMillis() + ".png";
                File dst = new File(refDir, name);
                try (InputStream in = getContentResolver().openInputStream(uri);
                     FileOutputStream out = new FileOutputStream(dst)) {
                    byte[] buf = new byte[16384];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
                JSONObject res = new JSONObject();
                res.put("path", dst.getAbsolutePath());
                res.put("url", "https://" + VIRTUAL_HOST + "/ref/" + name);
                res.put("name", name);
                pushJs("window.onRefPicked && window.onRefPicked(" + res.toString() + ");");
            } catch (Throwable ignored) {}
        }
    }

    public class AppBridge {
        @JavascriptInterface
        public String getSystemState() {
            return TelemetryHelper.getSystemState(MainActivity.this).toString();
        }

        @JavascriptInterface
        public String getGenState() {
            return GenerationService.getLastState().toString();
        }

        @JavascriptInterface
        public String getGallery() {
            JSONArray arr = new JSONArray();
            try {
                File dir = new File(TelemetryHelper.OUTPUT_DIR);
                File[] files = dir.listFiles((d, name) -> !name.startsWith(".") && (name.endsWith(".png") || name.endsWith(".jpg")));
                if (files != null) {
                    Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
                    int limit = Math.min(files.length, 80);
                    for (int i = 0; i < limit; i++) {
                        File f = files[i];
                        JSONObject item = new JSONObject();
                        item.put("file", f.getName());
                        item.put("url", "https://" + VIRTUAL_HOST + "/img/" + f.getName());
                        item.put("modified", f.lastModified());
                        item.put("sizeKb", f.length() / 1024);
                        File metaFile = new File(dir, f.getName() + ".json");
                        if (metaFile.exists()) {
                            try (FileInputStream fis = new FileInputStream(metaFile)) {
                                byte[] data = new byte[(int) metaFile.length()];
                                int r = fis.read(data);
                                if (r > 0) item.put("meta", new JSONObject(new String(data, 0, r, StandardCharsets.UTF_8)));
                            } catch (Throwable ignored) {}
                        }
                        arr.put(item);
                    }
                }
            } catch (Throwable ignored) {}
            return arr.toString();
        }

        @JavascriptInterface
        public void startGeneration(String configJson) {
            Intent i = new Intent(MainActivity.this, GenerationService.class);
            i.setAction(GenerationService.ACTION_START);
            i.putExtra(GenerationService.EXTRA_CONFIG, configJson);
            if (Build.VERSION.SDK_INT >= 26) startForegroundService(i);
            else startService(i);
        }

        @JavascriptInterface
        public void cancelGeneration() {
            Intent i = new Intent(MainActivity.this, GenerationService.class);
            i.setAction(GenerationService.ACTION_CANCEL);
            startService(i);
        }

        @JavascriptInterface
        public void pickReferenceImage() {
            mainHandler.post(() -> {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("image/*");
                startActivityForResult(intent, REQ_PICK_IMAGE);
            });
        }

        @JavascriptInterface
        public void deleteImage(String name) {
            try {
                String safe = new File(name).getName();
                new File(TelemetryHelper.OUTPUT_DIR, safe).delete();
                new File(TelemetryHelper.OUTPUT_DIR, safe + ".json").delete();
            } catch (Throwable ignored) {}
        }

        @JavascriptInterface
        public void openStoragePermission() {
            mainHandler.post(() -> {
                if (Build.VERSION.SDK_INT >= 30) {
                    try {
                        Intent intent = new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                                Uri.parse("package:" + getPackageName()));
                        startActivity(intent);
                    } catch (Throwable e) {
                        startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
                    }
                }
            });
        }
    }
}
