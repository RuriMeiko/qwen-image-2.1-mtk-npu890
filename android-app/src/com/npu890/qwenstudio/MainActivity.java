package com.npu890.qwenstudio;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.view.HapticFeedbackConstants;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.widget.FrameLayout;
import android.graphics.Insets;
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
import java.util.HashMap;
import java.util.Map;

public class MainActivity extends Activity implements GenerationService.Listener {
    private static final int REQ_PICK_IMAGE = 2001;
    public static final String VIRTUAL_HOST = "appassets.local";

    private WebView webView;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final Runnable telemetryTicker = new Runnable() {
        @Override
        public void run() {
            // Skip polling during active generation (GenerationService pushes live telemetry)
            if (!GenerationService.isRunning()) {
                pushJs("window.onTelemetry && window.onTelemetry(" + TelemetryHelper.getSystemState(MainActivity.this, false).toString() + ");");
            }
            // Low-power 20s idle cadence so CPU/GPU stay asleep at 1Hz LTPO when just browsing
            mainHandler.postDelayed(this, 20000);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        getWindow().setStatusBarColor(0xFF131314);
        getWindow().setNavigationBarColor(0xFF1B1C1D);

        webView = new WebView(this);
        webView.setBackgroundColor(0xFF131314);
        webView.setOverScrollMode(View.OVER_SCROLL_NEVER);
        webView.setVerticalScrollBarEnabled(false);
        webView.setHorizontalScrollBarEnabled(false);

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
                        if (path.startsWith("/thumb/")) {
                            String name = new File(path.substring(7)).getName();
                            File src = new File(TelemetryHelper.OUTPUT_DIR, name);
                            if (src.exists() && src.isFile()) {
                                File thumb = getOrBuildThumbnail(src);
                                if (thumb != null && thumb.exists()) {
                                    return new WebResourceResponse("image/jpeg", null, new FileInputStream(thumb));
                                }
                                String mime = name.endsWith(".jpg") || name.endsWith(".jpeg") ? "image/jpeg" : "image/png";
                                return new WebResourceResponse(mime, null, new FileInputStream(src));
                            }
                        }
                        if (path.startsWith("/preview/")) {
                            String name = new File(path.substring(9)).getName();
                            File f = new File(new File(getCacheDir(), "live_preview"), name);
                            if (f.exists() && f.isFile()) {
                                Map<String, String> headers = new HashMap<>();
                                headers.put("Cache-Control", "no-store, no-cache, must-revalidate");
                                String mime = name.endsWith(".png") ? "image/png" : "image/jpeg";
                                return new WebResourceResponse(mime, null, 200, "OK", headers, new FileInputStream(f));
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

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xFF131314);
        root.addView(webView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        if (Build.VERSION.SDK_INT >= 30) {
            root.setOnApplyWindowInsetsListener((v, windowInsets) -> {
                Insets bars = windowInsets.getInsets(
                        WindowInsets.Type.systemBars()
                        | WindowInsets.Type.displayCutout()
                        | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return WindowInsets.CONSUMED;
            });
        }

        setContentView(root);
        root.requestApplyInsets();
        webView.loadUrl("https://" + VIRTUAL_HOST + "/index.html");
        GenerationService.setListener(this);

        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 1001);
        }
    }

    private File getOrBuildThumbnail(File src) {
        try {
            File thumbDir = new File(getCacheDir(), "thumbs");
            if (!thumbDir.exists()) thumbDir.mkdirs();
            File thumb = new File(thumbDir, src.getName() + "_" + src.lastModified() + ".jpg");
            if (thumb.exists() && thumb.length() > 500) return thumb;

            BitmapFactory.Options bounds = new BitmapFactory.Options();
            bounds.inJustDecodeBounds = true;
            BitmapFactory.decodeFile(src.getAbsolutePath(), bounds);
            int maxDim = Math.max(bounds.outWidth, bounds.outHeight);
            int sample = 1;
            while (maxDim / (sample * 2) >= 384) sample *= 2;

            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inSampleSize = sample;
            Bitmap bmp = BitmapFactory.decodeFile(src.getAbsolutePath(), opts);
            if (bmp == null) return null;

            int bw = bmp.getWidth(), bh = bmp.getHeight();
            int target = 384;
            Bitmap scaled = bmp;
            if (Math.max(bw, bh) > target) {
                float scale = (float) target / Math.max(bw, bh);
                scaled = Bitmap.createScaledBitmap(bmp, Math.max(1, Math.round(bw * scale)), Math.max(1, Math.round(bh * scale)), true);
                if (scaled != bmp) bmp.recycle();
            }
            File tmp = new File(thumbDir, ".tmp_" + thumb.getName());
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                scaled.compress(Bitmap.CompressFormat.JPEG, 86, fos);
            }
            scaled.recycle();
            tmp.renameTo(thumb);
            return thumb;
        } catch (Throwable ignored) {
            return null;
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null) {
            webView.evaluateJavascript("window.handleBackPress ? window.handleBackPress() : false", value -> {
                if (!"true".equals(value)) {
                    MainActivity.super.onBackPressed();
                }
            });
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        GenerationService.sAppVisible = true;
        GenerationService.setListener(this);
        mainHandler.removeCallbacks(telemetryTicker);
        mainHandler.post(telemetryTicker);
    }

    @Override
    protected void onPause() {
        super.onPause();
        GenerationService.sAppVisible = false;
        mainHandler.removeCallbacks(telemetryTicker);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        GenerationService.sAppVisible = false;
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
            final Uri uri = data.getData();
            new Thread(() -> {
                try {
                    File refDir = new File(getCacheDir(), "refs");
                    if (!refDir.exists()) refDir.mkdirs();
                    String name = "ref_" + System.currentTimeMillis() + ".png";
                    File dst = new File(refDir, name);

                    // 1. Read EXIF orientation so portrait camera photos are never sideways
                    int orientation = ExifInterface.ORIENTATION_NORMAL;
                    if (Build.VERSION.SDK_INT >= 24) {
                        try (InputStream eis = getContentResolver().openInputStream(uri)) {
                            if (eis != null) {
                                ExifInterface exif = new ExifInterface(eis);
                                orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
                            }
                        } catch (Throwable ignored) {}
                    }

                    // 2. Measure bounds & compute power-of-2 sample size (prevents OOM on 50MP Find X8 photos)
                    BitmapFactory.Options bounds = new BitmapFactory.Options();
                    bounds.inJustDecodeBounds = true;
                    try (InputStream bis = getContentResolver().openInputStream(uri)) {
                        if (bis != null) BitmapFactory.decodeStream(bis, null, bounds);
                    }
                    int maxDim = Math.max(bounds.outWidth, bounds.outHeight);
                    int sample = 1;
                    while (maxDim / (sample * 2) >= 1280) sample *= 2;

                    // 3. Decode via Android BitmapFactory (handles HEIC/HEIF, WebP, JPEG, PNG cleanly!)
                    BitmapFactory.Options opts = new BitmapFactory.Options();
                    opts.inSampleSize = sample;
                    opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
                    Bitmap bmp = null;
                    try (InputStream is = getContentResolver().openInputStream(uri)) {
                        if (is != null) bmp = BitmapFactory.decodeStream(is, null, opts);
                    }

                    if (bmp != null) {
                        // 4. Apply EXIF rotation/flip + cap max side to 1024px for crisp, fast NPU WanVAE Encode
                        Matrix mat = new Matrix();
                        boolean needTransform = false;
                        switch (orientation) {
                            case ExifInterface.ORIENTATION_ROTATE_90:  mat.postRotate(90); needTransform = true; break;
                            case ExifInterface.ORIENTATION_ROTATE_180: mat.postRotate(180); needTransform = true; break;
                            case ExifInterface.ORIENTATION_ROTATE_270: mat.postRotate(270); needTransform = true; break;
                            case ExifInterface.ORIENTATION_FLIP_HORIZONTAL: mat.postScale(-1, 1); needTransform = true; break;
                            case ExifInterface.ORIENTATION_FLIP_VERTICAL:   mat.postScale(1, -1); needTransform = true; break;
                            case ExifInterface.ORIENTATION_TRANSPOSE:  mat.postRotate(90); mat.postScale(-1, 1); needTransform = true; break;
                            case ExifInterface.ORIENTATION_TRANSVERSE: mat.postRotate(270); mat.postScale(-1, 1); needTransform = true; break;
                            default: break;
                        }
                        if (needTransform) {
                            Bitmap rot = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), mat, true);
                            if (rot != bmp) { bmp.recycle(); bmp = rot; }
                        }
                        int bw = bmp.getWidth(), bh = bmp.getHeight();
                        if (Math.max(bw, bh) > 1024) {
                            float sc = 1024.0f / Math.max(bw, bh);
                            int nw = Math.max(64, Math.round(bw * sc));
                            int nh = Math.max(64, Math.round(bh * sc));
                            Bitmap scaled = Bitmap.createScaledBitmap(bmp, nw, nh, true);
                            if (scaled != bmp) { bmp.recycle(); bmp = scaled; }
                        }
                        try (FileOutputStream out = new FileOutputStream(dst)) {
                            bmp.compress(Bitmap.CompressFormat.PNG, 100, out);
                        }
                        int finalW = bmp.getWidth(), finalH = bmp.getHeight();
                        bmp.recycle();

                        JSONObject res = new JSONObject();
                        res.put("path", dst.getAbsolutePath());
                        res.put("url", "https://" + VIRTUAL_HOST + "/ref/" + name);
                        res.put("name", name);
                        res.put("width", finalW);
                        res.put("height", finalH);
                        pushJs("window.onRefPicked && window.onRefPicked(" + res.toString() + ");");
                    } else {
                        // Raw copy fallback if BitmapFactory somehow returned null
                        try (InputStream in = getContentResolver().openInputStream(uri);
                             FileOutputStream out = new FileOutputStream(dst)) {
                            byte[] buf = new byte[16384];
                            int n;
                            while (in != null && (n = in.read(buf)) > 0) out.write(buf, 0, n);
                        }
                        JSONObject res = new JSONObject();
                        res.put("path", dst.getAbsolutePath());
                        res.put("url", "https://" + VIRTUAL_HOST + "/ref/" + name);
                        res.put("name", name);
                        pushJs("window.onRefPicked && window.onRefPicked(" + res.toString() + ");");
                    }
                } catch (Throwable ignored) {}
            }, "ref-img-decode").start();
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
                File[] files = dir.listFiles((d, name) -> !name.startsWith(".") && (name.endsWith(".png") || name.endsWith(".jpg") || name.endsWith(".jpeg")));
                if (files != null) {
                    Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
                    int limit = Math.min(files.length, 120);
                    for (int i = 0; i < limit; i++) {
                        File f = files[i];
                        JSONObject item = new JSONObject();
                        item.put("file", f.getName());
                        item.put("url", "https://" + VIRTUAL_HOST + "/img/" + f.getName());
                        item.put("thumbUrl", "https://" + VIRTUAL_HOST + "/thumb/" + f.getName());
                        item.put("modified", f.lastModified());
                        item.put("sizeKb", f.length() / 1024);

                        BitmapFactory.Options bo = new BitmapFactory.Options();
                        bo.inJustDecodeBounds = true;
                        BitmapFactory.decodeFile(f.getAbsolutePath(), bo);
                        if (bo.outWidth > 0 && bo.outHeight > 0) {
                            item.put("imgW", bo.outWidth);
                            item.put("imgH", bo.outHeight);
                        }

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
        public void shareImage(String name) {
            mainHandler.post(() -> {
                try {
                    String safe = new File(name).getName();
                    File f = new File(TelemetryHelper.OUTPUT_DIR, safe);
                    if (!f.exists()) return;
                    Uri uri = ImageShareProvider.uriForFile(safe);
                    String mime = safe.toLowerCase().endsWith(".jpg") || safe.toLowerCase().endsWith(".jpeg") ? "image/jpeg" : "image/png";
                    Intent send = new Intent(Intent.ACTION_SEND);
                    send.setType(mime);
                    send.putExtra(Intent.EXTRA_STREAM, uri);
                    send.setClipData(ClipData.newRawUri(safe, uri));
                    send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    startActivity(Intent.createChooser(send, "Share image"));
                } catch (Throwable ignored) {}
            });
        }

        @JavascriptInterface
        public void copyText(String text) {
            mainHandler.post(() -> {
                try {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("prompt", text));
                } catch (Throwable ignored) {}
            });
        }

        @JavascriptInterface
        public void haptic(String kind) {
            mainHandler.post(() -> {
                if (webView == null) return;
                int flag = HapticFeedbackConstants.CLOCK_TICK;
                if ("click".equals(kind)) flag = HapticFeedbackConstants.CONTEXT_CLICK;
                else if ("confirm".equals(kind) && Build.VERSION.SDK_INT >= 30) flag = HapticFeedbackConstants.CONFIRM;
                else if ("reject".equals(kind) && Build.VERSION.SDK_INT >= 30) flag = HapticFeedbackConstants.REJECT;
                else if ("heavy".equals(kind)) flag = HapticFeedbackConstants.LONG_PRESS;
                webView.performHapticFeedback(flag, HapticFeedbackConstants.FLAG_IGNORE_GLOBAL_SETTING);
            });
        }

        @JavascriptInterface
        public void deleteImage(String name) {
            try {
                String safe = new File(name).getName();
                new File(TelemetryHelper.OUTPUT_DIR, safe).delete();
                new File(TelemetryHelper.OUTPUT_DIR, safe + ".json").delete();
                File thumbDir = new File(getCacheDir(), "thumbs");
                File[] thumbs = thumbDir.listFiles();
                if (thumbs != null) {
                    for (File t : thumbs) {
                        if (t.getName().startsWith(safe + "_")) t.delete();
                    }
                }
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

        @JavascriptInterface
        public void openLiveUpdatesSettings() {
            mainHandler.post(() -> {
                try {
                    Intent intent = new Intent("android.settings.APP_NOTIFICATION_PROMOTION_SETTINGS");
                    intent.putExtra("android.provider.extra.APP_PACKAGE", getPackageName());
                    startActivity(intent);
                } catch (Throwable e) {
                    try {
                        Intent fb = new Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS);
                        fb.putExtra(Settings.EXTRA_APP_PACKAGE, getPackageName());
                        startActivity(fb);
                    } catch (Throwable ignored) {}
                }
            });
        }
    }
}
