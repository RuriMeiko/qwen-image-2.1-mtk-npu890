package com.npu890.qwenstudio;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.media.MediaScannerConnection;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.os.PowerManager;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.atomic.AtomicBoolean;

public class GenerationService extends Service {
    public static final String ACTION_START = "com.npu890.qwenstudio.START";
    public static final String ACTION_CANCEL = "com.npu890.qwenstudio.CANCEL";
    public static final String EXTRA_CONFIG = "config";

    private static final String CHANNEL_LIVE_ID = "npu890_live_v2";
    private static final String CHANNEL_DONE_ID = "npu890_done_v2";
    private static final int NOTIF_ID = 8901;
    private static final int NOTIF_DONE_ID = 8902;

    public interface Listener {
        void onStateUpdate(JSONObject state);
    }

    private static volatile Listener sListener;
    private static volatile JSONObject sLastState = makeIdleState();
    private static volatile Process sProcess;
    public static volatile boolean sAppVisible = false;
    private static final AtomicBoolean sCancelled = new AtomicBoolean(false);
    private static final AtomicBoolean sRunning = new AtomicBoolean(false);

    private PowerManager.WakeLock wakeLock;
    private volatile Bitmap lastPreviewBitmap;

    public static void setListener(Listener l) {
        sListener = l;
        if (l != null && sLastState != null) {
            l.onStateUpdate(sLastState);
        }
    }

    public static JSONObject getLastState() {
        return sLastState;
    }

    public static boolean isRunning() {
        return sRunning.get();
    }

    private static JSONObject makeIdleState() {
        JSONObject o = new JSONObject();
        try {
            o.put("status", "idle");
            o.put("phase", "idle");
            o.put("percent", 0);
        } catch (Throwable ignored) {}
        return o;
    }

    private void emit(JSONObject state, String notifTitle, String notifText, String shortChip) {
        sLastState = state;
        Listener l = sListener;
        if (l != null) l.onStateUpdate(state);
        if (notifText != null) {
            updateNotification(notifTitle, notifText, shortChip, state.optInt("percent", 0));
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        createNotificationChannels();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent == null) return START_NOT_STICKY;
        String action = intent.getAction();
        if (ACTION_CANCEL.equals(action)) {
            sCancelled.set(true);
            Process p = sProcess;
            if (p != null) {
                try { p.destroyForcibly(); } catch (Throwable ignored) {}
            }
            return START_NOT_STICKY;
        }
        if (ACTION_START.equals(action)) {
            if (sRunning.get()) return START_NOT_STICKY;
            final String cfgJson = intent.getStringExtra(EXTRA_CONFIG);
            if (cfgJson == null) return START_NOT_STICKY;

            lastPreviewBitmap = null;
            Notification n = buildLiveNotification("Qwen 2.1 · NPU 890", "Preparing MediaTek NPU 890...", "INIT", 0);
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
            } else {
                startForeground(NOTIF_ID, n);
            }

            sCancelled.set(false);
            sRunning.set(true);
            acquireWakeLock();
            new Thread(() -> runJob(cfgJson), "npu890-worker").start();
        }
        return START_NOT_STICKY;
    }

    private void runJob(String cfgJson) {
        long tStart = System.currentTimeMillis();
        long diffStartMs = 0;
        String outFileName = "";
        File outFile = null;
        StringBuilder tailLogs = new StringBuilder();
        String lastPreviewUrl = "";
        int lastPreviewStep = 0;
        JSONArray previewHistory = new JSONArray();

        try {
            JSONObject cfg = new JSONObject(cfgJson);
            String prompt = cfg.optString("prompt", "").trim();
            String negPrompt = cfg.optString("negPrompt", "");
            String modelId = cfg.optString("modelId", "studio_std4");
            String dlaDir = cfg.optString("dlaDir", TelemetryHelper.MODEL_BASE_DIR + "/dla_1152_v136_studio");
            int width = cfg.optInt("width", 512);
            int height = cfg.optInt("height", 512);
            int steps = cfg.optInt("steps", 4);
            double cfgScale = cfg.optDouble("cfg", 1.0);
            double shiftTerminal = cfg.optDouble("shiftTerminal", 0.0);
            boolean coolMode = cfg.optBoolean("coolMode", true);
            int boost = cfg.optInt("boost", coolMode ? 88 : 100);
            int taylorMode = cfg.optInt("taylorMode", 1);
            boolean cascade = cfg.optBoolean("cascade", false);
            long seed = cfg.optLong("seed", -1);
            if (seed < 0) seed = Math.abs(new Random().nextInt(999999999)) + 1;
            String refImagePath = cfg.optString("refImagePath", "");
            boolean optimizePrompt = cfg.optBoolean("optimizePrompt", false);

            String finalPrompt = prompt;
            if (optimizePrompt && !prompt.isEmpty()) {
                finalPrompt = prompt + ", sharp focus, natural proportions, rich cinematic lighting, authentic fine texture, high detail";
            }

            if (!new File(dlaDir, "manifest.bin").exists()) {
                String[] fallbacks = {
                    TelemetryHelper.MODEL_BASE_DIR + "/dla_1152_v136_studio",
                    TelemetryHelper.MODEL_BASE_DIR + "/dla_1152_v13_pro",
                    TelemetryHelper.MODEL_BASE_DIR + "/dla_1152_i8_fused",
                    TelemetryHelper.MODEL_BASE_DIR + "/dla_1152_v13_turbo",
                    TelemetryHelper.MODEL_BASE_DIR + "/dla_1152_i8"
                };
                for (String fb : fallbacks) {
                    if (new File(fb, "manifest.bin").exists()) {
                        dlaDir = fb;
                        break;
                    }
                }
            }

            File outDir = new File(TelemetryHelper.OUTPUT_DIR);
            if (!outDir.exists()) outDir.mkdirs();
            String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            outFileName = "qwen21_" + ts + "_s" + seed + ".png";
            outFile = new File(outDir, outFileName);

            File cacheDir = new File(getCacheDir(), "cond_cache");
            if (!cacheDir.exists()) cacheDir.mkdirs();

            File previewDir = new File(getCacheDir(), "live_preview");
            if (!previewDir.exists()) previewDir.mkdirs();
            File[] oldPrev = previewDir.listFiles();
            if (oldPrev != null) {
                for (File f : oldPrev) {
                    try { f.delete(); } catch (Throwable ignored) {}
                }
            }
            String previewPattern = new File(previewDir, "step_%03d.jpg").getAbsolutePath();

            String nativeDir = getApplicationInfo().nativeLibraryDir;
            File sdBin = new File(nativeDir, "libsd_cli_npu890.so");
            File neuronLib = new File(nativeDir, "libneuronusdk_adapter.mtk.so");

            if (!sdBin.exists()) {
                throw new RuntimeException("Missing native binary: " + sdBin.getAbsolutePath());
            }

            // Prefer 100% Native NPU Stage 1 shells (637MB LLM shell + 19MB ViT shell) when DLAs are installed!
            File llmShell = new File(TelemetryHelper.MODEL_BASE_DIR, "qwen3vl_shell.gguf");
            File llmFull  = new File(TelemetryHelper.MODEL_BASE_DIR, "Qwen3VL-8B-Instruct-Q4_K_M.gguf");
            boolean hasLlmDla = new File(TelemetryHelper.MODEL_BASE_DIR + "/llm_dla/manifest.bin").exists();
            File llmFile = (hasLlmDla && llmShell.exists()) ? llmShell : (llmFull.exists() ? llmFull : llmShell);

            List<String> cmd = new ArrayList<>();
            cmd.add(sdBin.getAbsolutePath());
            cmd.add("--diffusion-model"); cmd.add(TelemetryHelper.MODEL_BASE_DIR + "/qwen21_shell_i8.gguf");
            cmd.add("--vae"); cmd.add(TelemetryHelper.MODEL_BASE_DIR + "/qwen_image_2.1_vae_bf16.safetensors");
            cmd.add("--llm"); cmd.add(llmFile.getAbsolutePath());
            cmd.add("-p"); cmd.add(finalPrompt);
            if (cfgScale > 1.01) {
                cmd.add("-n"); cmd.add(negPrompt.isEmpty() ? " " : negPrompt);
            }
            if (!refImagePath.isEmpty() && new File(refImagePath).exists()) {
                File mmShell = new File(TelemetryHelper.MODEL_BASE_DIR, "mmproj_shell.gguf");
                File mmprojQ8 = new File(TelemetryHelper.MODEL_BASE_DIR, "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf");
                File mmprojF16 = new File(TelemetryHelper.MODEL_BASE_DIR, "mmproj-Qwen3VL-8B-Instruct-F16.gguf");
                boolean hasVitDla = new File(TelemetryHelper.MODEL_BASE_DIR + "/vit_dla/manifest.bin").exists();
                File mmproj = (hasVitDla && mmShell.exists()) ? mmShell : (mmprojQ8.exists() ? mmprojQ8 : (mmprojF16.exists() ? mmprojF16 : null));
                if (mmproj == null) {
                    throw new RuntimeException("Thiếu file vision mmproj_shell.gguf trong /sdcard/Qwen21_NPU/");
                }
                cmd.add("--llm_vision"); cmd.add(mmproj.getAbsolutePath());
                cmd.add("-r"); cmd.add(refImagePath);
                // Image editing uses 4 steps with balanced Taylor=1 (proven 29.9 dB studio fidelity on NPU 890!)
                if (steps < 4) steps = 4;
                if (taylorMode >= 2) taylorMode = 1;
            }
            cmd.add("--steps"); cmd.add(String.valueOf(steps));
            cmd.add("--cfg-scale"); cmd.add(String.format(Locale.US, "%.2f", cfgScale));
            cmd.add("--sampling-method"); cmd.add("euler");
            cmd.add("--offload-to-cpu");
            cmd.add("--diffusion-fa");
            cmd.add("-W"); cmd.add(String.valueOf(width));
            cmd.add("-H"); cmd.add(String.valueOf(height));
            cmd.add("-t"); cmd.add("4");
            cmd.add("--seed"); cmd.add(String.valueOf(seed));
            cmd.add("--preview"); cmd.add("proj");
            cmd.add("--preview-path"); cmd.add(previewPattern);
            cmd.add("--preview-interval"); cmd.add("1");
            cmd.add("-o"); cmd.add(outFile.getAbsolutePath());

            ProcessBuilder pb = new ProcessBuilder(cmd);
            pb.redirectErrorStream(true);
            Map<String, String> env = pb.environment();
            env.put("LD_LIBRARY_PATH", nativeDir);
            env.put("SD_MTK_NPU_DLA_DIR", dlaDir);
            env.put("SD_MTK_NPU_ATTN_DIR", TelemetryHelper.MODEL_BASE_DIR + "/attn_dla");
            env.put("SD_MTK_NPU_VAE_DIR", TelemetryHelper.MODEL_BASE_DIR + "/vae_dla");
            env.put("SD_MTK_NPU_VAE_ENC_DIR", TelemetryHelper.MODEL_BASE_DIR + "/vae_enc_dla");
            env.put("SD_MTK_NPU_VIT_DIR", TelemetryHelper.MODEL_BASE_DIR + "/vit_dla");
            env.put("SD_MTK_NPU_LLM_DIR", TelemetryHelper.MODEL_BASE_DIR + "/llm_dla");
            env.put("SD_MTK_NPU_LIB", neuronLib.getAbsolutePath());
            env.put("SD_MTK_NPU_COND_CACHE", cacheDir.getAbsolutePath());
            env.put("SD_MTK_NPU_PIN_LAYERS", "0");
            env.put("SD_MTK_NPU_PIN_ANCHORS", "0");
            env.put("SD_MTK_NPU_AUTO_PIN_MB", "4400");
            env.put("SD_MTK_NPU_AUTO_PIN_MAX", "8");
            env.put("SD_MTK_NPU_COOL_MODE", coolMode ? "1" : "0");
            if (coolMode) {
                // Cool & Smooth ColorOS 120Hz: 4x A720 (cpu0..3) nice +5, boost=88, no 1ms over-volt!
                env.put("SD_MTK_NPU_PREFETCH", "4");
                env.put("SD_MTK_NPU_BOOST", "88");
                env.put("SD_MTK_NPU_DEADLINE", "0");
            } else {
                // Max Speed Turbo: 8t cpu0..6 (Prime cpu7 still free for ColorOS), boost=100, deadline=1ms
                env.put("NEURON_PREFER_TURBO_BOOST", "3");
                env.put("SD_MTK_NPU_PREFETCH", "8");
                env.put("SD_MTK_NPU_BOOST", String.valueOf(boost));
                env.put("SD_MTK_NPU_DEADLINE", "1");
            }
            env.put("SD_MTK_NPU_TAYLOR", String.valueOf(taylorMode));
            env.put("SD_MTK_NPU_TAYLOR_GAMMA", "0.50");
            if (cascade && (width >= 768 || height >= 768) && refImagePath.isEmpty()) {
                env.put("SD_MTK_NPU_CASCADE", "1");
            }
            if (shiftTerminal > 0.0001) {
                env.put("SD_MTK_NPU_SHIFT_TERMINAL", String.format(Locale.US, "%.4f", shiftTerminal));
            }

            JSONObject st = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
            st.put("status", "running");
            st.put("phase", "init");
            st.put("phaseLabel", "Initializing MediaTek NPU 890");
            st.put("percent", 2);
            emit(st, "NPU · 2%", "Initializing 4x MDLA 5.5...", "INIT");

            Process proc = pb.start();
            sProcess = proc;

            int totalPasses = steps * (cfgScale > 1.01 ? 2 : 1);
            int curPass = 0;
            int curStep = 0;
            int curLayer = 0;
            int vaeTiles = 1;
            int vaeTile = 0;
            int vaeStage = 0;
            boolean llmCached = false;
            double llmSec = 0.0;
            double secPerPass = 0.0;
            int lastPct = 2;

            try (BufferedReader br = new BufferedReader(new InputStreamReader(proc.getInputStream()))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (tailLogs.length() > 4000) tailLogs.delete(0, 1500);
                    tailLogs.append(line).append('\n');

                    if (line.contains("[NPU_UI]")) {
                        String sub = line.substring(line.indexOf("[NPU_UI]") + 8).trim();
                        if (sub.startsWith("STAGE llm_cache_hit")) {
                            llmCached = true;
                            lastPct = 8;
                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "llm_done");
                            u.put("llmCached", true);
                            u.put("phaseLabel", "Prompt cache hit · Loading DiT");
                            u.put("percent", lastPct);
                            emit(u, "Cache · 8%", "Starting 4x MDLA 5.5 diffusion...", "8%");
                        } else if (sub.startsWith("STAGE llm_start")) {
                            lastPct = 5;
                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "llm");
                            u.put("phaseLabel", "Encoding prompt · Qwen3VL-8B");
                            u.put("percent", lastPct);
                            emit(u, "LLM · 5%", "Encoding prompt with Qwen3VL-8B...", "LLM");
                        } else if (sub.startsWith("STAGE llm_done")) {
                            llmSec = parseDoubleArg(sub, "sec=", 0.0);
                            lastPct = 10;
                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "llm_done");
                            u.put("llmCached", llmCached);
                            u.put("llmSec", llmSec);
                            u.put("phaseLabel", String.format(Locale.US, "Prompt encoded (%.1fs) · Warming NPU", llmSec));
                            u.put("percent", lastPct);
                            emit(u, "NPU · 10%", String.format(Locale.US, "Encoded in %.1fs · Starting Step 1/%d", llmSec, steps), "10%");
                        } else if (sub.startsWith("STEP_INIT")) {
                            totalPasses = parseIntArg(sub, "passes=", totalPasses);
                            steps = parseIntArg(sub, "steps=", steps);
                            diffStartMs = System.currentTimeMillis();
                            lastPct = 10;
                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "diffusion");
                            u.put("step", 1);
                            u.put("totalSteps", steps);
                            u.put("pass", 1);
                            u.put("totalPasses", totalPasses);
                            u.put("layer", 0);
                            u.put("llmCached", llmCached);
                            u.put("llmSec", llmSec);
                            u.put("phaseLabel", String.format(Locale.US, "Step 1/%d · Layer 0/32", steps));
                            u.put("percent", lastPct);
                            emit(u, String.format(Locale.US, "S1/%d · 10%%", steps),
                                    "4x MDLA 5.5 running · Layer 0/32",
                                    String.format(Locale.US, "1/%d", steps));
                        } else if (sub.startsWith("LAYER")) {
                            int[] pPair = parsePairArg(sub, "pass=");
                            int[] sPair = parsePairArg(sub, "step=");
                            int[] lPair = parsePairArg(sub, "layer=");
                            if (pPair != null) { curPass = pPair[0]; if (pPair[1] > 0) totalPasses = pPair[1]; }
                            if (sPair != null) { curStep = sPair[0]; if (sPair[1] > 0) steps = sPair[1]; }
                            if (lPair != null) { curLayer = lPair[0]; }

                            double fracPass = ((curPass - 1) + (curLayer / 32.0)) / Math.max(1.0, totalPasses);
                            int pct = 10 + (int) Math.round(fracPass * 78.0);
                            if (pct > 88) pct = 88;
                            lastPct = pct;

                            double diffElapsed = diffStartMs > 0 ? (System.currentTimeMillis() - diffStartMs) / 1000.0 : 0.0;
                            double donePasses = (curPass - 1) + (curLayer / 32.0);
                            double etaSec = -1;
                            if (donePasses > 0.15) {
                                secPerPass = diffElapsed / donePasses;
                                double remPasses = Math.max(0.0, totalPasses - donePasses);
                                double vaeEst = (width >= 1024 ? 18.6 : (width >= 768 ? 14.0 : 4.8));
                                etaSec = remPasses * secPerPass + vaeEst;
                            }

                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "diffusion");
                            u.put("step", curStep);
                            u.put("totalSteps", steps);
                            u.put("pass", curPass);
                            u.put("totalPasses", totalPasses);
                            u.put("layer", curLayer);
                            u.put("llmCached", llmCached);
                            u.put("llmSec", llmSec);
                            u.put("secPerStep", Math.round(secPerPass * (totalPasses / (double) Math.max(1, steps)) * 10.0) / 10.0);
                            u.put("etaSec", etaSec >= 0 ? Math.round(etaSec) : -1);
                            u.put("phaseLabel", String.format(Locale.US, "Step %d/%d · Layer %d/32", curStep, steps, curLayer));
                            u.put("percent", pct);

                            String etaStr = etaSec >= 0 ? (" · ETA " + fmtEta(Math.round(etaSec))) : "";
                            emit(u,
                                    String.format(Locale.US, "S%d/%d · %d%%", curStep, steps, pct),
                                    String.format(Locale.US, "Layer %d/32%s · %.1f°C", curLayer, etaStr, u.optDouble("tempC", 0)),
                                    String.format(Locale.US, "S%d/%d %d%%", curStep, steps, pct));
                        } else if (sub.startsWith("STEP_DONE")) {
                            int[] pPair = parsePairArg(sub, "pass=");
                            int[] sPair = parsePairArg(sub, "step=");
                            if (pPair != null) { curPass = pPair[0]; if (pPair[1] > 0) totalPasses = pPair[1]; }
                            if (sPair != null) { curStep = sPair[0]; if (sPair[1] > 0) steps = sPair[1]; }
                            int pct = 10 + (int) Math.round((curPass / Math.max(1.0, totalPasses)) * 78.0);
                            if (pct > 88) pct = 88;
                            lastPct = pct;
                            double diffElapsed = diffStartMs > 0 ? (System.currentTimeMillis() - diffStartMs) / 1000.0 : 0.0;
                            secPerPass = diffElapsed / Math.max(1.0, curPass);
                            double vaeEst = (width >= 1024 ? 18.6 : (width >= 768 ? 14.0 : 4.8));
                            double etaSec = Math.max(0.0, totalPasses - curPass) * secPerPass + vaeEst;

                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "diffusion");
                            u.put("step", curStep);
                            u.put("totalSteps", steps);
                            u.put("pass", curPass);
                            u.put("totalPasses", totalPasses);
                            u.put("layer", 32);
                            u.put("llmCached", llmCached);
                            u.put("llmSec", llmSec);
                            u.put("secPerStep", Math.round(secPerPass * (totalPasses / (double) Math.max(1, steps)) * 10.0) / 10.0);
                            u.put("etaSec", Math.round(etaSec));
                            u.put("phaseLabel", String.format(Locale.US, "Step %d/%d complete", curStep, steps));
                            u.put("percent", pct);
                            emit(u,
                                    String.format(Locale.US, "S%d/%d · %d%%", curStep, steps, pct),
                                    String.format(Locale.US, "Draft ready · ETA %s · %.1f°C", fmtEta(Math.round(etaSec)), u.optDouble("tempC", 0)),
                                    String.format(Locale.US, "S%d/%d %d%%", curStep, steps, pct));
                        } else if (sub.startsWith("PREVIEW ")) {
                            int pStep = parseIntArg(sub, "step=", curStep > 0 ? curStep : 1);
                            int pathIdx = sub.indexOf("path=");
                            if (pathIdx >= 0) {
                                String pPath = sub.substring(pathIdx + 5).trim();
                                File pf = new File(pPath);
                                if (pf.exists() && pf.length() > 100) {
                                    lastPreviewStep = pStep;
                                    lastPreviewUrl = "https://" + MainActivity.VIRTUAL_HOST + "/preview/" + pf.getName() + "?t=" + System.currentTimeMillis();
                                    try {
                                        JSONObject ph = new JSONObject();
                                        ph.put("step", pStep);
                                        ph.put("url", lastPreviewUrl);
                                        previewHistory.put(ph);
                                    } catch (Throwable ignored) {}
                                    try {
                                        Bitmap bmp = BitmapFactory.decodeFile(pf.getAbsolutePath());
                                        if (bmp != null) lastPreviewBitmap = bmp;
                                    } catch (Throwable ignored) {}

                                    JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                                    u.put("status", "running");
                                    u.put("phase", "diffusion");
                                    u.put("step", Math.max(curStep, pStep));
                                    u.put("totalSteps", steps);
                                    u.put("pass", curPass);
                                    u.put("totalPasses", totalPasses);
                                    u.put("layer", 32);
                                    u.put("llmCached", llmCached);
                                    u.put("llmSec", llmSec);
                                    u.put("percent", lastPct);
                                    u.put("phaseLabel", String.format(Locale.US, "Draft preview · Step %d/%d", pStep, steps));
                                    emit(u,
                                            String.format(Locale.US, "S%d/%d · %d%%", Math.max(curStep, pStep), steps, lastPct),
                                            String.format(Locale.US, "Step %d draft rendered · %.1f°C", pStep, u.optDouble("tempC", 0)),
                                            String.format(Locale.US, "S%d/%d %d%%", Math.max(curStep, pStep), steps, lastPct));
                                }
                            }
                        } else if (sub.startsWith("VAE_START")) {
                            vaeTiles = parseIntArg(sub, "tiles=", 1);
                            lastPct = 89;
                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "vae");
                            u.put("step", steps);
                            u.put("totalSteps", steps);
                            u.put("vaeTile", 1);
                            u.put("vaeTiles", vaeTiles);
                            u.put("vaeStage", 1);
                            u.put("llmCached", llmCached);
                            u.put("llmSec", llmSec);
                            u.put("phaseLabel", String.format(Locale.US, "WanVAE NPU Decode · Tile 1/%d", vaeTiles));
                            u.put("percent", lastPct);
                            emit(u, "VAE · 89%",
                                    String.format(Locale.US, "Decoding full-res RGB (%d tile%s)...", vaeTiles, vaeTiles > 1 ? "s" : ""),
                                    "VAE 89%");
                        } else if (sub.startsWith("VAE_PROGRESS")) {
                            int[] tPair = parsePairArg(sub, "tile=");
                            int[] stPair = parsePairArg(sub, "stage=");
                            if (tPair != null) { vaeTile = tPair[0]; vaeTiles = Math.max(1, tPair[1]); }
                            if (stPair != null) { vaeStage = stPair[0]; }
                            double vFrac = ((vaeTile - 1) + (vaeStage / 6.0)) / Math.max(1.0, vaeTiles);
                            int pct = 89 + (int) Math.round(vFrac * 10.0);
                            if (pct > 99) pct = 99;
                            lastPct = pct;
                            JSONObject u = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                            u.put("status", "running");
                            u.put("phase", "vae");
                            u.put("step", steps);
                            u.put("totalSteps", steps);
                            u.put("vaeTile", vaeTile);
                            u.put("vaeTiles", vaeTiles);
                            u.put("vaeStage", vaeStage);
                            u.put("llmCached", llmCached);
                            u.put("llmSec", llmSec);
                            u.put("phaseLabel", String.format(Locale.US, "WanVAE NPU · Tile %d/%d · Stage %d/6", vaeTile, vaeTiles, vaeStage));
                            u.put("percent", pct);
                            emit(u, String.format(Locale.US, "VAE · %d%%", pct),
                                    String.format(Locale.US, "Tile %d/%d · Stage %d/6 · %.1f°C", vaeTile, vaeTiles, vaeStage, u.optDouble("tempC", 0)),
                                    String.format(Locale.US, "VAE %d%%", pct));
                        }
                    }
                }
            }

            int rc = proc.waitFor();
            double totalSec = (System.currentTimeMillis() - tStart) / 1000.0;

            if (sCancelled.get()) {
                if (outFile != null && outFile.exists()) outFile.delete();
                JSONObject c = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                c.put("status", "cancelled");
                c.put("phase", "idle");
                c.put("phaseLabel", "Generation cancelled");
                c.put("percent", 0);
                emit(c, null, null, null);
            } else if (rc == 0 && outFile != null && outFile.exists() && outFile.length() > 1000) {
                JSONObject meta = new JSONObject();
                meta.put("file", outFileName);
                meta.put("prompt", prompt);
                meta.put("finalPrompt", finalPrompt);
                meta.put("negPrompt", negPrompt);
                meta.put("modelId", modelId);
                meta.put("width", width);
                meta.put("height", height);
                meta.put("steps", steps);
                meta.put("cfg", cfgScale);
                meta.put("seed", seed);
                meta.put("elapsedSec", Math.round(totalSec * 10.0) / 10.0);
                meta.put("tempC", Math.round(TelemetryHelper.getBatteryTempC(this) * 10.0) / 10.0);
                meta.put("createdAt", System.currentTimeMillis());
                try (FileOutputStream fos = new FileOutputStream(new File(outDir, outFileName + ".json"))) {
                    fos.write(meta.toString(2).getBytes(StandardCharsets.UTF_8));
                } catch (Throwable ignored) {}

                MediaScannerConnection.scanFile(this, new String[]{outFile.getAbsolutePath()}, new String[]{"image/png"}, null);

                JSONObject d = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                d.put("status", "done");
                d.put("phase", "done");
                d.put("phaseLabel", String.format(Locale.US, "Finished in %.1fs", totalSec));
                d.put("percent", 100);
                d.put("imageFile", outFileName);
                d.put("meta", meta);
                emit(d, null, null, null);

                if (!sAppVisible) {
                    postDoneNotification(outFile, width, height, totalSec, prompt);
                }
            } else {
                JSONObject e = baseState(prompt, modelId, width, height, steps, cfgScale, seed, tStart, lastPreviewUrl, lastPreviewStep, previewHistory);
                e.put("status", "error");
                e.put("phase", "error");
                e.put("phaseLabel", "Engine exited with code " + rc);
                e.put("error", tailLogs.toString());
                e.put("percent", 0);
                emit(e, null, null, null);
            }
        } catch (Throwable t) {
            try {
                JSONObject e = makeIdleState();
                e.put("status", "error");
                e.put("phase", "error");
                e.put("phaseLabel", t.getMessage() != null ? t.getMessage() : t.toString());
                e.put("error", t.toString() + "\n" + tailLogs);
                emit(e, null, null, null);
            } catch (Throwable ignored) {}
        } finally {
            sProcess = null;
            sRunning.set(false);
            releaseWakeLock();
            stopForeground(true);
            stopSelf();
        }
    }

    private JSONObject baseState(String prompt, String modelId, int w, int h, int steps, double cfg, long seed,
                                 long tStart, String previewUrl, int previewStep, JSONArray previewHistory) {
        JSONObject o = new JSONObject();
        try {
            o.put("prompt", prompt);
            o.put("modelId", modelId);
            o.put("width", w);
            o.put("height", h);
            o.put("totalSteps", steps);
            o.put("cfg", cfg);
            o.put("seed", seed);
            o.put("elapsedSec", Math.round(((System.currentTimeMillis() - tStart) / 1000.0) * 10.0) / 10.0);
            o.put("tempC", Math.round(TelemetryHelper.getBatteryTempC(this) * 10.0) / 10.0);
            o.put("freeRamGb", Math.round(TelemetryHelper.getFreeRamGb() * 10.0) / 10.0);
            if (previewUrl != null && !previewUrl.isEmpty()) {
                o.put("previewUrl", previewUrl);
                o.put("previewStep", previewStep);
            }
            if (previewHistory != null && previewHistory.length() > 0) {
                o.put("previewHistory", previewHistory);
            }
        } catch (Throwable ignored) {}
        return o;
    }

    private static String fmtEta(long sec) {
        if (sec < 60) return sec + "s";
        return (sec / 60) + "m" + String.format(Locale.US, "%02ds", sec % 60);
    }

    private static int parseIntArg(String s, String key, int defVal) {
        int idx = s.indexOf(key);
        if (idx < 0) return defVal;
        int start = idx + key.length();
        int end = start;
        while (end < s.length() && (Character.isDigit(s.charAt(end)) || s.charAt(end) == '-')) end++;
        try { return Integer.parseInt(s.substring(start, end)); } catch (Throwable e) { return defVal; }
    }

    private static double parseDoubleArg(String s, String key, double defVal) {
        int idx = s.indexOf(key);
        if (idx < 0) return defVal;
        int start = idx + key.length();
        int end = start;
        while (end < s.length() && (Character.isDigit(s.charAt(end)) || s.charAt(end) == '.' || s.charAt(end) == '-')) end++;
        try { return Double.parseDouble(s.substring(start, end)); } catch (Throwable e) { return defVal; }
    }

    private static int[] parsePairArg(String s, String key) {
        int idx = s.indexOf(key);
        if (idx < 0) return null;
        int start = idx + key.length();
        int end = s.indexOf(' ', start);
        if (end < 0) end = s.length();
        String tok = s.substring(start, end).trim();
        String[] parts = tok.split("/");
        if (parts.length != 2) return null;
        try {
            return new int[]{Integer.parseInt(parts[0]), Integer.parseInt(parts[1])};
        } catch (Throwable e) {
            return null;
        }
    }

    private void acquireWakeLock() {
        try {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            if (pm != null) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "QwenNpuStudio::GenLock");
                wakeLock.acquire(60 * 60 * 1000L);
            }
        } catch (Throwable ignored) {}
    }

    private void releaseWakeLock() {
        try {
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        } catch (Throwable ignored) {}
    }

    private void createNotificationChannels() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            if (nm == null) return;
            try { nm.deleteNotificationChannel("npu890_gen"); } catch (Throwable ignored) {}

            // IMPORTANCE_DEFAULT (silent) is required by Android 16/17 Live Updates / ColorOS Dynamic Island
            NotificationChannel live = new NotificationChannel(CHANNEL_LIVE_ID, "NPU Live Progress (Dynamic Island)", NotificationManager.IMPORTANCE_DEFAULT);
            live.setDescription("Live generation progress in status bar & Find X8 Live Alerts capsule");
            live.setSound(null, null);
            live.enableVibration(false);
            live.enableLights(false);
            live.setShowBadge(false);
            live.setLockscreenVisibility(Notification.VISIBILITY_PUBLIC);
            nm.createNotificationChannel(live);

            NotificationChannel done = new NotificationChannel(CHANNEL_DONE_ID, "Generation Completed", NotificationManager.IMPORTANCE_DEFAULT);
            done.setDescription("Notifies when background NPU generation finishes");
            nm.createNotificationChannel(done);
        }
    }

    private Notification buildLiveNotification(String title, String text, String shortChip, int percent) {
        Intent open = new Intent(this, MainActivity.class);
        open.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        PendingIntent pi = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);

        Intent cancelIntent = new Intent(this, GenerationService.class);
        cancelIntent.setAction(ACTION_CANCEL);
        PendingIntent cancelPi = PendingIntent.getService(this, 1, cancelIntent, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);

        int clamped = Math.max(0, Math.min(100, percent));

        Notification.Builder b = (Build.VERSION.SDK_INT >= 26)
                ? new Notification.Builder(this, CHANNEL_LIVE_ID)
                : new Notification.Builder(this);

        b.setContentTitle(title != null && !title.isEmpty() ? title : "Qwen 2.1 · NPU 890")
                .setContentText(text != null ? text : "Generating on MediaTek NPU 890")
                .setSmallIcon(R.drawable.ic_stat_npu)
                .setColor(0xFF9B72CB)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setCategory(Notification.CATEGORY_PROGRESS)
                .setVisibility(Notification.VISIBILITY_PUBLIC)
                .setContentIntent(pi)
                .setProgress(100, clamped, clamped <= 0)
                .addAction(new Notification.Action.Builder(null, "Cancel", cancelPi).build());

        Bitmap thumb = lastPreviewBitmap;
        if (thumb != null && !thumb.isRecycled()) {
            b.setLargeIcon(thumb);
        }

        // Android 16/17 Official Live Updates / OPPO Find X8 Dynamic Island Promotion
        if (Build.VERSION.SDK_INT >= 36) {
            try {
                Method setPromoted = Notification.Builder.class.getMethod("setRequestPromotedOngoing", boolean.class);
                setPromoted.invoke(b, true);
            } catch (Throwable ignored) {}
            try {
                Bundle extras = new Bundle();
                extras.putBoolean("android.requestPromotedOngoing", true);
                b.addExtras(extras);
            } catch (Throwable ignored) {}
            if (shortChip != null && !shortChip.isEmpty()) {
                try {
                    Method setShort = Notification.Builder.class.getMethod("setShortCriticalText", CharSequence.class);
                    setShort.invoke(b, shortChip);
                } catch (Throwable ignored) {}
            }
            try {
                Class<?> psClass = Class.forName("android.app.Notification$ProgressStyle");
                Class<?> segClass = Class.forName("android.app.Notification$ProgressStyle$Segment");
                Object ps = psClass.getConstructor().newInstance();
                Constructor<?> segCtor = segClass.getConstructor(int.class);
                Object seg1 = segCtor.newInstance(10);
                Object seg2 = segCtor.newInstance(78);
                Object seg3 = segCtor.newInstance(12);
                try {
                    Method setColor = segClass.getMethod("setColor", int.class);
                    setColor.invoke(seg1, 0xFF4285F4);
                    setColor.invoke(seg2, 0xFF9B72CB);
                    setColor.invoke(seg3, 0xFF4ADE80);
                } catch (Throwable ignored) {}
                Method addSeg = psClass.getMethod("addProgressSegment", segClass);
                addSeg.invoke(ps, seg1);
                addSeg.invoke(ps, seg2);
                addSeg.invoke(ps, seg3);
                psClass.getMethod("setProgress", int.class).invoke(ps, clamped);
                psClass.getMethod("setStyledByProgress", boolean.class).invoke(ps, true);
                if (clamped <= 0) {
                    psClass.getMethod("setProgressIndeterminate", boolean.class).invoke(ps, true);
                }
                b.setStyle((Notification.Style) ps);
            } catch (Throwable ignored) {}
        }

        return b.build();
    }

    private void updateNotification(String title, String text, String shortChip, int percent) {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (nm != null) nm.notify(NOTIF_ID, buildLiveNotification(title, text, shortChip, percent));
    }

    private void postDoneNotification(File outFile, int w, int h, double sec, String prompt) {
        try {
            Intent open = new Intent(this, MainActivity.class);
            open.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
            PendingIntent pi = PendingIntent.getActivity(this, 2, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);

            Notification.Builder b = (Build.VERSION.SDK_INT >= 26)
                    ? new Notification.Builder(this, CHANNEL_DONE_ID)
                    : new Notification.Builder(this);

            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inSampleSize = (w >= 1024) ? 4 : 2;
            Bitmap preview = BitmapFactory.decodeFile(outFile.getAbsolutePath(), opts);

            b.setContentTitle(String.format(Locale.US, "Image ready · %dx%d · %.1fs", w, h, sec))
                    .setContentText(prompt.isEmpty() ? outFile.getName() : prompt)
                    .setSmallIcon(R.drawable.ic_stat_npu)
                    .setColor(0xFFF05A28)
                    .setAutoCancel(true)
                    .setContentIntent(pi);
            if (preview != null) {
                b.setLargeIcon(preview);
                b.setStyle(new Notification.BigPictureStyle().bigPicture(preview).bigLargeIcon((Bitmap) null));
            }
            NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            if (nm != null) nm.notify(NOTIF_DONE_ID, b.build());
        } catch (Throwable ignored) {}
    }
}
