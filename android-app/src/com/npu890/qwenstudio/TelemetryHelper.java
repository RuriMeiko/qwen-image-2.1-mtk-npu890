package com.npu890.qwenstudio;

import android.app.NotificationManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Environment;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.lang.reflect.Method;

public class TelemetryHelper {
    public static final String MODEL_BASE_DIR = "/sdcard/Qwen21_NPU";
    public static final String OUTPUT_DIR = "/sdcard/Pictures/Qwen21_NPU";

    // Cache static DLA inventory so idle telemetry does zero filesystem I/O
    private static volatile JSONArray sCachedModels = null;
    private static volatile int sCachedMaxAttnS = 0;
    private static volatile boolean sCachedHasVae = false;
    private static volatile boolean sCachedHasVae576 = false;
    private static volatile boolean sCachedHasNativeStage1 = false;
    private static volatile boolean sLastHasStorage = false;

    public static double getBatteryTempC(Context ctx) {
        try {
            Intent i = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (i != null) {
                int tenths = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0);
                return tenths / 10.0;
            }
        } catch (Throwable ignored) {}
        return 0.0;
    }

    public static int getBatteryLevel(Context ctx) {
        try {
            Intent i = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (i != null) {
                int lvl = i.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
                int scale = i.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
                if (lvl >= 0 && scale > 0) return (lvl * 100) / scale;
            }
        } catch (Throwable ignored) {}
        return -1;
    }

    public static double getFreeRamGb() {
        try (BufferedReader br = new BufferedReader(new FileReader("/proc/meminfo"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("MemAvailable:")) {
                    String[] parts = line.trim().split("\\s+");
                    if (parts.length >= 2) {
                        long kb = Long.parseLong(parts[1]);
                        return kb / (1024.0 * 1024.0);
                    }
                }
            }
        } catch (Throwable ignored) {}
        return 0.0;
    }

    public static boolean hasStorageAccess() {
        if (Build.VERSION.SDK_INT >= 30) {
            return Environment.isExternalStorageManager();
        }
        return true;
    }

    public static boolean isLiveUpdatesSupported() {
        return Build.VERSION.SDK_INT >= 36;
    }

    public static boolean canPostLiveUpdates(Context ctx) {
        if (Build.VERSION.SDK_INT < 36) return false;
        try {
            NotificationManager nm = (NotificationManager) ctx.getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm == null) return false;
            Method m = NotificationManager.class.getMethod("canPostPromotedNotifications");
            Object r = m.invoke(nm);
            return Boolean.TRUE.equals(r);
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static synchronized void ensureModelsScanned(boolean force) {
        boolean hasStorage = hasStorageAccess();
        if (!force && sCachedModels != null && hasStorage == sLastHasStorage) return;
        sLastHasStorage = hasStorage;

        JSONArray models = new JSONArray();
        String primaryDla = MODEL_BASE_DIR + "/dla_1152_v136_studio";
        if (!new File(primaryDla, "manifest.bin").exists()) {
            primaryDla = MODEL_BASE_DIR + "/dla_1152_v13_pro";
        }
        addModelIfPresent(models, "studio_std4", "Studio 16A8W · Chuẩn",
                "16A8W-down 32L · Sạch nền trời & sắc nét · 4 bước",
                primaryDla, 4, 1.0, 0.0, 1);
        addModelIfPresent(models, "studio_fast3", "Studio 16A8W · Nhanh",
                "16A8W-down 32L · ~40s cache / ~54s mới · 3 bước",
                primaryDla, 3, 1.0, 0.0, 2);
        addModelIfPresent(models, "studio_exact4", "Studio 16A8W · Gốc",
                "16A8W-down 32L · Đủ 32×4 lớp không bỏ qua · Nét tối đa",
                primaryDla, 4, 1.0, 0.0, 0);
        if (new File(MODEL_BASE_DIR + "/dla_1152_i8_fused/manifest.bin").exists()) {
            addModelIfPresent(models, "v12_fused", "INT8 v12.4 (16A8W)",
                    "Bản v12.4 16A8W-down gốc · 4 bước",
                    MODEL_BASE_DIR + "/dla_1152_i8_fused", 4, 1.0, 0.0, 1);
        }
        sCachedModels = models;

        sCachedHasNativeStage1 = new File(MODEL_BASE_DIR + "/llm_dla/manifest.bin").exists() &&
                                 new File(MODEL_BASE_DIR + "/vit_dla/manifest.bin").exists() &&
                                 new File(MODEL_BASE_DIR + "/vae_enc_dla/enc_e0.dla").exists();

        int maxAttnS = 0;
        if (new File(MODEL_BASE_DIR + "/attn_dla/attn_1152.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_1c_h8_1152.dla").exists()) maxAttnS = 1152;
        if (new File(MODEL_BASE_DIR + "/attn_dla/attn_q512_k2560_h8.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_q512_k2560_h16.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_1c_h8_q512_2560.dla").exists()) maxAttnS = 2560;
        if (new File(MODEL_BASE_DIR + "/attn_dla/attn_q512_k3328_h8.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_q560_k3360_h32.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_1c_h8_q560_3360.dla").exists()) maxAttnS = 3360;
        if (new File(MODEL_BASE_DIR + "/attn_dla/attn_q512_k4352_h8.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_q1088_k4352_h32.dla").exists() ||
            new File(MODEL_BASE_DIR + "/attn_dla/attn_1c_h8_q1088_4352.dla").exists()) maxAttnS = 4352;
        sCachedMaxAttnS = maxAttnS;
        sCachedHasVae = new File(MODEL_BASE_DIR + "/vae_dla/vae_s4.dla").exists();
        sCachedHasVae576 = new File(MODEL_BASE_DIR + "/vae_576_1c_dla/vae_s4.dla").exists() ||
                           new File(MODEL_BASE_DIR + "/vae_576_dla/vae_s4.dla").exists();
    }

    public static JSONObject getSystemState(Context ctx) {
        return getSystemState(ctx, false);
    }

    public static JSONObject getSystemState(Context ctx, boolean forceRescan) {
        ensureModelsScanned(forceRescan);
        JSONObject o = new JSONObject();
        try {
            o.put("tempC", Math.round(getBatteryTempC(ctx) * 10.0) / 10.0);
            o.put("batteryPct", getBatteryLevel(ctx));
            o.put("freeRamGb", Math.round(getFreeRamGb() * 10.0) / 10.0);
            o.put("hasStorage", hasStorageAccess());
            o.put("sdkInt", Build.VERSION.SDK_INT);
            o.put("liveUpdatesSupported", isLiveUpdatesSupported());
            o.put("canPostLiveUpdates", canPostLiveUpdates(ctx));

            String hw = Build.HARDWARE != null ? Build.HARDWARE : "";
            String model = Build.MODEL != null ? Build.MODEL : "";
            String friendlyModel = "CPH2651".equalsIgnoreCase(model) ? "OPPO Find X8" : model;
            String friendlySoc = hw.toLowerCase().contains("6991") ? "Dimensity 9400 · NPU 890" : (hw + " · " + model);
            o.put("deviceName", friendlyModel);
            o.put("soc", friendlySoc);
            o.put("models", sCachedModels != null ? sCachedModels : new JSONArray());
            o.put("maxAttnS", sCachedMaxAttnS);
            o.put("hasVae", sCachedHasVae);
            o.put("hasVae576", sCachedHasVae576);
            o.put("hasNativeStage1", sCachedHasNativeStage1);
        } catch (Throwable ignored) {}
        return o;
    }

    private static void addModelIfPresent(JSONArray arr, String id, String label, String desc,
                                          String dlaDir, int defSteps, double defCfg, double shiftTerminal, int defTaylor) {
        try {
            boolean ready = new File(dlaDir, "manifest.bin").exists();
            JSONObject m = new JSONObject();
            m.put("id", id);
            m.put("label", label);
            m.put("desc", desc);
            m.put("dlaDir", dlaDir);
            m.put("defaultSteps", defSteps);
            m.put("defaultCfg", defCfg);
            m.put("shiftTerminal", shiftTerminal);
            m.put("defaultTaylor", defTaylor);
            m.put("ready", ready);
            arr.put(m);
        } catch (Throwable ignored) {}
    }
}
