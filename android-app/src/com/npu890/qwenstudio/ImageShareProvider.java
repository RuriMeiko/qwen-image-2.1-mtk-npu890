package com.npu890.qwenstudio;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileNotFoundException;

public class ImageShareProvider extends ContentProvider {
    public static final String AUTHORITY = "com.npu890.qwenstudio.share";

    public static Uri uriForFile(String fileName) {
        String safe = new File(fileName).getName();
        return new Uri.Builder()
                .scheme("content")
                .authority(AUTHORITY)
                .appendPath(safe)
                .build();
    }

    private File resolveSafeFile(Uri uri) throws FileNotFoundException {
        if (uri == null) throw new FileNotFoundException("Null URI");
        String seg = uri.getLastPathSegment();
        if (seg == null || seg.isEmpty() || seg.startsWith(".")) {
            throw new FileNotFoundException("Invalid filename");
        }
        String safe = new File(seg).getName();
        String low = safe.toLowerCase();
        if (!(low.endsWith(".png") || low.endsWith(".jpg") || low.endsWith(".jpeg") || low.endsWith(".webp"))) {
            throw new FileNotFoundException("Unsupported media type");
        }
        File f = new File(TelemetryHelper.OUTPUT_DIR, safe);
        if (!f.exists() || !f.isFile()) {
            throw new FileNotFoundException("Image not found: " + safe);
        }
        return f;
    }

    @Override
    public boolean onCreate() {
        return true;
    }

    @Override
    public String getType(Uri uri) {
        String seg = uri != null ? uri.getLastPathSegment() : null;
        if (seg != null) {
            String low = seg.toLowerCase();
            if (low.endsWith(".jpg") || low.endsWith(".jpeg")) return "image/jpeg";
            if (low.endsWith(".webp")) return "image/webp";
        }
        return "image/png";
    }

    @Override
    public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        if (mode != null && mode.contains("w")) {
            throw new SecurityException("Read-only provider");
        }
        File f = resolveSafeFile(uri);
        return ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override
    public Cursor query(Uri uri, String[] projection, String selection, String[] selectionArgs, String sortOrder) {
        try {
            File f = resolveSafeFile(uri);
            String[] cols = (projection != null && projection.length > 0)
                    ? projection
                    : new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE};
            MatrixCursor cursor = new MatrixCursor(cols, 1);
            Object[] row = new Object[cols.length];
            for (int i = 0; i < cols.length; i++) {
                if (OpenableColumns.DISPLAY_NAME.equals(cols[i])) {
                    row[i] = f.getName();
                } else if (OpenableColumns.SIZE.equals(cols[i])) {
                    row[i] = f.length();
                } else {
                    row[i] = null;
                }
            }
            cursor.addRow(row);
            return cursor;
        } catch (Throwable ignored) {
            return new MatrixCursor(new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE}, 0);
        }
    }

    @Override
    public Uri insert(Uri uri, ContentValues values) {
        throw new UnsupportedOperationException("Read-only");
    }

    @Override
    public int delete(Uri uri, String selection, String[] selectionArgs) {
        throw new UnsupportedOperationException("Read-only");
    }

    @Override
    public int update(Uri uri, ContentValues values, String selection, String[] selectionArgs) {
        throw new UnsupportedOperationException("Read-only");
    }
}
