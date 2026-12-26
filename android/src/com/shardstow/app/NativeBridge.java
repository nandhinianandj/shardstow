package com.shardstow.app;

/**
 * Thin JNI bridge into `libshardstow_ffi.so` (zero CUDA, zero mmap, Seek + Read).
 */
public final class NativeBridge {
    static {
        System.loadLibrary("shardstow_ffi");
    }

    private NativeBridge() {}

    public static native long nativeOpenVault(String rootDir);
    public static native String nativeLastError();
    public static native String nativeInfoJson(long handle);
    public static native String nativeSearchJson(long handle, String query, int limit);
    public static native String nativeChaptersJson(long handle, long bookId);
    public static native String nativeReadChapter(long handle, long bookId, int chapterIndex);
    public static native String nativeExportBook(long handle, long bookId, String fmt, String outDir);
    public static native void nativeClose(long handle);
}
