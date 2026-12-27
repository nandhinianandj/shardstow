package com.shardstow.app;

/**
 * Thin JNI bridge into `libshardstow_ffi.so` (zero CUDA, zero mmap, Seek + Read).
 */
public final class NativeBridge {
    static {
        System.loadLibrary("shardstow_ffi");
    }

    private NativeBridge() {}

    public interface ChunkCallback {
        boolean onChunk(String text);
        void onError(String message);
    }

    public interface ExportCallback {
        boolean onProgress(int chaptersDone, int chaptersTotal, long tokensDone, long tokensTotal);
    }

    public static native long nativeOpenVault(String rootDir);
    public static native long nativeOpenVaultFds(
            int catalogFd,
            int vaultFd,
            int zstdDictFd,
            int mediaFd,
            int modelFd,
            int vocabFd,
            int manifestFd,
            int fotVocabFd,
            int fotTableFd
    );
    public static native long nativeOpenVaultFdsMulti(
            int catalogFd,
            int vaultFd,
            int zstdDictFd,
            int mediaFd,
            int modelFd,
            int vocabFd,
            int manifestFd,
            int[] extraPlmFds,
            int fotVocabFd,
            int fotTableFd
    );
    public static native String nativeLastError();
    public static native String nativeInfoJson(long handle);
    public static native String nativeSearchJson(long handle, String query, int limit);
    public static native String nativeChaptersJson(long handle, long bookId);
    public static native boolean nativeReadChapterStream(long handle, long bookId, int chapterIndex, ChunkCallback callback);
    public static native String nativeExportBook(long handle, long bookId, String fmt, String outDir);
    public static native String nativeExportBookProgress(long handle, long bookId, String fmt, String outDir, ExportCallback callback);
    public static native void nativeClose(long handle);
}
