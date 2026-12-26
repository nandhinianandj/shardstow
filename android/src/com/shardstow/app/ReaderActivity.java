package com.shardstow.app;

import android.app.Activity;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.util.TypedValue;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Simple chapter previewer (intentionally no custom highlight/annotation UI — Spec v1.0 Section 2).
 */
public final class ReaderActivity extends Activity {
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private TextView bodyView;
    private float textSizeSp = 17f;
    private volatile boolean cancelled = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        long bookId = getIntent().getLongExtra("book_id", 0);
        int chapterIndex = getIntent().getIntExtra("chapter_index", 0);
        String title = getIntent().getStringExtra("chapter_title");

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setFitsSystemWindows(true);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        int pad = dp(12);
        bar.setPadding(pad, dp(8), pad, dp(8));

        TextView titleView = new TextView(this);
        titleView.setText(title == null ? "" : title);
        titleView.setTextSize(16f);
        bar.addView(titleView, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        Button smallerBtn = new Button(this);
        smallerBtn.setText(getString(R.string.btn_font_smaller));
        smallerBtn.setOnClickListener(v -> {
            textSizeSp = Math.max(12f, textSizeSp - 2f);
            bodyView.setTextSize(TypedValue.COMPLEX_UNIT_SP, textSizeSp);
        });
        Button largerBtn = new Button(this);
        largerBtn.setText(getString(R.string.btn_font_larger));
        largerBtn.setOnClickListener(v -> {
            textSizeSp = Math.min(30f, textSizeSp + 2f);
            bodyView.setTextSize(TypedValue.COMPLEX_UNIT_SP, textSizeSp);
        });
        bar.addView(smallerBtn);
        bar.addView(largerBtn);
        root.addView(bar);

        TextView metaView = new TextView(this);
        metaView.setPadding(dp(16), 0, dp(16), dp(4));
        metaView.setTextSize(12f);
        root.addView(metaView);

        ScrollView scroll = new ScrollView(this);
        bodyView = new TextView(this);
        bodyView.setPadding(dp(16), dp(8), dp(16), dp(24));
        bodyView.setTextSize(TypedValue.COMPLEX_UNIT_SP, textSizeSp);
        bodyView.setLineSpacing(0f, 1.35f);
        bodyView.setText(getString(R.string.status_loading_chapter));
        scroll.addView(bodyView);
        root.addView(scroll, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);

        long handle = MainActivity.sVaultHandle;
        io.execute(() -> {
            if (handle == 0) {
                runOnUiThread(() -> bodyView.setText(getString(R.string.err_read_failed, getString(R.string.status_no_vault))));
                return;
            }
            final long t0 = SystemClock.elapsedRealtime();
            final long[] ttfb = {-1L};
            final int[] totalChars = {0};
            final boolean[] sawChunk = {false};
            final String[] streamErr = {null};

            boolean ok = NativeBridge.nativeReadChapterStream(handle, bookId, chapterIndex, new NativeBridge.ChunkCallback() {
                @Override
                public boolean onChunk(String text) {
                    if (cancelled || isFinishing() || isDestroyed()) {
                        return false;
                    }
                    long now = SystemClock.elapsedRealtime();
                    final boolean first = !sawChunk[0];
                    if (first) {
                        sawChunk[0] = true;
                        ttfb[0] = now - t0;
                    }
                    totalChars[0] += text.length();
                    final int charsSoFar = totalChars[0];
                    final long ttfbMs = ttfb[0];
                    runOnUiThread(() -> {
                        if (cancelled) return;
                        if (first) {
                            bodyView.setText(text);
                        } else {
                            bodyView.append(text);
                        }
                        metaView.setText(getString(R.string.status_chapter_streaming, charsSoFar, ttfbMs));
                    });
                    return true;
                }

                @Override
                public void onError(String message) {
                    streamErr[0] = message;
                }
            });

            long totalMs = SystemClock.elapsedRealtime() - t0;
            String err = ok ? null : (streamErr[0] != null ? streamErr[0] : NativeBridge.nativeLastError());
            Log.i("shardstow", "streamChapter book=" + bookId + " ch=" + chapterIndex + " chars=" + totalChars[0] + " ttfb=" + ttfb[0] + "ms total=" + totalMs + "ms ok=" + ok);
            if (cancelled) {
                return;
            }
            runOnUiThread(() -> {
                if (ok) {
                    if (!sawChunk[0]) {
                        bodyView.setText("");
                    }
                    long firstMs = ttfb[0] >= 0 ? ttfb[0] : totalMs;
                    metaView.setText(getString(R.string.status_chapter_timed, totalChars[0], firstMs, totalMs));
                } else {
                    bodyView.setText(getString(R.string.err_read_failed, err == null ? "" : err));
                }
            });
        });
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onDestroy() {
        cancelled = true;
        super.onDestroy();
        io.shutdown();
    }
}
