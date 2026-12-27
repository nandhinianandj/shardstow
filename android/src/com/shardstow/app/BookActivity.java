package com.shardstow.app;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class BookActivity extends Activity {
    private static final int REQ_SAVE_COPY = 2001;
    private static final int PROGRESS_MAX = 1000;

    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final AtomicBoolean cancelRequested = new AtomicBoolean(false);
    private long bookId;
    private String bookTitle;
    private Button epubBtn;
    private Button mdBtn;
    private Button cancelBtn;
    private LinearLayout postExportRow;
    private ProgressBar exportBar;
    private TextView statusView;
    private boolean isExporting = false;
    private File lastExportedFile;
    private String lastExportMime;
    private final List<JSONObject> chapters = new ArrayList<>();
    private ArrayAdapter<String> adapter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        String author = "";
        String tags = "";
        try {
            JSONObject book = new JSONObject(getIntent().getStringExtra("book_json"));
            bookId = book.optLong("id", 0);
            bookTitle = book.optString("title", "");
            author = book.optString("author", "");
            JSONArray tArr = book.optJSONArray("tags");
            if (tArr != null) {
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < tArr.length(); i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(tArr.optString(i));
                }
                tags = sb.toString();
            }
        } catch (Exception e) {
            finish();
            return;
        }

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setFitsSystemWindows(true);
        int pad = dp(16);
        root.setPadding(pad, pad, pad, pad);

        TextView titleView = new TextView(this);
        titleView.setText(bookTitle);
        titleView.setTextSize(20f);
        root.addView(titleView);

        TextView metaView = new TextView(this);
        metaView.setText(getString(R.string.book_by, author) + (tags.isEmpty() ? "" : "\n" + getString(R.string.book_tags, tags)));
        metaView.setPadding(0, dp(4), 0, dp(10));
        root.addView(metaView);

        LinearLayout btnRow = new LinearLayout(this);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);
        epubBtn = new Button(this);
        epubBtn.setText(getString(R.string.btn_open_epub));
        epubBtn.setOnClickListener(v -> exportAndOpen("epub", "application/epub+zip"));
        mdBtn = new Button(this);
        mdBtn.setText(getString(R.string.btn_open_md));
        mdBtn.setOnClickListener(v -> exportAndOpen("md", "text/markdown"));
        btnRow.addView(epubBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        btnRow.addView(mdBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(btnRow);

        exportBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        exportBar.setMax(PROGRESS_MAX);
        exportBar.setIndeterminate(true);
        exportBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams barParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        );
        barParams.topMargin = dp(6);
        root.addView(exportBar, barParams);

        LinearLayout statusRow = new LinearLayout(this);
        statusRow.setOrientation(LinearLayout.HORIZONTAL);
        statusRow.setGravity(Gravity.CENTER_VERTICAL);
        statusRow.setPadding(0, dp(4), 0, dp(4));
        statusView = new TextView(this);
        statusRow.addView(statusView, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        cancelBtn = new Button(this);
        cancelBtn.setText(getString(R.string.btn_cancel_export));
        cancelBtn.setVisibility(View.GONE);
        cancelBtn.setOnClickListener(v -> requestCancel());
        statusRow.addView(cancelBtn, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        ));
        root.addView(statusRow);

        postExportRow = new LinearLayout(this);
        postExportRow.setOrientation(LinearLayout.HORIZONTAL);
        postExportRow.setVisibility(View.GONE);
        Button openAgainBtn = new Button(this);
        openAgainBtn.setText(getString(R.string.btn_open_again));
        openAgainBtn.setOnClickListener(v -> openLastExport());
        Button saveCopyBtn = new Button(this);
        saveCopyBtn.setText(getString(R.string.btn_save_copy));
        saveCopyBtn.setOnClickListener(v -> promptSaveCopy());
        Button shareBtn = new Button(this);
        shareBtn.setText(getString(R.string.btn_share_export));
        shareBtn.setOnClickListener(v -> shareLastExport());
        postExportRow.addView(openAgainBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        postExportRow.addView(saveCopyBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        postExportRow.addView(shareBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(postExportRow);

        TextView chHeading = new TextView(this);
        chHeading.setText(getString(R.string.chapters_heading));
        chHeading.setTextSize(16f);
        chHeading.setPadding(0, dp(8), 0, dp(4));
        root.addView(chHeading);

        ListView chList = new ListView(this);
        adapter = new ArrayAdapter<>(this, android.R.layout.simple_list_item_1, new ArrayList<>());
        chList.setAdapter(adapter);
        chList.setOnItemClickListener((parent, view, pos, id) -> {
            if (pos >= 0 && pos < chapters.size()) {
                JSONObject ch = chapters.get(pos);
                Intent intent = new Intent(this, ReaderActivity.class);
                intent.putExtra("book_id", bookId);
                intent.putExtra("chapter_index", ch.optInt("chapter_index", pos));
                intent.putExtra("chapter_title", ch.optString("title", ""));
                startActivity(intent);
            }
        });
        root.addView(chList, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);
        loadChapters();
    }

    private void loadChapters() {
        long handle = MainActivity.sVaultHandle;
        if (handle == 0) return;
        io.execute(() -> {
            String json = NativeBridge.nativeChaptersJson(handle, bookId);
            runOnUiThread(() -> {
                if (isDestroyed() || isFinishing()) return;
                chapters.clear();
                List<String> rows = new ArrayList<>();
                try {
                    JSONArray arr = new JSONArray(json == null ? "[]" : json);
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject ch = arr.getJSONObject(i);
                        chapters.add(ch);
                        rows.add(ch.optString("title"));
                    }
                } catch (Exception ignored) {
                }
                adapter.clear();
                adapter.addAll(rows);
                adapter.notifyDataSetChanged();
            });
        });
    }

    private void setExporting(boolean busy) {
        isExporting = busy;
        epubBtn.setEnabled(!busy);
        mdBtn.setEnabled(!busy);
        exportBar.setVisibility(busy ? View.VISIBLE : View.GONE);
        cancelBtn.setVisibility(busy ? View.VISIBLE : View.GONE);
        cancelBtn.setEnabled(busy);
        if (busy) {
            exportBar.setIndeterminate(true);
            exportBar.setProgress(0);
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        } else {
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        }
    }

    private void requestCancel() {
        if (!isExporting) return;
        cancelRequested.set(true);
        cancelBtn.setEnabled(false);
        statusView.setText(getString(R.string.status_exporting_cancelling));
    }

    private void exportAndOpen(String fmt, String mimeType) {
        long handle = MainActivity.sVaultHandle;
        if (isExporting || handle == 0) return;
        cancelRequested.set(false);
        setExporting(true);
        statusView.setText(getString(R.string.status_exporting_preparing));
        io.execute(() -> {
            final long t0 = SystemClock.elapsedRealtime();
            final long[] lastUiMs = {0L};
            File outDir = new File(getCacheDir(), "exports");
            if (!outDir.exists()) outDir.mkdirs();
            String path = NativeBridge.nativeExportBookProgress(
                    handle,
                    bookId,
                    fmt,
                    outDir.getAbsolutePath(),
                    (chaptersDone, chaptersTotal, tokensDone, tokensTotal) -> {
                        if (cancelRequested.get()) {
                            return false;
                        }
                        long now = SystemClock.elapsedRealtime();
                        boolean milestone = (tokensTotal > 0 && tokensDone == 0)
                                || (tokensTotal > 0 && tokensDone >= tokensTotal)
                                || chaptersDone >= chaptersTotal;
                        if (milestone || now - lastUiMs[0] >= 250L) {
                            lastUiMs[0] = now;
                            final long elapsedMs = now - t0;
                            runOnUiThread(() -> updateProgressUi(
                                    chaptersDone, chaptersTotal, tokensDone, tokensTotal, elapsedMs
                            ));
                        }
                        return !cancelRequested.get();
                    }
            );
            long exportMs = SystemClock.elapsedRealtime() - t0;
            if (path == null) {
                boolean wasCancelled = cancelRequested.get();
                String err = wasCancelled ? "" : NativeBridge.nativeLastError();
                if (wasCancelled) {
                    Log.i("shardstow", "Export cancelled book=" + bookId + " fmt=" + fmt + " after " + exportMs + " ms");
                } else {
                    Log.e("shardstow", "export failed in " + exportMs + " ms: " + err);
                }
                runOnUiThread(() -> {
                    if (isDestroyed() || isFinishing()) return;
                    setExporting(false);
                    if (wasCancelled) {
                        statusView.setText(getString(R.string.status_exporting_cancelled));
                    } else {
                        String msg = getString(R.string.err_export_failed, err);
                        statusView.setText(msg);
                        Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                    }
                });
                return;
            }
            File exported = new File(path);
            long kb = Math.max(1, exported.length() / 1024);
            Log.i("shardstow", "Exported book=" + bookId + " fmt=" + fmt + " size=" + exported.length() + "B in " + exportMs + " ms");
            runOnUiThread(() -> {
                if (isDestroyed() || isFinishing()) return;
                setExporting(false);
                lastExportedFile = exported;
                lastExportMime = mimeType;
                postExportRow.setVisibility(View.VISIBLE);
                statusView.setText(getString(R.string.status_exported_timed, exported.getName(), kb, exportMs));
                openLastExport();
            });
        });
    }

    private void updateProgressUi(
            int chaptersDone,
            int chaptersTotal,
            long tokensDone,
            long tokensTotal,
            long elapsedMs
    ) {
        if (isDestroyed() || isFinishing() || !isExporting || cancelRequested.get()) return;
        String elapsedStr = formatDurationMs(elapsedMs);
        if (tokensTotal > 0) {
            int permille = (int) Math.min(PROGRESS_MAX, (tokensDone * PROGRESS_MAX) / tokensTotal);
            int pct = permille / 10;
            exportBar.setIndeterminate(false);
            exportBar.setProgress(permille);
            String etaStr = "--";
            if (tokensDone >= 32 && elapsedMs >= 500) {
                long remaining = Math.max(0L, tokensTotal - tokensDone);
                long etaMs = (elapsedMs * remaining) / tokensDone;
                etaStr = formatDurationMs(etaMs);
            }
            statusView.setText(getString(
                    R.string.status_exporting_progress,
                    pct,
                    chaptersDone,
                    chaptersTotal,
                    formatCount(tokensDone),
                    formatCount(tokensTotal),
                    elapsedStr,
                    etaStr
            ));
        } else {
            if (chaptersTotal > 0 && chaptersDone > 0) {
                exportBar.setIndeterminate(false);
                exportBar.setProgress((chaptersDone * PROGRESS_MAX) / chaptersTotal);
            }
            statusView.setText(getString(
                    R.string.status_exporting_progress_no_eta,
                    chaptersDone,
                    chaptersTotal,
                    elapsedStr
            ));
        }
    }

    private void openLastExport() {
        if (lastExportedFile == null || lastExportMime == null) return;
        Uri uri = ExportProvider.uriForFile(lastExportedFile);
        Intent viewIntent = new Intent(Intent.ACTION_VIEW);
        viewIntent.setDataAndType(uri, lastExportMime);
        viewIntent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            startActivity(Intent.createChooser(viewIntent, getString(R.string.chooser_open_book)));
        } catch (ActivityNotFoundException e) {
            Toast.makeText(this, getString(R.string.err_no_reader, lastExportedFile.getName()), Toast.LENGTH_LONG).show();
        }
    }

    private void promptSaveCopy() {
        if (lastExportedFile == null || lastExportMime == null) return;
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType(lastExportMime);
        intent.putExtra(Intent.EXTRA_TITLE, lastExportedFile.getName());
        startActivityForResult(intent, REQ_SAVE_COPY);
    }

    private void shareLastExport() {
        if (lastExportedFile == null || lastExportMime == null) return;
        Uri uri = ExportProvider.uriForFile(lastExportedFile);
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType(lastExportMime);
        send.putExtra(Intent.EXTRA_STREAM, uri);
        send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            startActivity(Intent.createChooser(send, getString(R.string.chooser_share_book)));
        } catch (ActivityNotFoundException e) {
            Toast.makeText(this, getString(R.string.err_no_reader, lastExportedFile.getName()), Toast.LENGTH_LONG).show();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_SAVE_COPY && resultCode == RESULT_OK && data != null && data.getData() != null && lastExportedFile != null) {
            Uri dest = data.getData();
            File src = lastExportedFile;
            io.execute(() -> {
                try (InputStream in = new FileInputStream(src);
                     OutputStream out = getContentResolver().openOutputStream(dest)) {
                    if (out == null) throw new IOException("null output stream");
                    byte[] buf = new byte[64 * 1024];
                    int n;
                    while ((n = in.read(buf)) >= 0) {
                        out.write(buf, 0, n);
                    }
                    runOnUiThread(() -> {
                        if (isDestroyed() || isFinishing()) return;
                        String msg = getString(R.string.status_saved_copy, src.getName());
                        statusView.setText(msg);
                        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
                    });
                } catch (Exception e) {
                    runOnUiThread(() -> {
                        if (isDestroyed() || isFinishing()) return;
                        String msg = getString(R.string.err_save_failed, e.getMessage());
                        statusView.setText(msg);
                        Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                    });
                }
            });
        }
    }

    private static String formatCount(long n) {
        if (n >= 1000L) {
            return String.format(Locale.US, "%.1fk", n / 1000.0);
        }
        return Long.toString(n);
    }

    private static String formatDurationMs(long ms) {
        long sec = Math.max(0L, ms / 1000L);
        if (sec >= 60L) {
            return String.format(Locale.US, "%d:%02d", sec / 60L, sec % 60L);
        }
        return sec + "s";
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onDestroy() {
        if (isFinishing()) {
            cancelRequested.set(true);
        }
        super.onDestroy();
        io.shutdown();
    }
}
