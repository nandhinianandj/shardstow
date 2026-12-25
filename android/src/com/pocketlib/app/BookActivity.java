package com.pocketlib.app;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class BookActivity extends Activity {
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private long bookId;
    private String bookTitle;
    private TextView statusView;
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
        Button epubBtn = new Button(this);
        epubBtn.setText(getString(R.string.btn_open_epub));
        epubBtn.setOnClickListener(v -> exportAndOpen("epub", "application/epub+zip"));
        Button mdBtn = new Button(this);
        mdBtn.setText(getString(R.string.btn_open_md));
        mdBtn.setOnClickListener(v -> exportAndOpen("md", "text/markdown"));
        btnRow.addView(epubBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        btnRow.addView(mdBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(btnRow);

        statusView = new TextView(this);
        statusView.setPadding(0, dp(6), 0, dp(6));
        root.addView(statusView);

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

    private void exportAndOpen(String fmt, String mimeType) {
        long handle = MainActivity.sVaultHandle;
        if (handle == 0) return;
        statusView.setText(getString(R.string.status_exporting));
        io.execute(() -> {
            long t0 = SystemClock.elapsedRealtime();
            File outDir = new File(getCacheDir(), "exports");
            if (!outDir.exists()) outDir.mkdirs();
            String path = NativeBridge.nativeExportBook(handle, bookId, fmt, outDir.getAbsolutePath());
            long exportMs = SystemClock.elapsedRealtime() - t0;
            if (path == null) {
                String err = NativeBridge.nativeLastError();
                Log.e("pocketlib", "export failed in " + exportMs + " ms: " + err);
                runOnUiThread(() -> {
                    String msg = getString(R.string.err_export_failed, err);
                    statusView.setText(msg);
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                });
                return;
            }
            File exported = new File(path);
            long kb = Math.max(1, exported.length() / 1024);
            Log.i("pocketlib", "Exported book=" + bookId + " fmt=" + fmt + " size=" + exported.length() + "B in " + exportMs + " ms");
            Uri uri = ExportProvider.uriForFile(exported);
            runOnUiThread(() -> {
                statusView.setText(getString(R.string.status_exported_timed, exported.getName(), kb, exportMs));
                Intent viewIntent = new Intent(Intent.ACTION_VIEW);
                viewIntent.setDataAndType(uri, mimeType);
                viewIntent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                try {
                    startActivity(Intent.createChooser(viewIntent, getString(R.string.chooser_open_book)));
                } catch (ActivityNotFoundException e) {
                    Toast.makeText(this, getString(R.string.err_no_reader, exported.getName()), Toast.LENGTH_LONG).show();
                }
            });
        });
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        io.shutdown();
    }
}
