package com.shardstow.app;

import android.app.Activity;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.DocumentsContract;
import android.util.Log;
import android.view.inputmethod.EditorInfo;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int REQ_OPEN_TREE = 1001;
    private static final String[] VAULT_FILES = {
            "catalog.redb",
            "vault.nlib",
            "zstd.dict",
            "media.pack",
            "model.bin",
            "vocab_bytes.bin",
            "model_manifest.json"
    };

    static long sVaultHandle = 0;

    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private TextView statusView;
    private EditText searchInput;
    private ListView bookList;
    private final List<JSONObject> currentBooks = new ArrayList<>();
    private ArrayAdapter<String> adapter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setFitsSystemWindows(true);
        int pad = dp(16);
        root.setPadding(pad, pad, pad, pad);

        TextView title = new TextView(this);
        title.setText(getString(R.string.app_name));
        title.setTextSize(24f);
        root.addView(title);

        TextView subtitle = new TextView(this);
        subtitle.setText(getString(R.string.app_subtitle));
        subtitle.setTextSize(13f);
        subtitle.setPadding(0, dp(2), 0, dp(10));
        root.addView(subtitle);

        statusView = new TextView(this);
        statusView.setText(getString(R.string.status_no_vault));
        statusView.setPadding(0, 0, 0, dp(10));
        root.addView(statusView);

        LinearLayout vaultRow = new LinearLayout(this);
        vaultRow.setOrientation(LinearLayout.HORIZONTAL);
        Button demoBtn = new Button(this);
        demoBtn.setText(getString(R.string.btn_load_demo));
        demoBtn.setOnClickListener(v -> loadDemoVault());
        Button importBtn = new Button(this);
        importBtn.setText(getString(R.string.btn_import_vault));
        importBtn.setOnClickListener(v -> pickVaultFolder());
        vaultRow.addView(demoBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        vaultRow.addView(importBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(vaultRow);

        LinearLayout searchRow = new LinearLayout(this);
        searchRow.setOrientation(LinearLayout.HORIZONTAL);
        searchRow.setPadding(0, dp(10), 0, dp(6));
        searchInput = new EditText(this);
        searchInput.setHint(getString(R.string.search_hint));
        searchInput.setSingleLine(true);
        searchInput.setImeOptions(EditorInfo.IME_ACTION_SEARCH);
        searchInput.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_SEARCH) {
                runSearch(searchInput.getText().toString());
                return true;
            }
            return false;
        });
        Button searchBtn = new Button(this);
        searchBtn.setText(getString(R.string.btn_search));
        searchBtn.setOnClickListener(v -> runSearch(searchInput.getText().toString()));
        searchRow.addView(searchInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        searchRow.addView(searchBtn, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        root.addView(searchRow);

        bookList = new ListView(this);
        adapter = new ArrayAdapter<>(this, android.R.layout.simple_list_item_1, new ArrayList<>());
        bookList.setAdapter(adapter);
        bookList.setOnItemClickListener((parent, view, pos, id) -> {
            if (pos >= 0 && pos < currentBooks.size()) {
                JSONObject b = currentBooks.get(pos);
                Intent intent = new Intent(this, BookActivity.class);
                intent.putExtra("book_json", b.toString());
                startActivity(intent);
            }
        });
        root.addView(bookList, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        TextView footer = new TextView(this);
        footer.setText(getString(R.string.footer_note));
        footer.setTextSize(11f);
        footer.setPadding(0, dp(8), 0, 0);
        root.addView(footer);

        setContentView(root);

        // Reopen existing vault folder if already imported/extracted
        File localVault = new File(getFilesDir(), "vault");
        if (new File(localVault, "catalog.redb").isFile()) {
            openVaultDir(localVault);
        }
    }

    private void pickVaultFolder() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivityForResult(intent, REQ_OPEN_TREE);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_OPEN_TREE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            importTreeVault(data.getData());
        }
    }

    private void importTreeVault(Uri treeUri) {
        statusView.setText(getString(R.string.status_importing));
        io.execute(() -> {
            try {
                File destDir = new File(getFilesDir(), "vault");
                if (!destDir.exists()) {
                    destDir.mkdirs();
                }
                String treeDocId = DocumentsContract.getTreeDocumentId(treeUri);
                Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, treeDocId);
                int copied = 0;
                try (Cursor c = getContentResolver().query(
                        childrenUri,
                        new String[]{DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME},
                        null, null, null)) {
                    if (c != null) {
                        while (c.moveToNext()) {
                            String docId = c.getString(0);
                            String name = c.getString(1);
                            if (isVaultFile(name)) {
                                Uri fileUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId);
                                try (InputStream in = getContentResolver().openInputStream(fileUri);
                                     FileOutputStream out = new FileOutputStream(new File(destDir, name))) {
                                    if (in != null) {
                                        copyStream(in, out);
                                        copied++;
                                    }
                                }
                            }
                        }
                    }
                }
                if (copied == 0 || !new File(destDir, "catalog.redb").isFile()) {
                    throw new IOException(getString(R.string.err_vault_files_missing));
                }
                Log.i("shardstow", "Imported " + copied + " vault file(s) from SAF tree");
                runOnUiThread(() -> openVaultDir(destDir));
            } catch (Exception e) {
                runOnUiThread(() -> {
                    String msg = getString(R.string.err_import_failed, e.getMessage());
                    statusView.setText(msg);
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    private void loadDemoVault() {
        statusView.setText(getString(R.string.status_loading_demo));
        io.execute(() -> {
            try {
                String[] assets = getAssets().list("demo_vault");
                if (assets == null || assets.length == 0) {
                    runOnUiThread(() -> statusView.setText(getString(R.string.err_demo_missing)));
                    return;
                }
                File destDir = new File(getFilesDir(), "vault");
                if (!destDir.exists()) {
                    destDir.mkdirs();
                }
                for (String name : assets) {
                    try (InputStream in = getAssets().open("demo_vault/" + name);
                         FileOutputStream out = new FileOutputStream(new File(destDir, name))) {
                        copyStream(in, out);
                    }
                }
                runOnUiThread(() -> openVaultDir(destDir));
            } catch (Exception e) {
                runOnUiThread(() -> {
                    String msg = getString(R.string.err_open_vault, e.getMessage());
                    statusView.setText(msg);
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    private void openVaultDir(File dir) {
        io.execute(() -> {
            long t0 = SystemClock.elapsedRealtime();
            if (sVaultHandle != 0) {
                NativeBridge.nativeClose(sVaultHandle);
                sVaultHandle = 0;
            }
            long handle = NativeBridge.nativeOpenVault(dir.getAbsolutePath());
            if (handle == 0) {
                String err = NativeBridge.nativeLastError();
                Log.e("shardstow", "nativeOpenVault failed: " + err);
                runOnUiThread(() -> {
                    String msg = getString(R.string.err_open_vault, err);
                    statusView.setText(msg);
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                });
                return;
            }
            sVaultHandle = handle;
            String infoStr = NativeBridge.nativeInfoJson(handle);
            long openMs = SystemClock.elapsedRealtime() - t0;
            Log.i("shardstow", "Vault opened in " + openMs + " ms: " + infoStr);
            runOnUiThread(() -> {
                try {
                    JSONObject info = new JSONObject(infoStr);
                    int count = info.optInt("book_count", 0);
                    JSONArray codecsArr = info.optJSONArray("codecs");
                    StringBuilder cs = new StringBuilder();
                    if (codecsArr != null) {
                        for (int i = 0; i < codecsArr.length(); i++) {
                            if (i > 0) cs.append(", ");
                            cs.append(codecsArr.optString(i));
                        }
                    }
                    statusView.setText(getString(R.string.status_vault_loaded, count, cs.toString(), openMs));
                } catch (Exception e) {
                    statusView.setText(infoStr);
                }
                runSearch("");
            });
        });
    }

    private void runSearch(String query) {
        long handle = sVaultHandle;
        if (handle == 0) {
            String msg = getString(R.string.status_no_vault);
            statusView.setText(msg);
            Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
            return;
        }
        Log.i("shardstow", "search: " + query);
        io.execute(() -> {
            long t0 = SystemClock.elapsedRealtime();
            String json = NativeBridge.nativeSearchJson(handle, query == null ? "" : query, 50);
            long searchMs = SystemClock.elapsedRealtime() - t0;
            Log.i("shardstow", "search done in " + searchMs + " ms bytes=" + (json == null ? -1 : json.length()));
            runOnUiThread(() -> {
                currentBooks.clear();
                List<String> rows = new ArrayList<>();
                try {
                    JSONArray arr = new JSONArray(json == null ? "[]" : json);
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject b = arr.getJSONObject(i);
                        currentBooks.add(b);
                        rows.add(b.optString("title") + "\n" + getString(R.string.book_by, b.optString("author")));
                    }
                } catch (Exception ignored) {
                }
                if (query != null && !query.isEmpty()) {
                    statusView.setText(getString(R.string.status_search_timed, currentBooks.size(), searchMs));
                }
                if (rows.isEmpty()) {
                    rows.add(getString(R.string.no_results));
                }
                adapter.clear();
                adapter.addAll(rows);
                adapter.notifyDataSetChanged();
            });
        });
    }

    private boolean isVaultFile(String name) {
        if (name == null) return false;
        for (String v : VAULT_FILES) {
            if (v.equals(name)) return true;
        }
        return false;
    }

    private static void copyStream(InputStream in, FileOutputStream out) throws IOException {
        byte[] buf = new byte[64 * 1024];
        int n;
        while ((n = in.read(buf)) >= 0) {
            out.write(buf, 0, n);
        }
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
