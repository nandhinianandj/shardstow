package com.shardstow.app;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.ParcelFileDescriptor;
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
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int REQ_OPEN_TREE = 1001;
    private static final String PREFS_NAME = "shardstow_prefs";
    private static final String KEY_SAF_TREE_URI = "saf_tree_uri";
    private static final String[] VAULT_FILES = {
            "catalog.redb",
            "vault.nlib",
            "zstd.dict",
            "media.pack",
            "model.bin",
            "vocab_bytes.bin",
            "model_manifest.json",
            "cl100k_base.vocab",
            "cl100k_base.table"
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

        // Reopen persisted SAF USB folder zero-copy, else fall back to extracted bundled demo.
        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        String savedUri = prefs.getString(KEY_SAF_TREE_URI, null);
        if (savedUri != null) {
            openTreeVaultZeroCopy(Uri.parse(savedUri));
        } else {
            File localVault = new File(getFilesDir(), "vault");
            if (new File(localVault, "catalog.redb").isFile()) {
                openVaultDir(localVault);
            }
        }
    }

    private void pickVaultFolder() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        startActivityForResult(intent, REQ_OPEN_TREE);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_OPEN_TREE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri treeUri = data.getData();
            try {
                getContentResolver().takePersistableUriPermission(
                        treeUri,
                        Intent.FLAG_GRANT_READ_URI_PERMISSION
                );
                getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                        .edit()
                        .putString(KEY_SAF_TREE_URI, treeUri.toString())
                        .apply();
            } catch (SecurityException ignored) {
                // Provider may grant transient session access only; proceed without persisting.
            }
            openTreeVaultZeroCopy(treeUri);
        }
    }

    private void openTreeVaultZeroCopy(Uri treeUri) {
        statusView.setText(getString(R.string.status_opening_saf));
        io.execute(() -> {
            long t0 = SystemClock.elapsedRealtime();
            Map<String, Integer> fds = new HashMap<>();
            List<Integer> extraPlmFds = new ArrayList<>();
            boolean handedToNative = false;
            try {
                String treeDocId = DocumentsContract.getTreeDocumentId(treeUri);
                Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, treeDocId);
                String modelsDocId = null;
                try (Cursor c = getContentResolver().query(
                        childrenUri,
                        new String[]{
                                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                                DocumentsContract.Document.COLUMN_MIME_TYPE
                        },
                        null, null, null)) {
                    if (c != null) {
                        while (c.moveToNext()) {
                            String docId = c.getString(0);
                            String name = c.getString(1);
                            String mime = c.getString(2);
                            if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime) && "models".equals(name)) {
                                modelsDocId = docId;
                            } else if (isVaultFile(name) && !fds.containsKey(name)) {
                                Uri fileUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId);
                                ParcelFileDescriptor pfd = getContentResolver().openFileDescriptor(fileUri, "r");
                                if (pfd != null) {
                                    fds.put(name, pfd.detachFd());
                                }
                            }
                        }
                    }
                }
                if (modelsDocId != null) {
                    collectExtraModelFds(treeUri, modelsDocId, extraPlmFds);
                }
                if (!fds.containsKey("catalog.redb") || !fds.containsKey("vault.nlib")) {
                    throw new IOException(getString(R.string.err_vault_files_missing));
                }
                if (sVaultHandle != 0) {
                    NativeBridge.nativeClose(sVaultHandle);
                    sVaultHandle = 0;
                }
                int extraModelCount = extraPlmFds.size() / 3;
                handedToNative = true;
                long handle;
                if (extraModelCount == 0) {
                    handle = NativeBridge.nativeOpenVaultFds(
                            takeFd(fds, "catalog.redb"),
                            takeFd(fds, "vault.nlib"),
                            takeFd(fds, "zstd.dict"),
                            takeFd(fds, "media.pack"),
                            takeFd(fds, "model.bin"),
                            takeFd(fds, "vocab_bytes.bin"),
                            takeFd(fds, "model_manifest.json"),
                            takeFd(fds, "cl100k_base.vocab"),
                            takeFd(fds, "cl100k_base.table")
                    );
                } else {
                    int[] extraArr = new int[extraPlmFds.size()];
                    for (int i = 0; i < extraPlmFds.size(); i++) {
                        extraArr[i] = extraPlmFds.get(i);
                    }
                    extraPlmFds.clear();
                    handle = NativeBridge.nativeOpenVaultFdsMulti(
                            takeFd(fds, "catalog.redb"),
                            takeFd(fds, "vault.nlib"),
                            takeFd(fds, "zstd.dict"),
                            takeFd(fds, "media.pack"),
                            takeFd(fds, "model.bin"),
                            takeFd(fds, "vocab_bytes.bin"),
                            takeFd(fds, "model_manifest.json"),
                            extraArr,
                            takeFd(fds, "cl100k_base.vocab"),
                            takeFd(fds, "cl100k_base.table")
                    );
                }
                if (handle == 0) {
                    throw new IOException(NativeBridge.nativeLastError());
                }
                sVaultHandle = handle;
                String infoStr = NativeBridge.nativeInfoJson(handle);
                long openMs = SystemClock.elapsedRealtime() - t0;
                Log.i("shardstow", "Opened SAF vault zero-copy via detached fds (extraModels=" + extraModelCount + ") in " + openMs + " ms: " + infoStr);
                showLoadedVault(infoStr, openMs);
            } catch (Exception e) {
                if (!handedToNative) {
                    closeAllFds(fds);
                    closeFdList(extraPlmFds);
                }
                runOnUiThread(() -> {
                    String msg = getString(R.string.err_import_failed, e.getMessage());
                    statusView.setText(msg);
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    private void collectExtraModelFds(Uri treeUri, String modelsDocId, List<Integer> extraPlmFds) {
        List<String[]> subdirs = new ArrayList<>();
        Uri modelsChildren = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, modelsDocId);
        try (Cursor c = getContentResolver().query(
                modelsChildren,
                new String[]{
                        DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                        DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                        DocumentsContract.Document.COLUMN_MIME_TYPE
                },
                null, null, null)) {
            if (c != null) {
                while (c.moveToNext()) {
                    String docId = c.getString(0);
                    String name = c.getString(1);
                    String mime = c.getString(2);
                    if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime) && name != null) {
                        subdirs.add(new String[]{name, docId});
                    }
                }
            }
        } catch (Exception e) {
            Log.w("shardstow", "Unable to list models/ directory: " + e.getMessage());
            return;
        }
        Collections.sort(subdirs, Comparator.comparing(a -> a[0]));
        for (String[] entry : subdirs) {
            String subName = entry[0];
            String subDocId = entry[1];
            Map<String, String> assetDocIds = new HashMap<>();
            Uri subChildren = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, subDocId);
            try (Cursor sc = getContentResolver().query(
                    subChildren,
                    new String[]{
                            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                            DocumentsContract.Document.COLUMN_DISPLAY_NAME
                    },
                    null, null, null)) {
                if (sc != null) {
                    while (sc.moveToNext()) {
                        String docId = sc.getString(0);
                        String name = sc.getString(1);
                        if ("model.bin".equals(name) || "vocab_bytes.bin".equals(name) || "model_manifest.json".equals(name)) {
                            assetDocIds.putIfAbsent(name, docId);
                        }
                    }
                }
            } catch (Exception e) {
                Log.w("shardstow", "Skipping unreadable models/" + subName + ": " + e.getMessage());
                continue;
            }
            String mDoc = assetDocIds.get("model.bin");
            String vDoc = assetDocIds.get("vocab_bytes.bin");
            String manDoc = assetDocIds.get("model_manifest.json");
            if (mDoc == null || vDoc == null || manDoc == null) {
                continue;
            }
            int[] triple = {-1, -1, -1};
            String[] docIds = {mDoc, vDoc, manDoc};
            try {
                for (int i = 0; i < 3; i++) {
                    Uri fileUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docIds[i]);
                    ParcelFileDescriptor pfd = getContentResolver().openFileDescriptor(fileUri, "r");
                    if (pfd == null) {
                        throw new IOException("null ParcelFileDescriptor for models/" + subName);
                    }
                    triple[i] = pfd.detachFd();
                }
                extraPlmFds.add(triple[0]);
                extraPlmFds.add(triple[1]);
                extraPlmFds.add(triple[2]);
                Log.i("shardstow", "Attached SAF model dir models/" + subName);
            } catch (Exception e) {
                for (int fd : triple) {
                    closeFdQuietly(fd);
                }
                Log.w("shardstow", "Skipping models/" + subName + " (open failed): " + e.getMessage());
            }
        }
    }

    private static void closeFdQuietly(int fd) {
        if (fd >= 0) {
            try {
                ParcelFileDescriptor.adoptFd(fd).close();
            } catch (IOException ignored) {
            }
        }
    }

    private static void closeFdList(List<Integer> fds) {
        for (Integer fd : fds) {
            if (fd != null) {
                closeFdQuietly(fd);
            }
        }
        fds.clear();
    }

    private static int takeFd(Map<String, Integer> fds, String name) {
        Integer v = fds.remove(name);
        return v == null ? -1 : v;
    }

    private static void closeAllFds(Map<String, Integer> fds) {
        for (Integer fd : fds.values()) {
            if (fd != null && fd >= 0) {
                try {
                    ParcelFileDescriptor.adoptFd(fd).close();
                } catch (IOException ignored) {
                }
            }
        }
        fds.clear();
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
            showLoadedVault(infoStr, openMs);
        });
    }

    private void showLoadedVault(String infoStr, long openMs) {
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
