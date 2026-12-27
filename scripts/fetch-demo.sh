#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="auto"
MODEL_DIR=""
OUT_DIR="${REPO_ROOT}/demo_vault"

usage() {
  cat <<'EOF'
Usage: scripts/fetch-demo.sh [options]

Downloads 4 public-domain Project Gutenberg no-images EPUBs locally into
demo_vault/ (gitignored), ingests them into canonical Markdown, packs an .nlib
vault, runs search/export/verify, and prints a compact size/bpb summary.

Options:
  --mode auto|zstd|plm   Packing mode (default: auto)
  --model-dir <dir>      Explicit exported PLM model directory (implies plm if --mode auto)
  --out-dir <dir>        Output directory (default: ./demo_vault)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --model-dir)
      MODEL_DIR="${2:-}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  auto|zstd|plm) ;;
  *)
    echo "error: --mode must be one of: auto, zstd, plm (got '$MODE')" >&2
    exit 2
    ;;
esac

if [[ -n "$MODEL_DIR" ]]; then
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "error: --model-dir does not exist: $MODEL_DIR" >&2
    exit 2
  fi
  MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
EPUB_DIR="${OUT_DIR}/epubs"
INGEST_DIR="${OUT_DIR}/ingest"
VAULT_ZSTD="${OUT_DIR}/vault_zstd"
VAULT_PLM="${OUT_DIR}/vault_plm"
EXPORT_ZSTD="${OUT_DIR}/export_zstd"
EXPORT_PLM="${OUT_DIR}/export_plm"

mkdir -p "$EPUB_DIR" "$INGEST_DIR"

has_plm_assets() {
  local d="$1"
  [[ -f "${d}/model.bin" && -f "${d}/vocab_bytes.bin" && -f "${d}/model_manifest.json" && -f "${d}/tokenizer.json" ]]
}

V6_DEFAULT="${REPO_ROOT}/encoder/artifacts/plm-mixed-v6-41m-cal"
STEM_DEFAULT="${REPO_ROOT}/encoder/artifacts/plm-stem-v1-41m"

if [[ "$MODE" == "auto" ]]; then
  if [[ -n "$MODEL_DIR" ]] || has_plm_assets "$V6_DEFAULT" || has_plm_assets "$STEM_DEFAULT"; then
    MODE="plm"
  else
    MODE="zstd"
  fi
fi

# Verify mode prerequisites early.
USE_DUAL_PLM=0
PRIMARY_MODEL=""
SECONDARY_MODEL=""
if [[ "$MODE" == "plm" ]]; then
  if [[ -n "$MODEL_DIR" ]]; then
    if ! has_plm_assets "$MODEL_DIR"; then
      echo "error: --model-dir missing model.bin/vocab_bytes.bin/model_manifest.json/tokenizer.json: $MODEL_DIR" >&2
      exit 2
    fi
    PRIMARY_MODEL="$MODEL_DIR"
  elif has_plm_assets "$V6_DEFAULT" && has_plm_assets "$STEM_DEFAULT"; then
    USE_DUAL_PLM=1
    PRIMARY_MODEL="$V6_DEFAULT"
    SECONDARY_MODEL="$STEM_DEFAULT"
  elif has_plm_assets "$V6_DEFAULT"; then
    PRIMARY_MODEL="$V6_DEFAULT"
  elif has_plm_assets "$STEM_DEFAULT"; then
    PRIMARY_MODEL="$STEM_DEFAULT"
  else
    echo "error: --mode plm requested, but no exported model found under encoder/artifacts/ and no --model-dir given" >&2
    exit 2
  fi
fi

echo "[demo] mode=${MODE} out_dir=${OUT_DIR}"

# 1. Pick Python interpreters (zstd mode NEVER imports torch/CUDA).
pick_zstd_python() {
  if command -v python3 >/dev/null 2>&1 && python3 -c "import zstandard" >/dev/null 2>&1; then
    echo "python3"
    return 0
  fi
  if [[ -x "${REPO_ROOT}/encoder/.venv/bin/python" ]] && "${REPO_ROOT}/encoder/.venv/bin/python" -c "import zstandard" >/dev/null 2>&1; then
    echo "${REPO_ROOT}/encoder/.venv/bin/python"
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    echo "uv_zstd"
    return 0
  fi
  echo ""
  return 1
}

ZSTD_PY="$(pick_zstd_python || true)"
if [[ -z "$ZSTD_PY" ]]; then
  echo "error: Python 'zstandard' package not found. Install it (e.g. pip install zstandard) or install uv." >&2
  exit 2
fi
run_zstd_py() {
  if [[ "$ZSTD_PY" == "uv_zstd" ]]; then
    uv run --no-project --with zstandard python3 "$@"
  else
    "$ZSTD_PY" "$@"
  fi
}

INGEST_PY="python3"
if ! command -v python3 >/dev/null 2>&1; then
  INGEST_PY="$ZSTD_PY"
fi

PLM_PY=""
PLM_DEVICE="cpu"
if [[ "$MODE" == "plm" ]]; then
  if [[ -x "${REPO_ROOT}/encoder/.venv/bin/python" ]] && "${REPO_ROOT}/encoder/.venv/bin/python" -c "import torch, tokenizers, zstandard" >/dev/null 2>&1; then
    PLM_PY="${REPO_ROOT}/encoder/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import torch, tokenizers, zstandard" >/dev/null 2>&1; then
    PLM_PY="python3"
  else
    echo "error: --mode plm requires Python with torch, tokenizers, and zstandard (e.g. encoder/.venv)" >&2
    exit 2
  fi
  if "$PLM_PY" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    PLM_DEVICE="cuda"
  else
    PLM_DEVICE="cpu"
    echo "[demo] warning: CUDA unavailable, packing PLM on CPU (will be slower)" >&2
  fi
fi

# 2. Download 4 public-domain Project Gutenberg no-images EPUBs with magic-byte + size validation.
USER_AGENT="ShardStowDemo/0.1 (+https://github.com/nandhinianandj/shardstow)"
MIN_EPUB_BYTES=10240

validate_epub() {
  local path="$1"
  [[ -f "$path" ]] || return 1
  local size
  size="$(wc -c < "$path")"
  if (( size < MIN_EPUB_BYTES )); then
    return 1
  fi
  local magic
  magic="$(od -An -tx1 -N4 "$path" | tr -d ' \n')"
  [[ "$magic" == "504b0304" ]]
}

BOOKS=(
  "84|frankenstein.epub|Frankenstein (Mary Shelley)"
  "35|the_time_machine.epub|The Time Machine (H. G. Wells)"
  "201|flatland.epub|Flatland (Edwin A. Abbott)"
  "5001|relativity.epub|Relativity (Albert Einstein)"
)

for entry in "${BOOKS[@]}"; do
  IFS="|" read -r pg_id fname label <<< "$entry"
  dest="${EPUB_DIR}/${fname}"
  url="https://www.gutenberg.org/ebooks/${pg_id}.epub.noimages"
  if validate_epub "$dest"; then
    echo "[fetch] cached ${fname} ($(wc -c < "$dest") B) - ${label}"
    continue
  fi
  echo "[fetch] downloading ${label} <- ${url}"
  tmp="${dest}.part"
  rm -f "$tmp"
  curl -fSL \
    --retry 3 \
    --retry-delay 2 \
    --retry-all-errors \
    --connect-timeout 15 \
    --max-time 120 \
    -A "$USER_AGENT" \
    -o "$tmp" \
    "$url"
  if ! validate_epub "$tmp"; then
    echo "error: downloaded file for ${label} failed ZIP magic (PK\\x03\\x04) or min-size (${MIN_EPUB_BYTES} B) check" >&2
    rm -f "$tmp"
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "[fetch] verified ${fname} ($(wc -c < "$dest") B)"
done

# 3. Ensure Rust binaries exist (and include codec-ilogs when running plm mode).
USB_BIN="${REPO_ROOT}/target/release/shardstow-usb"
SERVER_BIN="${REPO_ROOT}/target/release/shardstow-server"

need_usb_build=0
if [[ ! -x "$USB_BIN" ]]; then
  need_usb_build=1
fi

if (( need_usb_build )); then
  if [[ "$MODE" == "plm" ]]; then
    echo "[build] compiling shardstow-usb (release, zstd-dict + codec-ilogs)..."
    cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p shardstow-usb \
      --no-default-features --features "zstd-dict,codec-ilogs"
  else
    echo "[build] compiling shardstow-usb (release, CPU-only zstd-dict)..."
    cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p shardstow-usb \
      --no-default-features --features "zstd-dict"
  fi
fi

if [[ ! -x "$SERVER_BIN" ]]; then
  echo "[build] compiling shardstow-server (release)..."
  cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p shardstow-server
fi

# 4. Ingest the 4 EPUBs into canonical Markdown (stdlib-only Python).
echo "[ingest] normalizing EPUBs -> ${INGEST_DIR}/chapters.jsonl"
"$INGEST_PY" "${REPO_ROOT}/encoder/ingest_diet.py" --input "$EPUB_DIR" --out-dir "$INGEST_DIR"

# 5. Always build the zstd-dict baseline vault (used standalone in zstd mode and for comparison in plm mode).
echo "[pack] building zstd-dict baseline vault -> ${VAULT_ZSTD}"
rm -rf "$VAULT_ZSTD"
run_zstd_py "${REPO_ROOT}/encoder/pack_vault.py" \
  --chapters "${INGEST_DIR}/chapters.jsonl" \
  --out-dir "$VAULT_ZSTD" \
  --codec zstd-dict
"$SERVER_BIN" --ingest-seed "${VAULT_ZSTD}/catalog_seed.json" --root "$VAULT_ZSTD"

epub_content_sha256() {
  local exp_dir="$1"
  "$INGEST_PY" - "$exp_dir" <<'PY'
import hashlib, sys, zipfile
from pathlib import Path
epubs = sorted(Path(sys.argv[1]).glob("*.epub"))
if not epubs:
    raise SystemExit("no exported .epub found")
with zipfile.ZipFile(epubs[0]) as z:
    h = hashlib.sha256()
    for name in sorted(z.namelist()):
        h.update(name.encode("utf-8") + b"\0" + z.read(name))
    print(f"{epubs[0].name}|{h.hexdigest()}")
PY
}

find_book_id() {
  local vault="$1"
  local query="$2"
  local line
  line="$("$USB_BIN" --root "$vault" search "$query" --limit 1)"
  if [[ -z "$line" ]]; then
    echo "error: search '$query' returned no results in $vault" >&2
    exit 1
  fi
  echo "$line" | cut -f1
}

REL_ZSTD_ID="$(find_book_id "$VAULT_ZSTD" "relativity")"
FRAN_ZSTD_ID="$(find_book_id "$VAULT_ZSTD" "shelley")"

echo "[search] zstd vault ('relativity'):"
"$USB_BIN" --root "$VAULT_ZSTD" search "relativity" --limit 5
echo "[search] zstd vault ('shelley'):"
"$USB_BIN" --root "$VAULT_ZSTD" search "shelley" --limit 5

echo "[verify] zstd vault:"
"$USB_BIN" --root "$VAULT_ZSTD" verify

rm -rf "$EXPORT_ZSTD"
mkdir -p "$EXPORT_ZSTD"
echo "[export] zstd vault: Relativity (.epub) + Frankenstein (.md)"
"$USB_BIN" --root "$VAULT_ZSTD" export "$REL_ZSTD_ID" --fmt epub -o "$EXPORT_ZSTD"
"$USB_BIN" --root "$VAULT_ZSTD" export "$FRAN_ZSTD_ID" --fmt md -o "$EXPORT_ZSTD"
ZSTD_SHA_INFO="$(epub_content_sha256 "$EXPORT_ZSTD")"
ZSTD_EPUB_NAME="${ZSTD_SHA_INFO%%|*}"
ZSTD_EPUB_SHA="${ZSTD_SHA_INFO##*|}"

if [[ "$MODE" == "zstd" ]]; then
  "$INGEST_PY" - "$VAULT_ZSTD" "$ZSTD_EPUB_NAME" "$ZSTD_EPUB_SHA" <<'PY'
import json, sys
from pathlib import Path
vault = Path(sys.argv[1])
seed = json.loads((vault / "catalog_seed.json").read_text("utf-8"))
raw_b = sum(c["raw_len"] for c in seed["chapters"])
frm_b = sum(c["frame_len"] for c in seed["chapters"])
dict_b = (vault / "zstd.dict").stat().st_size if (vault / "zstd.dict").exists() else 0
print("\n=== DEMO SUMMARY (zstd-dict) ===")
print(f"books={len(seed['books'])} chapters={len(seed['chapters'])} raw={raw_b:,} B")
print(f"zstd-dict frames={frm_b:,} B ({8.0*frm_b/raw_b:.4f} bpb) | dict={dict_b:,} B | total={frm_b+dict_b:,} B ({8.0*(frm_b+dict_b)/raw_b:.4f} bpb)")
print(f"exported_epub={sys.argv[2]} content_sha256={sys.argv[3]}")
PY
  exit 0
fi

# 6. PLM mode: ensure shardstow-usb includes codec-ilogs, then pack single-model or dual-model
# (fiction -> v6, Relativity -> stem) with shared zstd.dict fallback.
if ! "$USB_BIN" --root "$VAULT_ZSTD" info | grep -q "ilogs-qwen3"; then
  echo "[build] rebuilding shardstow-usb (release, zstd-dict + codec-ilogs)..."
  cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p shardstow-usb \
    --no-default-features --features "zstd-dict,codec-ilogs"
fi

rm -rf "$VAULT_PLM" "$EXPORT_PLM"
mkdir -p "$VAULT_PLM" "$EXPORT_PLM"

echo "[pack] building PLM vault (device=${PLM_DEVICE}, dual=${USE_DUAL_PLM}) -> ${VAULT_PLM}"
"$PLM_PY" - "$INGEST_DIR/chapters.jsonl" "$VAULT_ZSTD" "$VAULT_PLM" "$PRIMARY_MODEL" "$SECONDARY_MODEL" "$USE_DUAL_PLM" "$PLM_DEVICE" "$REPO_ROOT" <<'PY'
import json, shutil, struct, subprocess, sys, zlib
from pathlib import Path

chapters_path = Path(sys.argv[1])
vault_zstd = Path(sys.argv[2])
vault_plm = Path(sys.argv[3])
primary_model = Path(sys.argv[4])
secondary_model = Path(sys.argv[5]) if sys.argv[5] else None
use_dual = sys.argv[6] == "1"
device = sys.argv[7]
repo_root = Path(sys.argv[8])

rows = [json.loads(l) for l in chapters_path.read_text("utf-8").splitlines() if l.strip()]
zseed = json.loads((vault_zstd / "catalog_seed.json").read_text("utf-8"))
zdata = (vault_zstd / "vault.nlib").read_bytes()
zframes = {}
for ch in zseed["chapters"]:
    key = (int(ch["book_id"]), int(ch["chapter_index"]))
    off, flen = int(ch["vault_offset"]), int(ch["frame_len"])
    zframes[key] = zdata[off:off + flen]

def run_subpack(sub_rows: list[dict], model_dir: Path, sub_dir: Path) -> tuple[dict, bytes]:
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_jsonl = sub_dir / "chapters.jsonl"
    sub_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sub_rows), encoding="utf-8")
    cmd = [
        sys.executable, str(repo_root / "encoder/pack_vault.py"),
        "--chapters", str(sub_jsonl),
        "--out-dir", str(sub_dir),
        "--codec", "ilogs-qwen3",
        "--model-dir", str(model_dir),
        "--device", device,
        "--batch-chunks", "8",
    ]
    subprocess.run(cmd, cwd=str(repo_root), check=True)
    sseed = json.loads((sub_dir / "catalog_seed.json").read_text("utf-8"))
    sdata = (sub_dir / "vault.nlib").read_bytes()
    out = {}
    for ch in sseed["chapters"]:
        key = (int(ch["book_id"]), int(ch["chapter_index"]))
        off, flen = int(ch["vault_offset"]), int(ch["frame_len"])
        out[key] = sdata[off:off + flen]
    return sseed, out

tmp_root = vault_plm / "_subpacks"
if use_dual and secondary_model is not None:
    fic_rows = [r for r in rows if "relativity" not in r["book_title"].lower()]
    stem_rows = [r for r in rows if "relativity" in r["book_title"].lower()]
    assert fic_rows and stem_rows, "expected both fiction and Relativity chapters"
    fic_seed, fic_frames = run_subpack(fic_rows, primary_model, tmp_root / "v6")
    stem_seed, stem_frames = run_subpack(stem_rows, secondary_model, tmp_root / "stem")
    plm_frames = {}
    route_tag = {}
    for k, fr in fic_frames.items():
        plm_frames[k] = fr
        route_tag[k] = primary_model.name
    for k, fr in stem_frames.items():
        plm_frames[k] = fr
        route_tag[k] = secondary_model.name
    for fn in ("model.bin", "vocab_bytes.bin", "model_manifest.json"):
        shutil.copy2(primary_model / fn, vault_plm / fn)
    sub_model_dir = vault_plm / "models" / secondary_model.name
    sub_model_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("model.bin", "vocab_bytes.bin", "model_manifest.json"):
        shutil.copy2(secondary_model / fn, sub_model_dir / fn)
    primary_mid = int(fic_seed["manifest_id"])
else:
    pseed, pframes = run_subpack(rows, primary_model, tmp_root / "primary")
    plm_frames = pframes
    route_tag = {k: primary_model.name for k in pframes}
    for fn in ("model.bin", "vocab_bytes.bin", "model_manifest.json"):
        shutil.copy2(primary_model / fn, vault_plm / fn)
    primary_mid = int(pseed["manifest_id"])

if (vault_zstd / "zstd.dict").exists():
    shutil.copy2(vault_zstd / "zstd.dict", vault_plm / "zstd.dict")

# Build hybrid vault.nlib choosing min(PLM frame, shared zstd-dict frame) per chapter.
offset = 0
chapters_out = []
picked_counts = {}
per_book = {}
with (vault_plm / "vault.nlib").open("wb") as vf:
    for r in rows:
        bid, cidx = int(r["book_id"]), int(r["chapter_index"])
        key = (bid, cidx)
        pfr = plm_frames[key]
        zfr = zframes[key]
        if len(pfr) <= len(zfr):
            chosen = pfr
            label = route_tag[key]
        else:
            chosen = zfr
            label = "zstd-dict"
        picked_counts[label] = picked_counts.get(label, 0) + 1
        vf.write(chosen)
        raw_len = int(r["raw_len"])
        chapters_out.append({
            "book_id": bid,
            "chapter_index": cidx,
            "title": r["chapter_title"],
            "vault_offset": offset,
            "frame_len": len(chosen),
            "raw_len": raw_len,
            "media_refs": [],
        })
        acc = per_book.setdefault(bid, {"title": r["book_title"], "raw": 0, "zstd": 0, "plm": 0, "model": route_tag[key]})
        acc["raw"] += raw_len
        acc["zstd"] += len(zfr)
        acc["plm"] += len(chosen)
        offset += len(chosen)

seed = {
    "codec": "multi-model" if use_dual else "hybrid",
    "codec_id": 3,
    "manifest_id": primary_mid,
    "books": zseed["books"],
    "chapters": chapters_out,
}
(vault_plm / "catalog_seed.json").write_text(json.dumps(seed, indent=2) + "\n", encoding="utf-8")
(vault_plm / "demo_stats.json").write_text(
    json.dumps({"picked_counts": picked_counts, "per_book": per_book, "use_dual": use_dual}, indent=2) + "\n",
    encoding="utf-8",
)
shutil.rmtree(tmp_root)
PY

"$SERVER_BIN" --ingest-seed "${VAULT_PLM}/catalog_seed.json" --root "$VAULT_PLM"

REL_PLM_ID="$(find_book_id "$VAULT_PLM" "relativity")"
FRAN_PLM_ID="$(find_book_id "$VAULT_PLM" "shelley")"

echo "[verify] PLM vault:"
"$USB_BIN" --root "$VAULT_PLM" verify

echo "[export] PLM vault: Relativity (.epub) + Frankenstein (.md)"
"$USB_BIN" --root "$VAULT_PLM" export "$REL_PLM_ID" --fmt epub -o "$EXPORT_PLM"
"$USB_BIN" --root "$VAULT_PLM" export "$FRAN_PLM_ID" --fmt md -o "$EXPORT_PLM"
PLM_SHA_INFO="$(epub_content_sha256 "$EXPORT_PLM")"
PLM_EPUB_NAME="${PLM_SHA_INFO%%|*}"
PLM_EPUB_SHA="${PLM_SHA_INFO##*|}"

"$INGEST_PY" - "$VAULT_ZSTD" "$VAULT_PLM" "$ZSTD_EPUB_NAME" "$ZSTD_EPUB_SHA" "$PLM_EPUB_NAME" "$PLM_EPUB_SHA" <<'PY'
import json, sys
from pathlib import Path

vz, vp = Path(sys.argv[1]), Path(sys.argv[2])
z_name, z_sha, p_name, p_sha = sys.argv[3:7]
stats = json.loads((vp / "demo_stats.json").read_text("utf-8"))
per_book = stats["per_book"]
tot_raw = sum(v["raw"] for v in per_book.values())
tot_zstd = sum(v["zstd"] for v in per_book.values())
tot_plm = sum(v["plm"] for v in per_book.values())

print("\n=== DEMO SUMMARY (raw vs zstd-dict vs neural PLM) ===")
print(f"{'Book':46s} {'Model':22s} {'Raw B':>9s} {'zstd bpb':>9s} {'PLM bpb':>9s}")
for bid in sorted(per_book, key=int):
    b = per_book[bid]
    title = b["title"][:44]
    print(f"{title:46s} {b['model']:22s} {b['raw']:9,d} {8.0*b['zstd']/b['raw']:9.4f} {8.0*b['plm']/b['raw']:9.4f}")
print(f"{'TOTAL (frames only)':46s} {'hybrid':22s} {tot_raw:9,d} {8.0*tot_zstd/tot_raw:9.4f} {8.0*tot_plm/tot_raw:9.4f}")
print(f"frame_split: {stats['picked_counts']}")
print(f"savings_vs_zstd_frames: {(1.0 - tot_plm / tot_zstd) * 100.0:.1f}% ({tot_zstd:,} B -> {tot_plm:,} B)")
print(f"zstd exported_epub={z_name} content_sha256={z_sha}")
print(f"plm  exported_epub={p_name} content_sha256={p_sha}")
print(f"epub_sha256_parity: {'MATCH (bit-exact)' if z_sha == p_sha else 'MISMATCH!'}")
if z_sha != p_sha:
    raise SystemExit(1)
PY
