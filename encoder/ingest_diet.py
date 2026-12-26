#!/usr/bin/env python3
"""Offline ingest diet pipeline: EPUB/PDF/TXT/MD -> Canonical Markdown, MinHash dedup, chapter split.

Optional VLM OCR hook (`--ocr-backend`) is reserved strictly for image-only scanned PDFs in Gate 3.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote
import xml.etree.ElementTree as ET

from metadata import (
    BookMetadata,
    merge_metadata,
    parse_epub_metadata_bytes,
    parse_mobi_metadata_bytes,
    parse_opf_bytes,
    parse_pdf_metadata,
)

TARGET_CHAPTER_BYTES = 20_480  # ~4K-5K tokens of English prose (4K-8K token contract)


def _normalize_md(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove unpaired UTF-16 surrogates (common in pypdf math-font extraction)
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    # Collapse trailing whitespace per line and excessive blank lines
    lines = [ln.rstrip() for ln in text.split("\n")]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _strip_pg_boilerplate(text: str) -> str:
    start_re = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
    end_re = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
    m = start_re.search(text)
    if m:
        text = text[m.end():]
    m = end_re.search(text)
    if m:
        text = text[:m.start()]
    return text


class _EpubXhtmlToMd(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.buf: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "head"}:
            self._skip += 1
            return
        if self._skip:
            return
        mapping = {
            "h1": "\n\n# ",
            "h2": "\n\n## ",
            "h3": "\n\n### ",
            "p": "\n\n",
            "br": "\n",
            "li": "\n- ",
            "blockquote": "\n> ",
        }
        if t in mapping:
            self.buf.append(mapping[t])

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "head"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.buf.append(html.unescape(data))

    def md(self) -> str:
        return _normalize_md("".join(self.buf))


def _palmdoc_decompress(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        c = data[i]
        i += 1
        if 1 <= c <= 8:
            out.extend(data[i:i + c])
            i += c
        elif c <= 0x7F:
            out.append(c)
        elif c >= 0xC0:
            out.append(0x20)
            out.append(c ^ 0x80)
        else:
            if i >= n:
                break
            pair = ((c << 8) | data[i]) & 0x3FFF
            i += 1
            dist = pair >> 3
            length = (pair & 0x07) + 3
            if dist == 0 or dist > len(out):
                continue
            for _ in range(length):
                out.append(out[-dist])
    return bytes(out)


def extract_mobi_bytes_to_md(data: bytes) -> tuple[str, str]:
    """Extract DRM-free PalmDOC/MOBI bytes into `(canonical_markdown, status)`.

    Skips any encrypted record (`encryption != 0`) or unsupported compression cleanly.
    """
    import struct
    if len(data) < 96:
        return "", "too_short"
    num_rec = struct.unpack(">H", data[76:78])[0]
    if num_rec < 2 or 78 + num_rec * 8 > len(data):
        return "", "bad_records"
    offsets = [struct.unpack(">I", data[78 + i * 8:82 + i * 8])[0] for i in range(num_rec)]
    rec0_start = offsets[0]
    rec0_end = offsets[1]
    if rec0_end <= rec0_start + 16 or rec0_end > len(data):
        return "", "bad_rec0"
    comp, _, _text_len, rec_cnt, _rec_sz, enc = struct.unpack(">HHIHHH", data[rec0_start:rec0_start + 14])
    if enc != 0:
        return "", "encrypted_skipped"
    if comp not in (1, 2):
        return "", f"unsupported_comp_{comp}"
    # Check trailing bytes flags (EXHT / multibyte overlap) if MOBI header exists
    extra_flags = 0
    if rec0_end - rec0_start >= 244 and data[rec0_start + 16:rec0_start + 20] == b"MOBI":
        extra_flags = struct.unpack(">H", data[rec0_start + 242:rec0_start + 244])[0]
    encoding = "cp1252"
    if rec0_end - rec0_start >= 32 and data[rec0_start + 16:rec0_start + 20] == b"MOBI":
        cp = struct.unpack(">I", data[rec0_start + 28:rec0_start + 32])[0]
        if cp == 65001:
            encoding = "utf-8"

    def strip_trailing(rec: bytes) -> bytes:
        flags = extra_flags >> 1
        while flags:
            if flags & 1:
                # Backwards-encoded variable length integer
                num = 0
                for j in range(min(4, len(rec))):
                    b = rec[-(j + 1)]
                    num |= (b & 0x7F) << (7 * j)
                    if b & 0x80:
                        break
                if 0 < num <= len(rec):
                    rec = rec[:-num]
            flags >>= 1
        if extra_flags & 1 and rec:
            n_mb = (rec[-1] & 0x03) + 1
            if n_mb <= len(rec):
                rec = rec[:-n_mb]
        return rec

    last_idx = min(num_rec - 1, rec_cnt)
    chunks: list[bytes] = []
    for idx in range(1, last_idx + 1):
        start = offsets[idx]
        end = offsets[idx + 1] if idx + 1 < num_rec else len(data)
        if end <= start or end > len(data):
            continue
        rec = strip_trailing(data[start:end])
        chunks.append(rec if comp == 1 else _palmdoc_decompress(rec))
    raw_html = b"".join(chunks).decode(encoding, errors="replace")
    parser = _EpubXhtmlToMd()
    parser.feed(raw_html)
    return parser.md(), "ok"


def _local_xml_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    if ":" in tag:
        return tag.rsplit(":", 1)[1].lower()
    return tag.lower()


def _resolve_epub_spine_paths(zf: zipfile.ZipFile) -> list[str]:
    """Return EPUB content archive member paths in true OPF `<spine>` reading order."""
    names = zf.namelist()
    name_set = set(names)
    lower_map = {n.lower(): n for n in names}

    opf_path = ""
    if "META-INF/container.xml" in name_set:
        try:
            croot = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in croot.iter():
                if _local_xml_tag(elem.tag) == "rootfile":
                    fp = elem.attrib.get("full-path", "").strip()
                    if fp:
                        opf_path = unquote(fp).replace("\\", "/").lstrip("/")
                        break
        except ET.ParseError:
            opf_path = ""

    if not opf_path or (opf_path not in name_set and opf_path.lower() not in lower_map):
        opf_path = next((n for n in sorted(names) if n.lower().endswith(".opf")), "")

    if opf_path:
        actual_opf = opf_path if opf_path in name_set else lower_map.get(opf_path.lower(), "")
        if actual_opf:
            try:
                root = ET.fromstring(zf.read(actual_opf))
                opf_dir = posixpath.dirname(actual_opf)
                manifest: dict[str, tuple[str, str]] = {}
                spine_ids: list[str] = []
                for elem in root.iter():
                    tag = _local_xml_tag(elem.tag)
                    if tag == "item":
                        iid = elem.attrib.get("id", "").strip()
                        href = elem.attrib.get("href", "").strip()
                        mtype = elem.attrib.get("media-type", "").lower()
                        if iid and href:
                            clean_href = unquote(href.split("#", 1)[0]).replace("\\", "/")
                            joined = posixpath.normpath(posixpath.join(opf_dir, clean_href)).lstrip("/")
                            manifest[iid] = (joined, mtype)
                    elif tag == "itemref":
                        idref = elem.attrib.get("idref", "").strip()
                        if idref:
                            spine_ids.append(idref)
                ordered: list[str] = []
                seen: set[str] = set()
                for idref in spine_ids:
                    item = manifest.get(idref)
                    if not item:
                        continue
                    cand, mtype = item
                    member = cand if cand in name_set else lower_map.get(cand.lower())
                    if not member or member in seen:
                        continue
                    if (
                        member.lower().endswith((".xhtml", ".html", ".htm"))
                        or "xhtml" in mtype
                        or "html" in mtype
                    ):
                        ordered.append(member)
                        seen.add(member)
                if ordered:
                    return ordered
            except ET.ParseError:
                pass

    return sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))


def extract_epub_bytes_to_md(data: bytes) -> str:
    """Extract EPUB bytes into canonical Markdown strictly following OPF `<spine>` order."""
    import io
    parts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        for name in _resolve_epub_spine_paths(zf):
            p = _EpubXhtmlToMd()
            p.feed(zf.read(name).decode("utf-8", errors="replace"))
            md = p.md()
            if md:
                parts.append(md)
    return _normalize_md("\n\n".join(parts))


def _read_source(path: Path, ocr_backend: str) -> tuple[str, bool]:
    ext = path.suffix.lower()
    if ext in {".md", ".txt"}:
        raw = path.read_text("utf-8", errors="replace")
        return _normalize_md(_strip_pg_boilerplate(raw)), False
    if ext == ".epub":
        return extract_epub_bytes_to_md(path.read_bytes()), False
    if ext == ".mobi":
        md, status = extract_mobi_bytes_to_md(path.read_bytes())
        if status != "ok":
            return "", False
        return md, False
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            t = (page.extract_text() or "").strip()
            if t:
                pages.append(t)
        joined = _normalize_md("\n\n".join(pages))
        # Heuristic: image-only scanned PDF -> flag for offline VLM OCR hook
        needs_ocr = len(reader.pages) > 0 and (len(joined) / len(reader.pages)) < 40
        if needs_ocr and ocr_backend != "none":
            raise NotImplementedError(
                f"Scanned PDF OCR backend '{ocr_backend}' (Qwen3-VL-4B / Granite Vision 4.1) runs offline in Gate 3"
            )
        return joined, needs_ocr
    raise ValueError(f"Unsupported input format: {path}")


def _minhash_signature(text: str, k: int = 5, num_hashes: int = 16) -> tuple[int, ...]:
    """Lightweight deterministic word-shingle MinHash signature for near-duplicate chapter pruning."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        shingles = {" ".join(words)} if words else {""}
    else:
        shingles = {" ".join(words[i:i + k]) for i in range(0, min(len(words) - k + 1, 2000))}
    sig: list[int] = []
    for seed in range(num_hashes):
        best = (1 << 64) - 1
        sb = f"{seed}:".encode()
        for sh in shingles:
            val = int.from_bytes(hashlib.blake2b(sb + sh.encode(), digest_size=8).digest(), "little")
            if val < best:
                best = val
        sig.append(best)
    return tuple(sig)


def _split_chapters(text: str, target_bytes: int) -> list[tuple[str, str]]:
    """Split canonical Markdown into ~target_bytes (4K-8K token) paragraph-aligned chapter frames."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chapters: list[tuple[str, str]] = []
    cur: list[str] = []
    cur_bytes = 0
    cur_title = "Section 1"

    for p in paras:
        pb = len(p.encode("utf-8")) + 2
        is_heading = p.startswith("# ") or p.startswith("## ") or bool(re.match(r"^(CHAPTER|BOOK|PART)\b", p))
        if cur and (cur_bytes + pb > target_bytes or (is_heading and cur_bytes >= target_bytes // 2)):
            chapters.append((cur_title, "\n\n".join(cur) + "\n"))
            cur = []
            cur_bytes = 0
            cur_title = f"Section {len(chapters) + 1}"
        if not cur and is_heading:
            heading_lines = p.lstrip("# ").splitlines()
            cur_title = heading_lines[0][:80] if heading_lines else f"Section {len(chapters) + 1}"
        cur.append(p)
        cur_bytes += pb

    if cur:
        chapters.append((cur_title, "\n\n".join(cur) + "\n"))
    return chapters


def _read_metadata(path: Path) -> BookMetadata:
    ext = path.suffix.lower()
    opf_sidecar = path.with_suffix(".opf")
    sidecar = parse_opf_bytes(opf_sidecar.read_bytes()) if opf_sidecar.exists() else BookMetadata()
    if ext == ".epub":
        primary = parse_epub_metadata_bytes(path.read_bytes())
    elif ext == ".mobi":
        primary = parse_mobi_metadata_bytes(path.read_bytes())
    elif ext == ".pdf":
        primary = parse_pdf_metadata(path)
    else:
        primary = BookMetadata()
    return merge_metadata(sidecar, primary, path.stem)


def _iter_inputs(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
    else:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".md", ".txt", ".epub", ".pdf", ".mobi"}:
                yield p


def main() -> int:
    ap = argparse.ArgumentParser(description="shardstow offline ingest diet -> canonical Markdown chapters.jsonl")
    ap.add_argument("--input", type=Path, required=True, help="File or directory of EPUB/PDF/TXT/MD")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-chapter-bytes", type=int, default=TARGET_CHAPTER_BYTES)
    ap.add_argument("--max-bytes", type=int, default=0, help="Optional cap on total ingested bytes (0 = no cap)")
    ap.add_argument("--ocr-backend", choices=["none", "qwen3-vl-4b", "granite-vision-4.1"], default="none")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "chapters.jsonl"
    seen_exact: set[str] = set()
    seen_bands: set[tuple[int, tuple[int, ...]]] = set()

    book_id = 0
    total_bytes = 0
    dedup_skipped = 0
    ocr_flagged = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for path in _iter_inputs(args.input):
            if args.max_bytes and total_bytes >= args.max_bytes:
                break
            md, needs_ocr = _read_source(path, args.ocr_backend)
            if needs_ocr:
                ocr_flagged += 1
            if not md:
                continue
            if args.max_bytes:
                remaining = args.max_bytes - total_bytes
                raw = md.encode("utf-8")[:remaining].decode("utf-8", errors="ignore")
                md = raw.strip()
                if not md:
                    break

            book_id += 1
            meta = _read_metadata(path)
            tags = ["ingested", path.suffix.lower().lstrip(".")]
            for t in meta.tags:
                if t not in tags:
                    tags.append(t)
            chapters = _split_chapters(md, args.target_chapter_bytes)
            kept_idx = 0
            for ch_title, ch_text in chapters:
                ch_bytes = ch_text.encode("utf-8")
                digest = hashlib.sha256(ch_bytes).hexdigest()
                sig = _minhash_signature(ch_text)
                bands = [(b, sig[b * 4:(b + 1) * 4]) for b in range(4)]
                if digest in seen_exact or any(band in seen_bands for band in bands):
                    dedup_skipped += 1
                    continue
                seen_exact.add(digest)
                seen_bands.update(bands)

                rec = {
                    "book_id": book_id,
                    "book_title": meta.title,
                    "author": meta.author,
                    "language": meta.language,
                    "tags": tags,
                    "chapter_index": kept_idx,
                    "chapter_title": ch_title,
                    "text": ch_text,
                    "raw_len": len(ch_bytes),
                    "sha256": digest,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept_idx += 1
                total_bytes += len(ch_bytes)

    print(
        f"[ingest] books={book_id} bytes={total_bytes:,} dedup_skipped={dedup_skipped} "
        f"ocr_flagged={ocr_flagged} -> {out_jsonl}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
