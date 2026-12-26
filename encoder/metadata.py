"""Zero-dependency ebook metadata extraction for .opf, .epub, DRM-free .mobi (EXTH), and .pdf.

Extracts title, author, language, and tags/subjects (including Calibre series if present)
strictly for local catalog.redb indexing.
"""

from __future__ import annotations

import io
import re
import struct
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

_WS_RE = re.compile(r"\s+")
_LANG_RE = re.compile(r"^[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})?$")


@dataclass
class BookMetadata:
    title: str = ""
    author: str = "Unknown"
    language: str = "en"
    tags: list[str] = field(default_factory=list)
    series: str = ""

    def has_real_title(self) -> bool:
        return bool(self.title and self.title.strip())

    def has_real_author(self) -> bool:
        return bool(self.author and self.author.strip() and self.author.strip().lower() != "unknown")


def _clean(val: str | None, max_len: int = 240) -> str:
    if not val:
        return ""
    s = _WS_RE.sub(" ", val).strip()
    return s[:max_len]


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    if ":" in tag:
        return tag.rsplit(":", 1)[1].lower()
    return tag.lower()


def _normalize_lang(raw: str | None) -> str:
    s = _clean(raw, 32).replace("_", "-")
    if not s:
        return "en"
    if _LANG_RE.match(s):
        return s.lower()
    # Handle full names or multi-tag strings like "en, eng"
    head = re.split(r"[,;/ ]+", s)[0]
    if _LANG_RE.match(head):
        return head.lower()
    low = s.lower()
    if low.startswith("english"):
        return "en"
    return "en"


def parse_opf_bytes(data: bytes) -> BookMetadata:
    """Parse Calibre/EPUB `.opf` XML bytes into `BookMetadata`."""
    meta = BookMetadata()
    if not data:
        return meta
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return meta

    creators: list[str] = []
    subjects: list[str] = []
    for elem in root.iter():
        t = _local_tag(elem.tag)
        txt = _clean(elem.text)
        if t == "title" and txt and not meta.title:
            meta.title = txt
        elif t == "creator" and txt:
            if txt not in creators:
                creators.append(txt)
        elif t == "language" and txt and meta.language == "en":
            meta.language = _normalize_lang(txt)
        elif t == "subject" and txt:
            low = txt[:64]
            if low not in subjects and len(subjects) < 16:
                subjects.append(low)
        elif t == "meta":
            name = (elem.attrib.get("name") or "").lower()
            content = _clean(elem.attrib.get("content"))
            if name == "calibre:series" and content and not meta.series:
                meta.series = content

    if creators:
        meta.author = _clean(", ".join(creators[:4]), 200)
    meta.tags = subjects
    if meta.series and f"series:{meta.series}" not in meta.tags and len(meta.tags) < 16:
        meta.tags.append(f"series:{meta.series[:60]}")
    return meta


def parse_epub_metadata_bytes(data: bytes) -> BookMetadata:
    """Extract OPF metadata from an in-memory `.epub` ZIP archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            opf_path = ""
            names = zf.namelist()
            if "META-INF/container.xml" in names:
                try:
                    croot = ET.fromstring(zf.read("META-INF/container.xml"))
                    for elem in croot.iter():
                        if _local_tag(elem.tag) == "rootfile":
                            opf_path = elem.attrib.get("full-path", "")
                            if opf_path:
                                break
                except ET.ParseError:
                    pass
            if opf_path and opf_path in names:
                return parse_opf_bytes(zf.read(opf_path))
            for n in names:
                if n.lower().endswith(".opf"):
                    return parse_opf_bytes(zf.read(n))
    except Exception:
        pass
    return BookMetadata()


def parse_mobi_metadata_bytes(data: bytes) -> BookMetadata:
    """Extract title/author/subjects/language from PalmDOC MOBI header + EXTH records."""
    meta = BookMetadata()
    if len(data) < 96:
        return meta
    try:
        num_rec = struct.unpack(">H", data[76:78])[0]
        if num_rec < 2 or 78 + num_rec * 8 > len(data):
            return meta
        rec0_start = struct.unpack(">I", data[78:82])[0]
        rec0_end = struct.unpack(">I", data[86:90])[0]
        if rec0_end <= rec0_start + 32 or rec0_end > len(data):
            return meta
        rec0 = data[rec0_start:rec0_end]
        if rec0[16:20] != b"MOBI":
            return meta
        hdr_len = struct.unpack(">I", rec0[20:24])[0]
        cp = struct.unpack(">I", rec0[28:32])[0]
        enc = "utf-8" if cp == 65001 else "cp1252"
        if len(rec0) >= 92:
            fn_off, fn_len = struct.unpack(">II", rec0[84:92])
            if 0 < fn_len <= 512 and fn_off + fn_len <= len(rec0):
                meta.title = _clean(rec0[fn_off:fn_off + fn_len].decode(enc, errors="replace"))
        if len(rec0) >= 132:
            exth_flags = struct.unpack(">I", rec0[128:132])[0]
        else:
            exth_flags = 0
        if (exth_flags & 0x40) and len(rec0) >= 16 + hdr_len + 12:
            eo = 16 + hdr_len
            if rec0[eo:eo + 4] == b"EXTH":
                _elen, ecnt = struct.unpack(">II", rec0[eo + 4:eo + 12])
                pos = eo + 12
                authors: list[str] = []
                subjects: list[str] = []
                for _ in range(min(ecnt, 256)):
                    if pos + 8 > len(rec0):
                        break
                    rtype, rlen = struct.unpack(">II", rec0[pos:pos + 8])
                    if rlen < 8 or pos + rlen > len(rec0):
                        break
                    payload = rec0[pos + 8:pos + rlen].decode(enc, errors="replace")
                    pos += rlen
                    txt = _clean(payload)
                    if not txt:
                        continue
                    if rtype == 100 and txt not in authors:
                        authors.append(txt)
                    elif rtype == 105 and txt not in subjects and len(subjects) < 16:
                        subjects.append(txt[:64])
                    elif rtype == 503:
                        meta.title = txt
                    elif rtype == 524:
                        meta.language = _normalize_lang(txt)
                if authors:
                    meta.author = _clean(", ".join(authors[:4]), 200)
                if subjects:
                    meta.tags = subjects
    except Exception:
        pass
    return meta


def parse_pdf_metadata(path: Path) -> BookMetadata:
    """Extract PDF metadata via `pdfinfo` when available."""
    meta = BookMetadata()
    try:
        out = subprocess.check_output(
            ["pdfinfo", str(path)],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="replace")
    except Exception:
        return meta

    for line in out.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kl = k.strip().lower()
        val = _clean(v)
        if not val:
            continue
        if kl == "title" and not meta.title:
            meta.title = val
        elif kl == "author" and not meta.has_real_author():
            meta.author = val
        elif kl in ("subject", "keywords"):
            for part in re.split(r"[;,]+", val):
                p = _clean(part, 64)
                if p and p not in meta.tags and len(meta.tags) < 16:
                    meta.tags.append(p)
    return meta


def merge_metadata(primary: BookMetadata, fallback: BookMetadata, stem_title: str) -> BookMetadata:
    title = primary.title if primary.has_real_title() else (
        fallback.title if fallback.has_real_title() else _clean(stem_title.replace("_", " ").title())
    )
    author = primary.author if primary.has_real_author() else (
        fallback.author if fallback.has_real_author() else "Unknown"
    )
    lang = primary.language if primary.language != "en" else fallback.language
    tags: list[str] = []
    for t in list(primary.tags) + list(fallback.tags):
        if t and t not in tags and len(tags) < 16:
            tags.append(t)
    series = primary.series or fallback.series
    return BookMetadata(title=title, author=author, language=lang, tags=tags, series=series)
