#!/usr/bin/env python3
"""Unit tests for EPUB OPF `<spine>` reading-order extraction in `encoder/ingest_diet.py`."""

from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

ENCODER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENCODER_DIR))

from ingest_diet import extract_epub_bytes_to_md  # noqa: E402


def _make_epub(entries: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


class TestEpubSpineOrder(unittest.TestCase):
    def test_out_of_alphabetical_order_follows_spine(self) -> None:
        container = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""
        opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <manifest>
    <item id="epilogue" href="text/a_epilogue.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch10" href="text/chapter_10.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="text/ch%202.xhtml#sec1" media-type="application/xhtml+xml"/>
    <item id="intro" href="text/z_intro.xhtml" media-type="application/xhtml+xml"/>
    <item id="orphan" href="text/00_orphan.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="intro"/>
    <itemref idref="ch2"/>
    <itemref idref="ch10"/>
    <itemref idref="epilogue"/>
  </spine>
</package>"""
        data = _make_epub({
            "META-INF/container.xml": container,
            "OEBPS/content.opf": opf,
            "OEBPS/text/00_orphan.xhtml": "<html><body><p>ORPHAN_MARKER</p></body></html>",
            "OEBPS/text/a_epilogue.xhtml": "<html><body><h1>Epilogue</h1><p>EPILOGUE_MARKER</p></body></html>",
            "OEBPS/text/chapter_10.xhtml": "<html><body><h1>Chapter 10</h1><p>CH10_MARKER</p></body></html>",
            "OEBPS/text/ch 2.xhtml": "<html><body><h1>Chapter 2</h1><p>CH2_MARKER</p></body></html>",
            "OEBPS/text/z_intro.xhtml": "<html><body><h1>Intro</h1><p>INTRO_MARKER</p></body></html>",
        })
        md = extract_epub_bytes_to_md(data)
        self.assertNotIn("ORPHAN_MARKER", md)
        positions = [
            md.index("INTRO_MARKER"),
            md.index("CH2_MARKER"),
            md.index("CH10_MARKER"),
            md.index("EPILOGUE_MARKER"),
        ]
        self.assertEqual(positions, sorted(positions), f"Spine order violated: {positions}\n{md}")

    def test_missing_container_falls_back_to_sorted_xhtml(self) -> None:
        data = _make_epub({
            "b.xhtml": "<html><body><p>SECOND_FILE</p></body></html>",
            "a.xhtml": "<html><body><p>FIRST_FILE</p></body></html>",
        })
        md = extract_epub_bytes_to_md(data)
        self.assertLess(md.index("FIRST_FILE"), md.index("SECOND_FILE"))


if __name__ == "__main__":
    unittest.main()
