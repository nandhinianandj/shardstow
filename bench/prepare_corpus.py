#!/usr/bin/env python3
"""Build deterministic 100 MB clean Gutenberg prose and 100 MB messy EPUB/PDF-to-Markdown corpora.

Outputs:
  bench/corpora/gutenberg_100mb.txt   (exact 100,000,000 UTF-8 bytes)
  bench/corpora/messy_100mb.md        (exact 100,000,000 UTF-8 bytes)
  bench/corpora/manifest.json         (sources, SHA-256, 20 KB chapter slice offsets)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

TARGET_BYTES = 100_000_000
CHAPTER_LEN = 20_480
NUM_CHAPTERS = 20
USER_AGENT = "shardstow-gate0-bench/0.1 (research compression benchmark)"

# Curated large public-domain English Project Gutenberg works (novels, history, essays, science)
GUTENBERG_IDS: list[int] = [
    100,   # Complete Works of Shakespeare
    2600,  # War and Peace
    135,   # Les Miserables
    1184,  # Count of Monte Cristo
    2701,  # Moby-Dick
    1260,  # Jane Eyre
    1400,  # Great Expectations
    98,    # A Tale of Two Cities
    145,   # Middlemarch
    1342,  # Pride and Prejudice
    158,   # Emma
    766,   # David Copperfield
    730,   # Oliver Twist
    580,   # Pickwick Papers
    829,   # Gulliver's Travels
    4300,  # Ulysses
    3600,  # Essays of Montaigne
    28054, # Brothers Karamazov
    2554,  # Crime and Punishment
    2638,  # The Idiot
    996,   # Don Quixote
    1259,  # Twenty Years After
    1257,  # Three Musketeers
    1727,  # The Odyssey
    6130,  # The Iliad
    3207,  # Leviathan
    3300,  # Wealth of Nations
    1228,  # On the Origin of Species
    1232,  # The Prince
    84,    # Frankenstein
    345,   # Dracula
    1661,  # Adventures of Sherlock Holmes
    2852,  # Hound of the Baskervilles
    74,    # Tom Sawyer
    76,    # Huckleberry Finn
    244,   # Study in Scarlet
    11,    # Alice in Wonderland
    12,    # Through the Looking-Glass
    514,   # Little Women
    140,   # The Jungle
    215,   # Call of the Wild
    910,   # White Fang
    2500,  # Siddhartha
    1080,  # Modest Proposal
    174,   # Dorian Gray
    219,   # Heart of Darkness
    46,    # A Christmas Carol
    55,    # Wizard of Oz
    16,    # Peter Pan
    2591,  # Grimms' Fairy Tales
    1399,  # Anna Karenina
    25717, # History of the Decline and Fall of the Roman Empire, Vol 1-6? (large)
    731,   # Decline and Fall Vol 1
    732,   # Decline and Fall Vol 2
    733,   # Decline and Fall Vol 3
    734,   # Decline and Fall Vol 4
    735,   # Decline and Fall Vol 5
    736,   # Decline and Fall Vol 6
    8800,  # Divine Comedy
    1497,  # Republic (Plato)
    2680,  # Meditations
    120,   # Treasure Island
    113,   # Secret Garden
    35,    # Time Machine
    36,    # War of the Worlds
    5230,  # Invisible Man
    159,   # Island of Dr Moreau
    209,   # Turn of the Screw
    43,    # Jekyll and Hyde
    768,   # Wuthering Heights
    161,   # Sense and Sensibility
    121,   # Northanger Abbey
    105,   # Persuasion
    141,   # Mansfield Park
    940,   # Last of the Mohicans
    164,   # Twenty Thousand Leagues Under the Seas
    103,   # Around the World in 80 Days
    18857, # Journey to the Center of the Earth
    844,   # Importance of Being Earnest
    421,   # Kidnapped
    375,   # An Occurrence at Owl Creek Bridge (collection)
    521,   # Robinson Crusoe
    205,   # Walden
    1656,  # Apology (Plato)
    2700,  # Misc check
    1998,  # Thus Spoke Zarathustra
    4280,  # Critique of Pure Reason
    3825,  # Pygmalion
    408,   # Souls of Black Folk
    23,    # Narrative of Frederick Douglass
    27827, # Kama Sutra / alt skip? keep classic English history/science instead
    2413,  # Two Years Before the Mast
    2527,  # Sorrows of Young Werther
    1952,  # Yellow Wallpaper
    2814,  # Dubliners
    4217,  # Portrait of the Artist
    1250,  # Anthem
    786,   # Hard Times
    967,   # Nicholas Nickleby
    564,   # Edwin Drood
    917,   # Barnaby Rudge
    700,   # Old Curiosity Shop
    963,   # Little Dorrit
    821,   # Dombey and Son
    883,   # Our Mutual Friend
    7849,  # The Trial
    5200,  # Metamorphosis
    2542,  # A Doll's House
    20203, # Autobiography of Benjamin Franklin
    148,   # Autobiography of Benjamin Franklin (alt)
    260,   # Misc
    16643, # Essays of Ralph Waldo Emerson
    2148,  # Works of Edgar Allan Poe Vol 2
    2147,  # Works of Edgar Allan Poe Vol 1
    2149,  # Works of Edgar Allan Poe Vol 3
    2150,  # Works of Edgar Allan Poe Vol 4
    2151,  # Works of Edgar Allan Poe Vol 5
    600,   # Notes from the Underground
    2641,  # Room with a View
    2946,  # Howards End
    110,   # Tess of the d'Urbervilles
    153,   # Jude the Obscure
    122,   # Return of the Native
    143,   # Mayor of Casterbridge
    107,   # Far from the Madding Crowd
    171,   # Charlotte Temple
    3090,  # Complete Works of Samuel Johnson?
    6761,  # Adventures of Ferdinand Count Fathom
    2160,  # Expedition of Humphry Clinker
    4085,  # Adventures of Roderick Random
    1079,  # Life and Opinions of Tristram Shandy
    6593,  # Tom Jones
    5429,  # Clarissa Vol 1
    10945, # Clarissa Vol 2
    11997, # Clarissa Vol 3
    12047, # Clarissa Vol 4
    13158, # Clarissa Vol 5
    12400, # Clarissa Vol 6
    12770, # Clarissa Vol 7
    12881, # Clarissa Vol 8
    3618,  # Arms and the Man
    250,   # History of the Peloponnesian War? (check ID)
    7142,  # Peloponnesian War
    2607,  # Miscellaneous
    815,   # Democracy in America Vol 1
    816,   # Democracy in America Vol 2
    2667,  # Vicar of Wakefield
    30254, # Romance of Lust? skip - replace with scientific/history
]
# Keep only clean literary/historical/scientific IDs (drop placeholder/misc entries)
CLEAN_GUTENBERG_IDS = [
    i for i in GUTENBERG_IDS
    if i not in {27827, 2700, 260, 250, 2607, 30254, 3090, 5429, 10945, 11997, 12047, 13158, 12400, 12770, 12881}
]
# Add extra classic large PG texts (Trollope, Scott, Dickens, Gibbon, Prescott, Macaulay, Darwin, Mill, Hume)
CLEAN_GUTENBERG_IDS += [
    1023,  # Bleak House
    588,   # Master Humphrey's Clock
    968,   # Martin Chuzzlewit
    144,   # Voyage of the Beagle
    2300,  # Descent of Man
    11224, # Autobiography of John Stuart Mill
    4363,  # Beyond Good and Evil
    9662,  # An Enquiry Concerning Human Understanding
    4705,  # Treatise of Human Nature
    18269, # Pascal's Pensees
    640,   # Decline & Fall check
    598,   # Barchester Towers
    619,   # The Warden
    1155,  # Secret Adversary
    863,   # Mysterious Affair at Styles
    1251,  # Le Morte d'Arthur Vol 1
    1252,  # Le Morte d'Arthur Vol 2
    308,   # Three Men in a Boat
    2610,  # Notre-Dame de Paris
    126,   # The Last Chronicle of Barset?
    3045,  # Doctor Thorne
    3350,  # Framley Parsonage
    3411,  # The Small House at Allington
    2345,  # Can You Forgive Her?
    2084,  # Way We Live Now
    2100,  # Prime Minister
    1450,  # Phineas Finn
    82,    # Ivanhoe
    146,   # Waverley
    207,   # Heart of Midlothian
    269,   # Rob Roy
    254,   # Kenilworth
    1414,  # Quentin Durward
    1375,  # History of the Conquest of Mexico
    1719,  # Conquest of Peru
    1468,  # History of England Vol 1 (Macaulay)
    2435,  # History of England Vol 2
    2612,  # History of England Vol 3
    2613,  # History of England Vol 4
    2614,  # History of England Vol 5
    674,   # Plutarch's Lives
    1420,  # Memoirs of U.S. Grant
    1234,  # Life of Samuel Johnson (Boswell) - if different ID fallback
    1564,  # Life of Samuel Johnson Vol 1
    1710,  # History of Herodotus Vol 1
    2707,  # History of Herodotus Vol 2
    10800, # Anatomy of Melancholy
    3748,  # Voyage of the Beagle alt
    36034, # White Jacket
    10712, # Redburn
    1900,  # Typee
    4045,  # Omoo
    537,   # History of the Decline and Fall?
    1424,  # History of the United Netherlands?
    38145, # History of Friedrich II
    1091,  # On Heroes and Hero-Worship
    1051,  # Sartor Resartus
    1064,  # Past and Present
    2199,  # Iliad alt
    3160,  # Odyssey alt
    132,   # Art of War
    7178,  # Swiss Family Robinson
    1188,  # Lorna Doone
    1687,  # Bleak House alt
    2383,  # Canterbury Tales
    1300,  # Faerie Queene?
    1934,  # Songs of Innocence
    20,    # Paradise Lost
    26,    # Paradise Lost (alt)
]
# Deduplicate preserving order
CLEAN_GUTENBERG_IDS = list(dict.fromkeys(CLEAN_GUTENBERG_IDS))

# Open-access arXiv technical PDFs (diverse CS, physics, math, ML, systems papers -> realistic messy PDF->MD)
ARXIV_IDS: list[str] = [
    "1706.03762", "1810.04805", "2005.14165", "2302.13971", "2307.09288",
    "2203.15556", "2106.09685", "1512.03385", "1409.1556", "1409.0473",
    "1505.04597", "1607.06450", "1707.06347", "1910.10683", "2010.11929",
    "2103.00020", "2201.11903", "2210.03629", "2305.10601", "2310.06825",
    "2402.17764", "2404.14219", "2412.19437", "2501.12948", "2505.09388",
    "1301.3781", "1412.6980", "1502.03167", "1503.02531", "1602.07868",
    "1704.04861", "1803.08494", "1901.02860", "1907.11692", "1909.08583",
    "2001.08361", "2004.04906", "2006.11239", "2104.08663", "2112.10752",
    "2204.02311", "2205.14135", "2208.01618", "2212.09748", "2304.08485",
    "2305.18290", "2309.06180", "2312.00752", "2401.04088", "2405.04434",
    "2407.21783", "2408.03314", "1207.0580", "1312.6114", "1406.2661",
    "1506.02640", "1603.05027", "1609.04747", "1611.07004", "1703.06870",
    "1710.10903", "1802.05365", "1806.01261", "1809.11096", "1904.10509",
    "1906.08237", "1908.10084", "1911.02116", "2002.05202", "2006.03654",
    "2009.06732", "2012.14908", "2101.03961", "2102.02888", "2105.01601",
    "2108.07258", "2110.02861", "2111.09883", "2202.05262", "2206.04615",
    "2207.00112", "2209.07645", "2211.09110", "2301.13688", "2303.08774",
    "2306.05685", "2308.12966", "2311.05632", "2402.03300", "2403.05530",
    "2406.04692", "2409.12191", "2410.01105", "2411.04997", "1003.4083",
    "0909.2564", "1105.5150", "1206.5538", "1308.0850", "1402.1892",
    "1511.06434", "1605.07648", "1706.02515", "1807.03748", "1905.11946",
    "2003.10555", "2007.14062", "2104.09864", "2106.15928", "2203.02155",
    "2205.01068", "2206.07682", "2210.17323", "2302.06675", "2305.14314",
    "2307.08691", "2310.11511", "2401.10020", "2404.08819", "2407.10671",
    "2408.14837", "2410.15035", "2502.01246", "2503.01937", "2504.04724",
    # Non-ML physics/math/CS papers for diversity
    "1602.03837", "1906.11238", "gr-qc/9908018", "hep-th/9711200", "quant-ph/9508027",
    "math/0211159", "math/0303109", "cs/0109001", "astro-ph/9812133", "cond-mat/0501577",
    "1102.0183", "1304.2640", "1509.02971", "1610.02357", "1709.01507",
    "1801.07698", "1804.02767", "1812.04948", "1902.06720", "1903.07785",
    "1912.01703", "2002.08909", "2005.09002", "2008.05749", "2011.09474",
    "2103.14030", "2107.03374", "2109.01652", "2112.07522", "2201.07231",
    "2203.11171", "2204.06745", "2206.14858", "2209.14734", "2211.11559",
    "2301.00234", "2303.12712", "2304.12210", "2306.11644", "2308.04079",
    "2309.17453", "2310.16944", "2311.12351", "2401.14196", "2402.13224",
    "2403.14624", "2405.16406", "2406.11838", "2408.00714", "2409.04464",
    "2411.01580", "2412.06769", "2501.00663", "2502.11185", "2503.09516",
]

# Reuse a subset of Gutenberg EPUBs for messy EPUB->Markdown extraction
EPUB_IDS: list[int] = [
    100, 2600, 135, 1184, 2701, 1260, 1400, 145, 1342, 766,
    28054, 2554, 996, 3207, 3300, 1228, 345, 1661, 1399, 731,
    732, 733, 734, 735, 736, 4280, 1023, 1079, 6593, 2300,
    815, 816, 1468, 2435, 2612, 674, 1564, 10800, 1375, 1719,
    7142, 1710, 2707, 8800, 1497, 3600, 4300, 1251, 1252, 2383,
]


def download(url: str, dest: Path, expected_prefix: bytes | None = None, delay: float = 0.25) -> bool:
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
        if len(data) < 1024:
            return False
        if expected_prefix and not data.startswith(expected_prefix):
            return False
        # Basic anti-HTML-error-page guard for plain text
        if dest.suffix == ".txt" and b"<!DOCTYPE html" in data[:512].lower():
            return False
        dest.write_bytes(data)
        if delay > 0:
            time.sleep(delay)
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  [skip] {url}: {exc}", file=sys.stderr)
        return False


def strip_gutenberg_boilerplate(text: str) -> str:
    start_re = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
    end_re = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
    m_start = start_re.search(text)
    if m_start:
        text = text[m_start.end():]
    m_end = end_re.search(text)
    if m_end:
        text = text[:m_end.start()]
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return text


class _SimpleEpubHTMLToMD(HTMLParser):
    """Intentionally lightweight XHTML->Markdown extractor preserving realistic markup quirks."""

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "head"}:
            self._skip += 1
            return
        if self._skip:
            return
        if t == "h1":
            self.out.append("\n\n# ")
        elif t == "h2":
            self.out.append("\n\n## ")
        elif t in {"h3", "h4"}:
            self.out.append("\n\n### ")
        elif t == "p":
            self.out.append("\n\n")
        elif t == "br":
            self.out.append("\n")
        elif t == "li":
            self.out.append("\n- ")
        elif t == "tr":
            self.out.append("\n| ")
        elif t in {"td", "th"}:
            self.out.append(" | ")
        elif t in {"em", "i"}:
            self.out.append("*")
        elif t in {"strong", "b"}:
            self.out.append("**")
        elif t == "blockquote":
            self.out.append("\n> ")
        elif t == "sup":
            self.out.append("[^")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "head"} and self._skip:
            self._skip -= 1
            return
        if self._skip:
            return
        if t in {"em", "i"}:
            self.out.append("*")
        elif t in {"strong", "b"}:
            self.out.append("**")
        elif t == "sup":
            self.out.append("]")
        elif t in {"h1", "h2", "h3", "h4", "table"}:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.out.append(html.unescape(data))

    def get_markdown(self) -> str:
        raw = "".join(self.out)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def extract_epub_to_md(epub_path: Path) -> str:
    parts: list[str] = []
    try:
        with zipfile.ZipFile(epub_path, "r") as zf:
            names = sorted(
                n for n in zf.namelist()
                if n.lower().endswith((".xhtml", ".html", ".htm"))
            )
            for name in names:
                try:
                    content = zf.read(name).decode("utf-8", errors="replace")
                except Exception:
                    continue
                parser = _SimpleEpubHTMLToMD()
                parser.feed(content)
                md = parser.get_markdown()
                if md:
                    parts.append(f"\n<!-- epub:{name} -->\n{md}\n")
    except zipfile.BadZipFile:
        return ""
    return "\n".join(parts)


def extract_pdf_to_md(pdf_path: Path) -> str:
    from pypdf import PdfReader

    parts: list[str] = [f"\n# PDF_SOURCE: {pdf_path.stem}\n"]
    try:
        reader = PdfReader(str(pdf_path))
        for i, page in enumerate(reader.pages, start=1):
            try:
                txt = page.extract_text() or ""
            except Exception:
                continue
            if txt.strip():
                parts.append(f"\n## Page {i}\n\n{txt}\n")
    except Exception:
        return ""
    return "\n".join(parts)


def truncate_exact_utf8(out_path: Path, target_bytes: int) -> None:
    size = out_path.stat().st_size
    if size < target_bytes:
        raise RuntimeError(f"{out_path} only reached {size:,} bytes (need {target_bytes:,})")
    if size == target_bytes:
        return
    with out_path.open("r+b") as f:
        f.seek(max(0, target_bytes - 4))
        tail = f.read(4)
        # Verify cutting at target_bytes leaves valid UTF-8
        cut = target_bytes
        while cut > target_bytes - 4:
            # Check leading/continuation bytes from cut back up to 4 bytes
            f.seek(cut - 1)
            b = f.read(1)[0]
            # If last byte ends a valid char boundary, break
            start = max(0, cut - 4)
            f.seek(start)
            window = f.read(cut - start)
            try:
                window.decode("utf-8")
                break
            except UnicodeDecodeError as exc:
                # Rewind only if the error is at the end (unexpected end of data)
                if exc.reason == "unexpected end of data":
                    cut = start + exc.start
                    break
                cut -= 1
        pad = target_bytes - cut
        f.seek(cut)
        if pad > 0:
            f.write(b"\n" * pad)
        f.truncate(target_bytes)
    _ = tail


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_chapters(corpus_path: Path, count: int = NUM_CHAPTERS, length: int = CHAPTER_LEN) -> list[dict[str, Any]]:
    size = corpus_path.stat().st_size
    max_start = size - length
    chapters: list[dict[str, Any]] = []
    chapter_re = re.compile(rb"\n(?:#{1,3} |CHAPTER |BOOK |ACT |PART |\n\n)")
    with corpus_path.open("rb") as f:
        for i in range(count):
            approx = int((max_start * i) / max(1, count - 1)) if count > 1 else 0
            # Search forward up to 8 KB for a clean boundary without running past max_start
            seek_pos = min(approx, max_start)
            f.seek(seek_pos)
            window = f.read(min(8192, max_start - seek_pos))
            m = chapter_re.search(window)
            offset = seek_pos + m.start() + 1 if m else seek_pos
            offset = min(offset, max_start)
            f.seek(offset)
            blob = f.read(length)
            chapters.append({
                "index": i,
                "offset": offset,
                "length": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
            })
    return chapters


def build_clean_gutenberg(out_path: Path, cache_dir: Path, source_dir: Path | None) -> list[dict[str, Any]]:
    print(f"[corpus] Building clean Gutenberg prose -> {out_path}")
    sources: list[dict[str, Any]] = []
    written = 0
    with out_path.open("wb") as out:
        if source_dir:
            for p in sorted(source_dir.rglob("*.txt")):
                if written >= TARGET_BYTES:
                    break
                text = strip_gutenberg_boilerplate(p.read_text("utf-8", errors="replace"))
                if len(text) < 2000:
                    continue
                payload = (text + "\n\n").encode("utf-8", errors="replace")
                out.write(payload)
                written += len(payload)
                sources.append({"kind": "local_txt", "id": p.name, "bytes": len(payload)})
        else:
            for gid in CLEAN_GUTENBERG_IDS:
                if written >= TARGET_BYTES:
                    break
                dest = cache_dir / "gutenberg" / f"pg{gid}.txt"
                url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
                if not download(url, dest, delay=0.15):
                    continue
                text = strip_gutenberg_boilerplate(dest.read_text("utf-8", errors="replace"))
                if len(text) < 2000:
                    continue
                payload = (text + "\n\n").encode("utf-8", errors="replace")
                out.write(payload)
                written += len(payload)
                sources.append({"kind": "gutenberg_txt", "id": gid, "bytes": len(payload)})
                if len(sources) % 10 == 0 or written >= TARGET_BYTES:
                    print(f"  clean progress: {written / 1e6:.2f} / 100.00 MB ({len(sources)} books)")
    truncate_exact_utf8(out_path, TARGET_BYTES)
    return sources


def build_messy_corpus(out_path: Path, cache_dir: Path, source_dir: Path | None) -> list[dict[str, Any]]:
    print(f"[corpus] Building messy EPUB/PDF-to-Markdown -> {out_path}")
    sources: list[dict[str, Any]] = []
    written = 0
    half_target = TARGET_BYTES // 2
    epub_written = 0
    pdf_written = 0

    with out_path.open("wb") as out:
        if source_dir:
            for p in sorted(source_dir.rglob("*")):
                if written >= TARGET_BYTES:
                    break
                if p.suffix.lower() == ".md":
                    md = p.read_text("utf-8", errors="replace")
                elif p.suffix.lower() == ".epub":
                    md = extract_epub_to_md(p)
                elif p.suffix.lower() == ".pdf":
                    md = extract_pdf_to_md(p)
                else:
                    continue
                if len(md) < 1000:
                    continue
                payload = (md + "\n\n").encode("utf-8", errors="replace")
                out.write(payload)
                written += len(payload)
                sources.append({"kind": f"local_{p.suffix.lower().lstrip('.')}", "id": p.name, "bytes": len(payload)})
        else:
            # Part 1: Open-access arXiv PDFs -> messy Markdown (~50 MB)
            for aid in ARXIV_IDS:
                if pdf_written >= half_target:
                    break
                safe = aid.replace("/", "_")
                dest = cache_dir / "arxiv" / f"{safe}.pdf"
                url = f"https://arxiv.org/pdf/{aid}.pdf"
                if not download(url, dest, expected_prefix=b"%PDF", delay=0.4):
                    continue
                md = extract_pdf_to_md(dest)
                if len(md) < 1000:
                    continue
                payload = (md + "\n\n").encode("utf-8", errors="replace")
                out.write(payload)
                pdf_written += len(payload)
                written += len(payload)
                sources.append({"kind": "arxiv_pdf_md", "id": aid, "bytes": len(payload)})
                if len(sources) % 10 == 0 or pdf_written >= half_target:
                    print(f"  messy PDF progress: {pdf_written / 1e6:.2f} / 50.00 MB ({len(sources)} PDFs)")

            # Part 2: Gutenberg EPUBs -> messy Markdown (fill to 100 MB)
            epub_count = 0
            for gid in EPUB_IDS:
                if written >= TARGET_BYTES:
                    break
                dest = cache_dir / "epub" / f"pg{gid}.epub"
                url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.epub"
                if not download(url, dest, expected_prefix=b"PK", delay=0.2):
                    continue
                md = extract_epub_to_md(dest)
                if len(md) < 2000:
                    continue
                payload = (md + "\n\n").encode("utf-8", errors="replace")
                out.write(payload)
                epub_written += len(payload)
                written += len(payload)
                epub_count += 1
                sources.append({"kind": "gutenberg_epub_md", "id": gid, "bytes": len(payload)})
                if epub_count % 5 == 0 or written >= TARGET_BYTES:
                    print(f"  messy EPUB progress: {epub_written / 1e6:.2f} MB (total {written / 1e6:.2f} / 100.00 MB)")

            # If PDFs fell slightly short of 50 MB, top up with additional EPUBs from Gutenberg list
            if written < TARGET_BYTES:
                used = set(EPUB_IDS)
                for gid in CLEAN_GUTENBERG_IDS:
                    if written >= TARGET_BYTES:
                        break
                    if gid in used:
                        continue
                    dest = cache_dir / "epub" / f"pg{gid}.epub"
                    url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.epub"
                    if not download(url, dest, expected_prefix=b"PK", delay=0.2):
                        continue
                    md = extract_epub_to_md(dest)
                    if len(md) < 2000:
                        continue
                    payload = (md + "\n\n").encode("utf-8", errors="replace")
                    out.write(payload)
                    epub_written += len(payload)
                    written += len(payload)
                    sources.append({"kind": "gutenberg_epub_md", "id": gid, "bytes": len(payload)})

    truncate_exact_utf8(out_path, TARGET_BYTES)
    return sources


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path, default=None, help="Optional local folder of .txt/.md/.epub/.pdf")
    ap.add_argument("--only", choices=["all", "clean", "messy"], default="all")
    args = ap.parse_args()

    bench_dir = Path(__file__).resolve().parent
    corpora_dir = bench_dir / "corpora"
    cache_dir = bench_dir / ".cache"
    corpora_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = corpora_dir / "manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    clean_path = corpora_dir / "gutenberg_100mb.txt"
    messy_path = corpora_dir / "messy_100mb.md"

    if args.only in ("all", "clean"):
        if not (clean_path.exists() and clean_path.stat().st_size == TARGET_BYTES):
            sources = build_clean_gutenberg(clean_path, cache_dir, args.source_dir)
        else:
            sources = manifest.get("gutenberg_100mb", {}).get("sources", [])
        manifest["gutenberg_100mb"] = {
            "path": str(clean_path.relative_to(bench_dir)),
            "bytes": clean_path.stat().st_size,
            "sha256": sha256_file(clean_path),
            "chapters_20kb": select_chapters(clean_path),
            "sources": sources,
        }

    if args.only in ("all", "messy"):
        if not (messy_path.exists() and messy_path.stat().st_size == TARGET_BYTES):
            sources = build_messy_corpus(messy_path, cache_dir, args.source_dir)
        else:
            sources = manifest.get("messy_100mb", {}).get("sources", [])
        manifest["messy_100mb"] = {
            "path": str(messy_path.relative_to(bench_dir)),
            "bytes": messy_path.stat().st_size,
            "sha256": sha256_file(messy_path),
            "chapters_20kb": select_chapters(messy_path),
            "sources": sources,
        }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[corpus] Wrote manifest -> {manifest_path}")
    for k, v in manifest.items():
        print(f"  {k}: {v['bytes']:,} bytes sha256={v['sha256'][:16]}... sources={len(v['sources'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
