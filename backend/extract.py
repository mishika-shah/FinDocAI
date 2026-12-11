"""Turn an uploaded file into clean, page-numbered sentences and retrieval chunks."""
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import pdfplumber


class ExtractionError(ValueError):
    """Raised with a message that is safe to show to the user."""


def _pdf_pages(path):
    with pdfplumber.open(path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


def _docx_pages(path):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("word/document.xml")
        if info.file_size > 40_000_000:
            raise ExtractionError("This Word file is too large to read.")
        root = ElementTree.fromstring(archive.read(info))
    paragraphs = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")]
    return ["\n".join(paragraphs)]


def read_pages(path):
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            pages = _pdf_pages(path)
        elif suffix == ".docx":
            pages = _docx_pages(path)
        elif suffix in {".txt", ".md"}:
            raw = path.read_text(encoding="utf-8-sig", errors="replace")
            pages = raw.split("\f")
        else:
            raise ExtractionError("Use a PDF, DOCX, TXT or MD file.")
    except ExtractionError:
        raise
    except Exception as exc:  # corrupt or encrypted files
        raise ExtractionError("The file could not be read. It may be damaged or password protected.") from exc
    if len("".join(pages).strip()) < 80:
        raise ExtractionError("No readable text was found. Scanned image PDFs need OCR before upload.")
    return pages


def _repeated_lines(pages):
    """Running headers and footers appear on most pages; find them so they can be dropped."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for page in pages:
        lines = [l.strip() for l in page.splitlines() if l.strip()]
        edges = lines[:2] + lines[-2:]
        counts.update({re.sub(r"\d+", "#", l) for l in edges})
    return {line for line, n in counts.items() if n >= max(3, int(len(pages) * 0.6))}


_HEADING = re.compile(r"^(?:\d+[.)]\s+)?[A-Z][A-Za-z0-9&',’/() \-]{2,70}:?$")
_ABBREVIATIONS = ["Mr.", "Mrs.", "Ms.", "Dr.", "Inc.", "Ltd.", "Co.", "Corp.", "No.", "Rs.", "vs.",
                  "e.g.", "i.e.", "U.S.", "approx.", "St.", "Jr.", "Sr.", "Pvt."]
_DOT = "․"


def split_sentences(text):
    for abbr in _ABBREVIATIONS:
        text = re.sub(r"\b" + re.escape(abbr), abbr.replace(".", _DOT), text)
    parts = re.split(r"(?<=[.!?])[\"”')\]]?\s+(?=[\"“'(]?[A-Z0-9₹$€£])", text)
    return [p.replace(_DOT, ".").strip() for p in parts if p.strip()]


def _blocks(page, skip):
    """Yield (heading_or_None, paragraph_text) from one page, rejoining wrapped lines."""
    buffer = []
    for raw in page.splitlines():
        line = re.sub(r"\(cid:\d+\)", "• ", raw)
        line = re.sub(r"\s+", " ", line).strip()
        if line and re.sub(r"\d+", "#", line) in skip:
            continue
        if re.fullmatch(r"(?:page\s*)?\d{1,4}(?:\s*of\s*\d+)?", line, re.I):
            continue
        is_heading = bool(line) and bool(_HEADING.match(line)) and len(line.split()) <= 9
        # A wrapped line that happens to start with a capital is not a heading.
        if is_heading and buffer and not buffer[-1].rstrip().endswith((".", "!", "?", ":")):
            is_heading = False
        starts_bullet = line.startswith(("•", "- ", "* "))
        if not line or is_heading or starts_bullet:
            if buffer:
                yield None, " ".join(buffer)
                buffer = []
        if is_heading:
            yield line.rstrip(":"), ""
        elif line:
            if buffer and buffer[-1].endswith("-") and line[:1].islower():
                buffer[-1] = buffer[-1][:-1] + line
            else:
                buffer.append(line.lstrip("•*- ") if starts_bullet else line)
    if buffer:
        yield None, " ".join(buffer)


def sentences_from_pages(pages):
    skip = _repeated_lines(pages)
    out, section = [], "Opening"
    for page_no, page in enumerate(pages, start=1):
        for heading, paragraph in _blocks(page, skip):
            if heading is not None:
                section = heading
                continue
            for sentence in split_sentences(paragraph):
                words = sentence.split()
                if len(words) < 4 or sum(c.isalpha() for c in sentence) < len(sentence) * 0.45:
                    continue  # table fragments and stray numbers
                out.append({"id": len(out), "page": page_no, "section": section, "text": sentence[:900]})
    if not out:
        raise ExtractionError("The file has text but no full sentences to analyse.")
    return out


def make_chunks(sentences, target_words=110, overlap=1):
    """Group neighbouring sentences (same section) into overlapping passages."""
    chunks, current, words = [], [], 0

    def flush():
        if current:
            chunks.append({
                "id": len(chunks), "page": current[0]["page"], "section": current[0]["section"],
                "sentence_ids": [s["id"] for s in current],
                "text": " ".join(s["text"] for s in current),
            })

    for s in sentences:
        if current and (s["section"] != current[-1]["section"] or words >= target_words):
            same = s["section"] == current[-1]["section"]
            flush()
            current = current[-overlap:] if (same and overlap) else []
            words = sum(len(c["text"].split()) for c in current)
        current.append(s)
        words += len(s["text"].split())
    flush()
    return chunks
