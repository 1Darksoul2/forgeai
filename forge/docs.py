"""Load a folder of documents and cut it into chunks."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".txt", ".csv", ".docx", ".html", ".htm"}


@dataclass
class Document:
    name: str
    text: str
    kind: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    doc: str
    text: str


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _load_one(path: Path, name: str) -> Document:
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader
        text = "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        return Document(name, text, "pdf")
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        parts += [" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows]
        return Document(name, "\n".join(parts), "docx")
    text = _read_text(path)
    if ext == ".csv":
        sample = text[:4000]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(io.StringIO(text), dialect=dialect)
        rows = [{(k or "").strip(): (v if isinstance(v, str) else "").strip() for k, v in r.items() if k}
                for r in reader]
        columns = [c.strip() for c in (reader.fieldnames or []) if c]
        body = "\n".join("; ".join(f"{k}: {v}" for k, v in r.items()) for r in rows)
        return Document(name, body, "csv", columns, rows)
    if ext in (".html", ".htm"):
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
    return Document(name, text, ext.lstrip("."))


def load_folder(folder: str | Path) -> tuple[list[Document], list[str]]:
    """Returns (documents, warnings). Unreadable files are reported, never silently dropped."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")
    docs, warnings = [], []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        name = path.relative_to(folder).as_posix()
        if path.suffix.lower() not in SUPPORTED:
            warnings.append(f"skipped unsupported file: {name}")
            continue
        try:
            doc = _load_one(path, name)
        except Exception as e:  # a broken file must not kill an unattended run
            warnings.append(f"could not read {name}: {type(e).__name__}: {e}")
            continue
        if len(doc.text.strip()) < 20:
            warnings.append(f"no extractable text in {name} (scanned image?)")
            continue
        docs.append(doc)
    if not docs:
        raise ValueError(f"no readable documents in {folder}. {' '.join(warnings)}")
    return docs, warnings


def chunk_documents(docs: list[Document], size: int = 700, overlap: int = 120) -> list[Chunk]:
    """Paragraph/line-aware character chunking. CSVs are chunked by whole rows."""
    chunks: list[Chunk] = []
    overlap = min(overlap, size // 2)
    for doc in docs:
        if doc.kind == "csv":
            units = [u for u in doc.text.split("\n") if u.strip()]
        else:
            units = []
            for line in re.split(r"\n+", doc.text):
                line = re.sub(r"[ \t]+", " ", line).strip()
                if not line:
                    continue
                if len(line) > size:
                    units += re.split(r"(?<=[.!?])\s+", line)
                else:
                    units.append(line)
        pieces: list[str] = []
        cur = ""
        for u in units:
            while len(u) > size:  # a single unit longer than a chunk
                pieces.append(u[:size])
                u = u[size - overlap:]
            if cur and len(cur) + len(u) + 1 > size:
                pieces.append(cur)
                tail = cur[-overlap:] if overlap and doc.kind != "csv" else ""
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                cur = (tail + "\n" + u).strip() if len(tail) + len(u) + 1 <= size else u
            else:
                cur = f"{cur}\n{u}".strip()
        if cur:
            pieces.append(cur)
        chunks += [Chunk(f"{doc.name}#{i}", doc.name, p) for i, p in enumerate(pieces)]
    return chunks


def inventory(docs: list[Document], preview: int = 600) -> str:
    """Compact description of the folder for prompts: headings and openings, not full text."""
    out = []
    per_doc = max(200, min(preview, 6000 // len(docs)))
    for d in docs:
        if d.kind == "csv":
            out.append(f"- {d.name} (table, {len(d.rows)} rows). Columns: {', '.join(d.columns)}. "
                       f"First row: {d.text.splitlines()[0][:250]}")
            continue
        heads = [l.strip("# ").strip() for l in d.text.splitlines()
                 if re.match(r"^\s*(#{1,4}\s|\d+(\.\d+)*[.)]?\s+[A-Z])", l) and len(l) < 90][:14]
        opening = re.sub(r"\s+", " ", d.text)[:per_doc]
        out.append(f"- {d.name} ({len(d.text)} chars). Headings: {'; '.join(heads) or '(none)'}. "
                   f"Opening: {opening}")
    return "\n".join(out)
