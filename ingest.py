#!/usr/bin/env python3
"""
ingest.py - Local, private document ingestion for RAG.

Walks a folder, extracts text from PDF / DOCX / plain-text files, chunks with
overlap, embeds each chunk locally via Ollama, and writes vectors + metadata to
a local Chroma vector store. Every file that is skipped is logged with a reason.

Designed to be rerun for a different client by changing ONLY the folder path:

    python3 ingest.py /path/to/client-a/docs
    python3 ingest.py /path/to/client-b/docs

By default the vector store lives *inside the source folder* (./.vectorstore),
so each client's index is isolated and nothing leaks between clients. Override
with --db / --collection if you want a shared or external store.

Nothing leaves the machine: embeddings are computed by your local Ollama server.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

# ---- Defaults (all overridable via CLI flags or env vars) -------------------
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# Ingestion only EMBEDS; it does not call the generation model. The embedding
# model is the one that matters here:
DEFAULT_EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# Generation model default, kept here in parity with query.py so the dev/demo
# choice lives in one obvious place in BOTH scripts. Not used during ingest.
#   dev (default): qwen3:8b  |  demo: qwen3:32b   (set CHAT_MODEL to switch)
DEFAULT_CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3:8b")

# nomic-embed-text is trained with task prefixes; documents must be embedded
# with "search_document: ". Set to "" (env EMBED_DOC_PREFIX="") for models that
# don't use prefixes. Queries use "search_query: " in query.py - keep them paired.
EMBED_DOC_PREFIX = os.environ.get("EMBED_DOC_PREFIX", "search_document: ")

DEFAULT_CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", "1200"))   # ~300 tokens
DEFAULT_CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "200"))
DEFAULT_COLLECTION = os.environ.get("COLLECTION", "documents")

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv"}
PDF_EXTS = {".pdf"}
DOCX_EXTS = {".docx"}
SUPPORTED = TEXT_EXTS | PDF_EXTS | DOCX_EXTS

log = logging.getLogger("ingest")


# ---- Skip logging -----------------------------------------------------------
class SkipLogger:
    """Records every skipped file with a reason, to console and a skip log."""

    def __init__(self, path: Path):
        self.path = path
        self.count = 0
        self.fh = open(path, "a", encoding="utf-8")
        self.fh.write(f"\n# ingest run @ {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def skip(self, file: Path, reason: str) -> None:
        self.count += 1
        line = f"SKIP\t{file}\t{reason}"
        log.warning(line)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.write(f"# skipped {self.count} file(s) this run\n")
        self.fh.close()


# ---- Extraction: returns list of (page_label, text) pieces ------------------
@dataclass
class Piece:
    page: str      # e.g. "p3" for PDFs, "" for flat text/docx
    text: str


def extract_text_file(path: Path) -> list[Piece]:
    # Try utf-8, fall back to latin-1; raise on binary garbage.
    for enc in ("utf-8", "latin-1"):
        try:
            data = path.read_text(encoding=enc)
            return [Piece(page="", text=data)]
        except (UnicodeDecodeError, ValueError):
            continue
    raise ValueError("could not decode as text (utf-8/latin-1)")


def extract_pdf(path: Path) -> list[Piece]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("pypdf not installed (pip install pypdf)") from e

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        # Attempt empty-password decrypt; many PDFs are "encrypted" with none.
        try:
            if reader.decrypt("") == 0:
                raise ValueError("PDF is password-protected")
        except Exception as e:
            raise ValueError(f"PDF is encrypted/unreadable: {e}") from e

    pieces: list[Piece] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception as e:  # a single bad page shouldn't kill the file
            log.warning("  page %d of %s failed: %s", i, path.name, e)
            txt = ""
        if txt.strip():
            pieces.append(Piece(page=f"p{i}", text=txt))
    return pieces


def extract_docx(path: Path) -> list[Piece]:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise RuntimeError("python-docx not installed (pip install python-docx)") from e

    d = docx.Document(str(path))
    paras = [p.text for p in d.paragraphs if p.text and p.text.strip()]
    # Include table cell text too.
    for table in d.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text and cell.text.strip():
                    paras.append(cell.text)
    text = "\n".join(paras)
    return [Piece(page="", text=text)] if text.strip() else []


def extract(path: Path) -> list[Piece]:
    ext = path.suffix.lower()
    if ext in PDF_EXTS:
        return extract_pdf(path)
    if ext in DOCX_EXTS:
        return extract_docx(path)
    if ext in TEXT_EXTS:
        return extract_text_file(path)
    raise ValueError(f"unsupported extension '{ext}'")


# ---- Chunking with overlap --------------------------------------------------
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if overlap >= size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_CHARS")
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = end - overlap
    return chunks


# ---- Local embedding via Ollama --------------------------------------------
class Embedder:
    def __init__(self, url: str, model: str):
        import urllib.request  # stdlib, no external HTTP dep needed
        self._request = urllib.request.Request
        self._urlopen = urllib.request.urlopen
        self.url = url.rstrip("/") + "/api/embeddings"
        self.model = model

    def embed(self, text: str) -> list[float]:
        import json
        body = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        req = self._request(self.url, data=body,
                            headers={"Content-Type": "application/json"})
        with self._urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        emb = payload.get("embedding")
        if not emb:
            raise RuntimeError(f"empty embedding from Ollama for model {self.model}")
        return emb


# ---- Vector store (Chroma, local persistent) --------------------------------
def open_store(db_path: Path, collection: str):
    try:
        import chromadb
    except ImportError as e:
        raise RuntimeError("chromadb not installed (pip install chromadb)") from e
    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_or_create_collection(
        name=collection, metadata={"hnsw:space": "cosine"}
    )


def iter_files(root: Path) -> Iterator[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            yield p


def file_id(path: Path, root: Path, chunk_idx: int) -> str:
    rel = path.relative_to(root).as_posix()
    h = hashlib.sha1(f"{rel}:{chunk_idx}".encode()).hexdigest()[:16]
    return f"{rel}::{chunk_idx}::{h}"


def main(argv: list[str] | None = None) -> int:
    # Force UTF-8 output so non-ASCII filenames/logs don't crash on a Windows
    # console / redirected stdout (which otherwise uses the locale code page).
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Local RAG ingest (PDF/DOCX/text).")
    ap.add_argument("folder", help="Folder to ingest (walked recursively).")
    ap.add_argument("--db", default=None,
                    help="Vector store path (default: <folder>/.vectorstore).")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    ap.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    ap.add_argument("--skip-log", default=None,
                    help="Skip log path (default: <folder>/.vectorstore/skipped.log).")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    root = Path(args.folder).expanduser().resolve()
    if not root.is_dir():
        log.error("Not a directory: %s", root)
        return 2

    db_path = Path(args.db).expanduser().resolve() if args.db else root / ".vectorstore"
    db_path.mkdir(parents=True, exist_ok=True)
    skip_log_path = Path(args.skip_log) if args.skip_log else db_path / "skipped.log"

    skipper = SkipLogger(skip_log_path)
    embedder = Embedder(args.ollama_url, args.embed_model)
    try:
        collection = open_store(db_path, args.collection)
    except RuntimeError as e:
        log.error("%s", e)
        skipper.close()
        return 3

    n_files = n_ingested = n_chunks = 0
    for path in iter_files(root):
        # Don't ingest our own vector store or skip log.
        if db_path in path.parents:
            continue
        n_files += 1
        ext = path.suffix.lower()

        if ext not in SUPPORTED:
            skipper.skip(path, f"unsupported type '{ext or 'none'}'")
            continue
        try:
            if path.stat().st_size == 0:
                skipper.skip(path, "empty file (0 bytes)")
                continue
        except OSError as e:
            skipper.skip(path, f"stat failed: {e}")
            continue

        try:
            pieces = extract(path)
        except (ValueError, RuntimeError) as e:
            skipper.skip(path, str(e))
            continue
        except Exception as e:  # noqa: BLE001 - never let one file kill the run
            skipper.skip(path, f"unexpected extract error: {e}")
            continue

        if not pieces or not any(p.text.strip() for p in pieces):
            skipper.skip(path, "no extractable text (scanned image / empty)")
            continue

        ids, docs, metas, embs = [], [], [], []
        idx = 0
        for piece in pieces:
            for chunk in chunk_text(piece.text, args.chunk_chars, args.chunk_overlap):
                try:
                    vec = embedder.embed(EMBED_DOC_PREFIX + chunk)
                except Exception as e:  # noqa: BLE001
                    skipper.skip(path, f"embedding failed at chunk {idx}: {e}")
                    ids = None
                    break
                loc = piece.page if piece.page else f"chunk{idx}"
                ids.append(file_id(path, root, idx))
                docs.append(chunk)
                metas.append({
                    "source": path.relative_to(root).as_posix(),
                    "filename": path.name,
                    "location": loc,          # "p3" or "chunk7"
                    "page": piece.page or "",
                    "chunk": idx,
                })
                embs.append(vec)
                idx += 1
            if ids is None:
                break

        if not ids:
            if idx == 0:
                skipper.skip(path, "produced 0 chunks after cleaning")
            continue

        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        n_ingested += 1
        n_chunks += len(ids)
        log.info("OK   %s  (%d chunks)", path.relative_to(root), len(ids))

    skipper.close()
    log.info("---")
    log.info("Scanned %d file(s); ingested %d; %d chunk(s); skipped %d.",
             n_files, n_ingested, n_chunks, skipper.count)
    log.info("Vector store: %s (collection '%s')", db_path, args.collection)
    log.info("Skip log:     %s", skip_log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
