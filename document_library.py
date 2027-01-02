"""Persistent local PDF catalog and index lifecycle."""

import logging
import re
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf
from filelock import FileLock
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
logger = logging.getLogger(__name__)


class LibraryError(Exception):
    """A document could not be added to or removed from the library."""


@dataclass(frozen=True)
class LibraryDocument:
    id: str
    filename: str
    page_count: int
    chunk_count: int
    bookmarks: str
    summary: str = ""


@dataclass(frozen=True)
class IndexResult:
    document: LibraryDocument
    added: bool


class DocumentLibrary:
    def __init__(self, root: Path, vectorstore):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog_path = root / "catalog.sqlite3"
        self.vectorstore = vectorstore
        self._write_lock = FileLock(root / "library.lock", timeout=30)
        with self._write_lock, self._catalog() as catalog:
            catalog.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    bookmarks TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('adding', 'ready', 'deleting'))
                )
                """
            )

    @contextmanager
    def _catalog(self):
        connection = sqlite3.connect(self.catalog_path)
        connection.row_factory = sqlite3.Row
        with closing(connection), connection:
            yield connection

    @staticmethod
    def _document(row):
        return LibraryDocument(
            id=row["id"],
            filename=row["filename"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            bookmarks=row["bookmarks"],
            summary=row["summary"],
        )

    def list_documents(self) -> list[LibraryDocument]:
        with self._catalog() as catalog:
            rows = catalog.execute(
                "SELECT * FROM documents WHERE status = 'ready' ORDER BY filename COLLATE NOCASE, id"
            ).fetchall()
        return [self._document(row) for row in rows]

    def pending_count(self) -> int:
        with self._catalog() as catalog:
            return catalog.execute("SELECT COUNT(*) FROM documents WHERE status != 'ready'").fetchone()[0]

    def _find(self, document_id: str):
        with self._catalog() as catalog:
            return catalog.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()

    def pdf_path(self, document_id: str) -> Path:
        if re.fullmatch(r"[0-9a-f]{64}", document_id) is None:
            raise ValueError("Invalid document ID.")
        return self.root / "uploads" / f"{document_id}.pdf"

    def index(self, filename: str, content: bytes) -> IndexResult:
        if not content:
            raise LibraryError("The file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise LibraryError(f"The file exceeds the {MAX_UPLOAD_MB} MB limit.")

        document_id = sha256(content).hexdigest()
        with self._write_lock:
            existing = self._find(document_id)
            if existing is not None:
                if existing["status"] == "ready":
                    return IndexResult(self._document(existing), added=False)
                self._finish_removal(document_id)

            document, chunks = self._read_pdf(filename, content, document_id)
            with self._catalog() as catalog:
                catalog.execute(
                    """
                    INSERT INTO documents (id, filename, page_count, chunk_count, bookmarks, summary, status)
                    VALUES (?, ?, ?, ?, ?, '', 'adding')
                    """,
                    (document.id, document.filename, document.page_count, document.chunk_count, document.bookmarks),
                )

            try:
                path = self.pdf_path(document_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                page_counts = Counter()
                chunk_ids = []
                for chunk in chunks:
                    page = chunk.metadata["page"]
                    chunk_ids.append(f"{document_id}:{page}:{page_counts[page]}")
                    page_counts[page] += 1
                self.vectorstore.add_documents(chunks, ids=chunk_ids)
                with self._catalog() as catalog:
                    catalog.execute("UPDATE documents SET status = 'ready' WHERE id = ?", (document_id,))
            except Exception:
                logger.exception("Indexing failed for %s", document_id)
                self._finish_removal(document_id)
                raise LibraryError("Indexing failed. Check the local logs and try again.") from None

        return IndexResult(document, added=True)

    @staticmethod
    def _read_pdf(filename: str, content: bytes, document_id: str):
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if not pdf.is_pdf:
                    raise LibraryError("This file is not a PDF.")
                if pdf.needs_pass or (pdf.metadata or {}).get("encryption"):
                    raise LibraryError("The PDF is encrypted. Upload an unlocked copy.")
                page_count = pdf.page_count
                if not page_count:
                    raise LibraryError("The PDF has no pages.")
                texts = [page.get_text(sort=True).strip() for page in pdf]
                bookmarks = pdf.get_toc()
        except (RuntimeError, ValueError) as error:
            raise LibraryError("The PDF is damaged or unreadable.") from error

        if not any(texts):
            raise LibraryError("The PDF has no extractable text. Upload a text-based or OCR-processed copy.")

        pages = [
            Document(page_content=text, metadata={"document_id": document_id, "page": page})
            for page, text in enumerate(texts)
            if text
        ]
        chunks = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=150).split_documents(pages)
        outline = "\n".join(f"{'  ' * (level - 1)}- {title} (p. {page})" for level, title, page in bookmarks)
        document = LibraryDocument(document_id, filename, page_count, len(chunks), outline)
        return document, chunks

    def opening_text(self, document_id: str) -> str:
        with self._write_lock:
            record = self._find(document_id)
            if record is None or record["status"] != "ready":
                raise LibraryError("This document is no longer in the library.")
            with pymupdf.open(self.pdf_path(document_id)) as pdf:
                opening_pages = pdf.pages(0, min(3, pdf.page_count))
                return "\n\n".join(page.get_text(sort=True) for page in opening_pages)[:4000].strip()

    def store_summary(self, document_id: str, summary: str) -> None:
        with self._write_lock, self._catalog() as catalog:
            catalog.execute(
                "UPDATE documents SET summary = ? WHERE id = ? AND status = 'ready'",
                (summary, document_id),
            )

    def delete(self, document_id: str) -> bool:
        with self._write_lock:
            with self._catalog() as catalog:
                result = catalog.execute("UPDATE documents SET status = 'deleting' WHERE id = ?", (document_id,))
            if not result.rowcount:
                return False
            self._finish_removal(document_id)
            return True

    def recover_pending(self) -> None:
        with self._write_lock:
            with self._catalog() as catalog:
                rows = catalog.execute("SELECT id FROM documents WHERE status != 'ready'").fetchall()
            for row in rows:
                try:
                    self._finish_removal(row["id"])
                except LibraryError:
                    # Keep the catalog marker so a later startup or retry can finish cleanup.
                    continue

    def _finish_removal(self, document_id: str) -> None:
        try:
            ids = self.vectorstore.get(where={"document_id": document_id}, include=[])["ids"]
            if ids:
                self.vectorstore.delete(ids=ids)
            self.pdf_path(document_id).unlink(missing_ok=True)
            with self._catalog() as catalog:
                catalog.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        except Exception as error:
            logger.exception("Cleanup failed for %s", document_id)
            raise LibraryError("The document is unavailable while cleanup is pending. Retry cleanup in the Library.") from error
