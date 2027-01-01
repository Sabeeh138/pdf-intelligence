import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from document_library import DocumentLibrary, LibraryError


def make_pdf(*pages, encrypted=False, with_bookmark=False):
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        if with_bookmark:
            pdf.set_toc([[1, "Example heading", 1]])
        if encrypted:
            return pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="fixture-owner",
                user_pw="fixture-reader",
            )
        return pdf.tobytes()


class MemoryVectorStore:
    def __init__(self):
        self.chunks = {}
        self.adds = 0
        self.fail_add = False
        self.fail_delete = False

    def add_documents(self, chunks, *, ids):
        self.adds += 1
        for chunk_id, chunk in zip(ids, chunks, strict=True):
            self.chunks[chunk_id] = chunk
            if self.fail_add:
                raise RuntimeError("Simulated failure after the first vector write.")

    def get(self, *, where, include):
        document_id = where["document_id"]
        return {"ids": [key for key, chunk in self.chunks.items() if chunk.metadata["document_id"] == document_id]}

    def delete(self, *, ids):
        if self.fail_delete:
            raise RuntimeError("Simulated vector deletion failure.")
        for chunk_id in ids:
            self.chunks.pop(chunk_id)


class DocumentLibraryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.vectors = MemoryVectorStore()
        self.library = DocumentLibrary(self.root, self.vectors)

    def test_contents_identify_documents_independently_of_filename(self):
        original = make_pdf("First page", "Second page", with_bookmark=True)
        first = self.library.index("shared.pdf", original)
        duplicate = self.library.index("renamed.pdf", original)
        second = self.library.index("shared.pdf", make_pdf("Different content"))

        self.assertFalse(duplicate.added)
        self.assertEqual(first.document, duplicate.document)
        self.assertNotEqual(first.document.id, second.document.id)
        self.assertEqual(self.vectors.adds, 2)
        self.assertEqual(first.document.id, sha256(original).hexdigest())
        self.assertEqual(self.library.pdf_path(first.document.id).read_bytes(), original)
        self.assertEqual(first.document.bookmarks, "- Example heading (p. 1)")
        self.assertIn(f"{first.document.id}:0:0", self.vectors.chunks)
        self.assertIn(f"{first.document.id}:1:0", self.vectors.chunks)

    def test_failed_index_rolls_back_partial_vectors_and_can_be_retried(self):
        content = make_pdf("A PDF with a transient failure", "A second page")
        document_id = sha256(content).hexdigest()
        self.vectors.fail_add = True
        with self.assertLogs("document_library", level="ERROR"), self.assertRaisesRegex(LibraryError, "try again"):
            self.library.index("retry.pdf", content)

        self.assertEqual(self.library.list_documents(), [])
        self.assertEqual(self.library.pending_count(), 0)
        self.assertFalse(self.library.pdf_path(document_id).exists())
        self.assertFalse(self.vectors.chunks)
        self.vectors.fail_add = False
        result = self.library.index("retry.pdf", content)
        self.assertTrue(result.added)
        self.assertEqual(result.document.id, document_id)
        self.assertEqual(len(self.vectors.chunks), 2)

    def test_retry_recovers_pending_add_before_indexing_again(self):
        content = make_pdf("An interrupted upload", "Another page")
        self.vectors.fail_add = True
        self.vectors.fail_delete = True
        with self.assertLogs("document_library", level="ERROR"), self.assertRaisesRegex(LibraryError, "cleanup"):
            self.library.index("interrupted.pdf", content)
        self.assertEqual(self.library.list_documents(), [])
        self.assertEqual(self.library.pending_count(), 1)

        self.vectors.fail_add = False
        self.vectors.fail_delete = False
        result = self.library.index("interrupted.pdf", content)
        self.assertTrue(result.added)
        self.assertEqual(self.library.pending_count(), 0)
        self.assertEqual(len(self.vectors.chunks), 2)

    def test_interrupted_delete_hides_and_then_removes_document_on_reopen(self):
        result = self.library.index("delete.pdf", make_pdf("Content to remove", with_bookmark=True))
        document_id = result.document.id
        self.library.store_summary(document_id, "Stored summary")
        self.assertEqual(self.library.list_documents()[0].summary, "Stored summary")
        self.vectors.fail_delete = True

        with self.assertLogs("document_library", level="ERROR"), self.assertRaisesRegex(LibraryError, "cleanup"):
            self.library.delete(document_id)
        self.assertEqual(self.library.list_documents(), [])
        self.assertEqual(self.library.pending_count(), 1)

        self.vectors.fail_delete = False
        reopened = DocumentLibrary(self.root, self.vectors)
        reopened.recover_pending()
        self.assertEqual(reopened.pending_count(), 0)
        self.assertEqual(reopened.list_documents(), [])
        self.assertFalse(reopened.pdf_path(document_id).exists())
        self.assertFalse(self.vectors.chunks)
        self.assertFalse(reopened.delete(document_id))

    def test_concurrent_duplicate_uploads_only_write_once(self):
        content = make_pdf("Concurrent case")
        second_library = DocumentLibrary(self.root, self.vectors)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(library.index, filename, content)
                for library, filename in [(self.library, "first.pdf"), (second_library, "second.pdf")]
            ]
            results = [job.result() for job in jobs]

        self.assertEqual(sum(result.added for result in results), 1)
        self.assertEqual(self.vectors.adds, 1)
        self.assertEqual(len(self.library.list_documents()), 1)

    def test_invalid_pdfs_are_rejected_before_any_library_writes(self):
        cases = [
            (b"", "empty"),
            (b"%PDF-1.7\ninvalid", "damaged"),
            (make_pdf("Private text", encrypted=True), "encrypted"),
            (make_pdf(""), "no extractable text"),
        ]
        for contents, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(LibraryError, error):
                self.library.index("invalid.pdf", contents)
        with patch("document_library.MAX_UPLOAD_BYTES", 1), self.assertRaisesRegex(LibraryError, "exceeds"):
            self.library.index("big.pdf", b"two bytes or more")

        self.assertEqual(self.library.list_documents(), [])
        self.assertEqual(self.library.pending_count(), 0)
        self.assertFalse((self.root / "uploads").exists())
        self.assertEqual(self.vectors.adds, 0)


if __name__ == "__main__":
    unittest.main()
