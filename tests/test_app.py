import json
import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from test_document_library import MemoryVectorStore, make_pdf

APP = Path(__file__).resolve().parents[1] / "app.py"


class ScopedMemoryStore(MemoryVectorStore):
    def as_retriever(self, *, search_type, search_kwargs):
        document_ids = search_kwargs["filter"]["document_id"]["$in"]
        return RunnableLambda(
            lambda _: [chunk for chunk in self.chunks.values() if chunk.metadata["document_id"] in document_ids]
        )


class AppTests(unittest.TestCase):
    def test_library_chat_and_citations_across_reruns(self):
        cedar = make_pdf("Cedar renewal code is CEDAR-45.", with_bookmark=True)
        birch = make_pdf("Birch renewal code is BIRCH-90.")
        cedar_id = sha256(cedar).hexdigest()
        answer_requests = []

        def mock_answer(model, question, passages, *, structured):
            answer_requests.append([passage.document_id for passage in passages])
            cited = passages[0]
            yield json.dumps({"claims": [{"text": cited.text, "citations": [cited.label]}]})

        def assert_no_app_errors(app):
            self.assertFalse(app.exception, [item.message for item in app.exception])
            self.assertFalse(app.error, [item.value for item in app.error])

        def click(app, label):
            next(button for button in app.button if button.label == label).click().run()
            assert_no_app_errors(app)

        summary_model = RunnableLambda(lambda _: AIMessage(content="Cedar opening-page summary."))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
            "PDF_INTELLIGENCE_DATA_DIR": directory,
            "PDF_INTELLIGENCE_OLLAMA_URL": "http://127.0.0.1:9",
            "PDF_INTELLIGENCE_OLLAMA_MODEL": "fake-model",
            "PDF_INTELLIGENCE_ALLOW_REMOTE_OLLAMA": "false",
            "PDF_INTELLIGENCE_RERANKER_MODEL": "",
            "HF_HUB_OFFLINE": "1",
        }), patch("langchain_chroma.Chroma", return_value=ScopedMemoryStore()), patch(
            "rag_runtime.probe_ollama", return_value="ready"
        ), patch("rag_runtime.make_llm", return_value=summary_model) as make_model, patch(
            "qa.stream_answer", side_effect=mock_answer
        ):
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            assert_no_app_errors(app)
            self.assertTrue(app.chat_input[0].proto.disabled)

            app.file_uploader[0].set_value([
                ("cedar.pdf", cedar, "application/pdf"),
                ("cedar-copy.pdf", cedar, "application/pdf"),
                ("birch.pdf", birch, "application/pdf"),
            ]).run()
            click(app, "Index PDFs")
            self.assertIn("Indexed 2 PDFs.", [item.value for item in app.success])
            self.assertEqual(make_model.call_count, 0)
            self.assertTrue(any("Example heading" in item.value for item in app.markdown))

            app.button(key=f"summary_{cedar_id}").click().run()
            assert_no_app_errors(app)
            self.assertTrue(any("Cedar opening-page summary." in item.value for item in app.markdown))
            self.assertEqual(make_model.call_count, 1)

            app.radio[0].set_value("Selected documents").run()
            self.assertTrue(app.chat_input[0].proto.disabled)
            app.multiselect[0].set_value([cedar_id]).run()
            app.chat_input[0].set_value("What is the renewal code?").run()
            assert_no_app_errors(app)
            self.assertEqual(answer_requests, [[cedar_id]])
            self.assertIn("[S1](#turn-1-source-s1)", app.chat_message[-1].markdown[0].value)
            self.assertTrue(app.get("download_button"))

            app.toggle[0].set_value(True).run()
            app.slider[0].set_value(0.2).run()
            assert_no_app_errors(app)
            self.assertTrue(app.image[0].captions[0].endswith("PDF page 1"))
            self.assertIn("[S1](#turn-1-source-s1)", app.chat_message[-1].markdown[0].value)

            app.selectbox[0].set_value(cedar_id).run()
            click(app, "Delete document")
            self.assertTrue(app.chat_input[0].proto.disabled)
            self.assertEqual(app.multiselect[0].value, [])
            self.assertTrue(any("Document unavailable" in item.value for item in app.caption))
            self.assertFalse(app.image)
            click(app, "Clear conversation")
            self.assertFalse(app.chat_message)
            self.assertFalse(app.get("download_button"))


if __name__ == "__main__":
    unittest.main()
