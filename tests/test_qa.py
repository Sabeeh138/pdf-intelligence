import json
import unittest

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from chat_export import export_chat_markdown
from qa import (
    NO_EVIDENCE,
    UNCITED_ANSWER,
    Passage,
    link_citations,
    preview_answer,
    resolve_answer,
    retrieve_passages,
    standalone_question,
    stream_answer,
)


class DocumentQuestionTests(unittest.TestCase):
    def test_first_question_does_not_call_the_rewriter(self):
        self.assertEqual(standalone_question("How long is the permit valid?", [], None), "How long is the permit valid?")

    def test_follow_up_uses_recent_turns_to_build_search_question(self):
        prompts = []

        def rewrite(prompt):
            prompts.append(prompt.to_messages())
            return "How long are renewals for the Cedar permit valid?"

        turns = [{"question": "How long is the Cedar permit valid?", "answer": "30 days [S1]."}]
        actual = standalone_question("What about renewals?", turns, RunnableLambda(rewrite))

        self.assertEqual(actual, "How long are renewals for the Cedar permit valid?")
        transcript_prompt = prompts[0][-1].content
        self.assertIn("User: How long is the Cedar permit valid?", transcript_prompt)
        self.assertIn("Assistant: 30 days", transcript_prompt)
        self.assertNotIn("[S1]", transcript_prompt)
        self.assertIn("Latest question: What about renewals?", transcript_prompt)

    def test_an_answer_from_the_rewriter_is_not_used_as_a_search_query(self):
        turns = [{"question": "How long is the Cedar permit valid?", "answer": "30 days."}]
        model = RunnableLambda(lambda _: "The process includes an unsupported fee.")
        query = standalone_question("What about renewals?", turns, model)
        self.assertEqual(query, "What about renewals?\nPrevious question for context: How long is the Cedar permit valid?")

    def test_retrieval_keeps_only_passages_from_the_active_scope(self):
        queries = []

        def search(query):
            queries.append(query)
            return [
                Document(page_content="A separate policy has a 12-day term.", metadata={"document_id": "other", "page": 0}),
                Document(page_content="Cedar permit renewals are valid for 45 days.", metadata={"document_id": "cedar", "page": 1}),
            ]

        passages = retrieve_passages(RunnableLambda(search), "Cedar permit renewals", {"cedar": "Cedar.pdf"})

        self.assertEqual(queries, ["Cedar permit renewals"])
        self.assertEqual(passages, [Passage("S1", "cedar", "Cedar.pdf", 1, "Cedar permit renewals are valid for 45 days.")])

    def test_model_receives_numbered_pages_and_both_documents(self):
        passages = [
            Passage("S1", "north", "North.pdf", 1, "Renewals are valid for 45 days."),
            Passage("S2", "south", "South.pdf", 0, "Renewals are valid for 90 days."),
        ]

        def answer(prompt, format):
            text = prompt.to_messages()[-1].content
            self.assertIn("[S1] North.pdf (PDF page 2)\nRenewals are valid for 45 days.", text)
            self.assertIn("[S2] South.pdf (PDF page 1)\nRenewals are valid for 90 days.", text)
            citation_values = format["properties"]["claims"]["items"]["properties"]["citations"]["items"]["enum"]
            self.assertEqual(citation_values, ["S1", "S2"])
            return json.dumps({"claims": [
                {"text": "North is 45 days.", "citations": ["S1"]},
                {"text": "South is 90 days.", "citations": ["S2"]},
            ]})

        result = "".join(stream_answer(RunnableLambda(answer), "Compare renewal durations.", passages))
        self.assertEqual(resolve_answer(result, passages)[0], "North is 45 days. [S1]\n\nSouth is 90 days. [S2]")

    def test_citation_links_resolve_to_exact_passages_for_each_turn(self):
        passages = [
            Passage("S1", "north", "North.pdf", 1, "North passage."),
            Passage("S2", "south", "South.pdf", 0, "South passage."),
            Passage("S3", "other", "Other.pdf", 7, "Uncited passage."),
        ]
        draft = json.dumps({"claims": [{"text": "Both policies mention renewals.", "citations": ["S2", "S1"]}]})
        answer, sources = resolve_answer(draft, passages)

        self.assertEqual([source["label"] for source in sources], ["S2", "S1"])
        self.assertEqual([source["page"] + 1 for source in sources], [1, 2])
        self.assertEqual(
            link_citations(answer, sources, 2),
            "Both policies mention renewals. [S2](#turn-3-source-s2) [S1](#turn-3-source-s1)",
        )

    def test_unsupported_and_missing_citations_do_not_create_source_cards(self):
        passages = [Passage("S1", "cedar", "Cedar.pdf", 0, "The duration is 45 days.")]
        self.assertEqual(resolve_answer('{"claims":[]}', passages), (NO_EVIDENCE, []))
        self.assertEqual(resolve_answer("", []), (NO_EVIDENCE, []))
        for labels in ([], ["S1", "S99"]):
            draft = json.dumps({"claims": [{"text": "45 days", "citations": labels}]})
            self.assertEqual(resolve_answer(draft, passages), (UNCITED_ANSWER, []))

    def test_streaming_preview_can_show_text_without_publishing_a_partial_answer(self):
        passages = [Passage("S1", "cedar", "Cedar.pdf", 0, "The duration is 45 days.")]
        incomplete = '{"claims":[{"text":"Renewals last 45 days."'
        self.assertEqual(preview_answer(incomplete), "Renewals last 45 days.")
        self.assertEqual(resolve_answer(incomplete, passages), (UNCITED_ANSWER, []))

    def test_plain_text_model_resolves_valid_tags_and_rejects_fabricated_ones(self):
        passages = [Passage("S1", "cedar", "Cedar.pdf", 0, "The duration is 45 days.")]
        self.assertEqual(resolve_answer("NOT_FOUND", passages, structured=False), (NO_EVIDENCE, []))
        self.assertEqual(resolve_answer("45 days [s1].", passages, structured=False)[0], "45 days [S1].")
        self.assertEqual(resolve_answer("45 days [S99].", passages, structured=False), (UNCITED_ANSWER, []))

    def test_export_retains_source_page_numbers_and_marks_deleted_documents(self):
        passages = [Passage("S1", "cedar", "Cedar.pdf", 1, "The duration is 45 days.")]
        answer, sources = resolve_answer("45 days [S1].", passages, structured=False)
        exported = export_chat_markdown([{"question": "Duration?", "answer": answer, "sources": sources}], set())
        self.assertIn("45 days [S1].", exported)
        self.assertIn("S1 · Cedar.pdf · PDF page 2 · Document unavailable", exported)


if __name__ == "__main__":
    unittest.main()
