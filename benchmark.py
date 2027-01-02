"""Evaluate the app's PDF question-answering pipeline on synthetic policies."""

import argparse
import json
import platform
import re
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from document_library import DocumentLibrary
from qa import CITATIONS, NO_EVIDENCE, preview_answer, resolve_answer, retrieve_passages, standalone_question, stream_answer
from rag_runtime import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    REWRITE_MAX_TOKENS,
    create_retriever,
    load_reranker,
    make_llm,
    probe_ollama,
)
from settings import Settings

EXAMPLES = Path(__file__).resolve().parent / "examples"
BENCHMARK_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def evaluate_case(case, vectorstore, documents, answer_model, rewrite_model, reranker):
    scoped_documents = [documents[filename] for filename in case["scope"]]
    filenames = {document.id: document.filename for document in scoped_documents}
    retriever = create_retriever(vectorstore, filenames, reranker=reranker)

    start = perf_counter()
    query = standalone_question(case["question"], case.get("history", []), rewrite_model)
    passages = retrieve_passages(retriever, query, filenames)
    draft = ""
    first_text = None
    if passages:
        for chunk in stream_answer(answer_model, query, passages):
            draft += chunk
            if first_text is None and preview_answer(draft):
                first_text = perf_counter() - start
    answer, sources = resolve_answer(draft, passages)
    total = perf_counter() - start

    expected = case["expected"]
    gold_pages = {(fact["pdf"], fact["page"]) for fact in expected}
    retrieved_pages = {(passage.filename, passage.page + 1) for passage in passages}
    cited_pages = {source["label"]: (source["filename"], source["page"] + 1) for source in sources}
    paragraphs = [
        (paragraph, {cited_pages[label] for label in CITATIONS.findall(paragraph) if label in cited_pages})
        for paragraph in answer.split("\n\n")
    ]
    matched_facts = [
        any((fact["pdf"], fact["page"]) in pages and re.search(fact["pattern"], text, re.IGNORECASE)
            for text, pages in paragraphs)
        for fact in expected
    ]
    return {
        "id": case["id"],
        "question": case["question"],
        "query": query,
        "scope": case["scope"],
        "answer": answer,
        "sources": sources,
        "retrieved": [passage.source_card() for passage in passages],
        "gold_pages_found": len(gold_pages & retrieved_pages),
        "gold_pages_expected": len(gold_pages),
        "citations_on_expected_pages": sum(page in gold_pages for page in cited_pages.values()),
        "citations_total": len(sources),
        "matched_facts": matched_facts,
        "passed": all(matched_facts) if expected else answer == NO_EVIDENCE,
        "false_answer_on_unanswerable_case": not expected and answer != NO_EVIDENCE and bool(sources),
        "first_answer_seconds": first_text if first_text is not None else total,
        "total_seconds": total,
    }


def summarize(results):
    timings = [result["total_seconds"] for result in results]
    return {
        "passed": sum(result["passed"] for result in results),
        "cases": len(results),
        "gold_pages_found": sum(result["gold_pages_found"] for result in results),
        "gold_pages_expected": sum(result["gold_pages_expected"] for result in results),
        "citations_on_expected_pages": sum(result["citations_on_expected_pages"] for result in results),
        "citations_total": sum(result["citations_total"] for result in results),
        "false_answers_on_unanswerable_cases": sum(result["false_answer_on_unanswerable_case"] for result in results),
        "median_first_answer_seconds": statistics.median(result["first_answer_seconds"] for result in results),
        "median_total_seconds": statistics.median(timings),
        "maximum_total_seconds": max(timings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "rerank", "both"), default="both")
    parser.add_argument("--reranker", default=BENCHMARK_RERANKER)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    settings = Settings.load()
    if settings.remote_ollama:
        parser.error("Run the benchmark against a loopback Ollama server and a local model.")
    if probe_ollama(settings.ollama_url, settings.ollama_model) != "ready":
        parser.error(f"Start Ollama and install {settings.ollama_model} before running the benchmark.")

    with httpx.Client(timeout=3, trust_env=False) as client:
        server_version = client.get(f"{settings.ollama_url}/api/version").raise_for_status().json()["version"]
    print(f"Ollama {server_version}, {settings.ollama_model}, {settings.embedding_model}", flush=True)
    cases = json.loads((EXAMPLES / "evaluation_cases.json").read_text(encoding="utf-8"))
    answer_model = make_llm(
        settings, temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P, num_predict=DEFAULT_MAX_TOKENS
    )
    rewrite_model = make_llm(settings, temperature=0, num_predict=REWRITE_MAX_TOKENS)
    vectorstore = Chroma(
        collection_name="permit_evaluation",
        embedding_function=HuggingFaceEmbeddings(model_name=settings.embedding_model),
        client_settings=ChromaSettings(anonymized_telemetry=False),
    )
    modes = ("baseline", "rerank") if args.mode == "both" else (args.mode,)
    report = {
        "environment": {
            "system": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "ollama": server_version,
            "chat_model": settings.ollama_model,
            "embedding_model": settings.embedding_model,
            "reranker": args.reranker if "rerank" in modes else None,
            "temperature": DEFAULT_TEMPERATURE,
            "top_p": DEFAULT_TOP_P,
            "max_tokens": DEFAULT_MAX_TOKENS,
        },
        "modes": {},
    }
    with TemporaryDirectory(prefix="pdf-intelligence-eval-") as directory:
        library = DocumentLibrary(Path(directory), vectorstore)
        documents = {}
        for filename in sorted({filename for case in cases for filename in case["scope"]}):
            documents[filename] = library.index(filename, (EXAMPLES / filename).read_bytes()).document

        rerankers = {mode: load_reranker(args.reranker) if mode == "rerank" else None for mode in modes}
        warmup = {
            "id": "warm-up",
            "question": "What are these PDF policies about?",
            "scope": list(documents),
            "expected": [],
        }
        for reranker in rerankers.values():
            evaluate_case(warmup, vectorstore, documents, answer_model, rewrite_model, reranker)

        mode_results = {mode: [] for mode in modes}
        for index, case in enumerate(cases):
            # Alternate which mode runs first to balance warm-state and prompt-cache effects.
            order = modes if index % 2 == 0 else modes[::-1]
            for mode in order:
                result = evaluate_case(case, vectorstore, documents, answer_model, rewrite_model, rerankers[mode])
                mode_results[mode].append(result)
                outcome = "pass" if result["passed"] else "review"
                print(f"{mode:8} {case['id']:24} {outcome:6} {result['total_seconds']:.2f}s", flush=True)

        for mode, results in mode_results.items():
            summary = summarize(results)
            report["modes"][mode] = {"summary": summary, "cases": results}
            print(f"{mode}\n{json.dumps(summary, indent=2)}", flush=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
