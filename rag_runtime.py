"""Model setup and scoped retrieval shared by the app and its benchmark."""

import httpx
from langchain_ollama import ChatOllama

DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_TOKENS = 512
REWRITE_MAX_TOKENS = 128
EVIDENCE_LIMIT = 4


def make_llm(settings, **options):
    return ChatOllama(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        client_kwargs={"timeout": 120.0, "trust_env": False, "follow_redirects": False},
        **options,
    )


def probe_ollama(url, model):
    try:
        with httpx.Client(timeout=3, trust_env=False, follow_redirects=False) as client:
            response = client.get(f"{url}/api/tags")
            response.raise_for_status()
            names = {entry["name"] for entry in response.json()["models"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return "unreachable"
    model_name = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    return "ready" if model_name in names else "missing_model"


def load_reranker(model_name):
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder

    return CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name=model_name), top_n=EVIDENCE_LIMIT)


def create_retriever(vectorstore, document_ids, reranker=None):
    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 20 if reranker else EVIDENCE_LIMIT,
            "fetch_k": 30,
            "lambda_mult": 0.5,
            "filter": {"document_id": {"$in": list(document_ids)}},
        },
    )
    if not reranker:
        return base_retriever

    from langchain_classic.retrievers import ContextualCompressionRetriever

    return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)
