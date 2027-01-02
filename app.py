import logging
import time
from collections import Counter
from hashlib import sha256

import httpx
import pymupdf
import streamlit as st
from chromadb.config import Settings as ChromaSettings
from filelock import Timeout
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from ollama import ResponseError

from chat_export import export_chat_markdown
from document_library import DocumentLibrary, LibraryError
from qa import link_citations, preview_answer, resolve_answer, retrieve_passages, source_anchor, standalone_question, stream_answer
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

logger = logging.getLogger(__name__)


def render_page_as_image(file_path, page_number):
    with pymupdf.open(file_path) as doc:
        return doc.load_page(page_number).get_pixmap(dpi=150).tobytes()


def generate_summary(text, settings):
    prompt = ChatPromptTemplate.from_template(
        "Summarize the following opening pages in three concise bullet points.\n\n{document_text}"
    )
    chain = prompt | make_llm(settings, temperature=0.2, num_predict=180)
    return chain.invoke({"document_text": text}).content


@st.cache_resource
def get_embeddings(model_name):
    return HuggingFaceEmbeddings(model_name=model_name)


class LazyEmbeddings(Embeddings):
    """Load the embedding model on the first index or search operation."""

    def __init__(self, model_name):
        self.model_name = model_name

    def embed_documents(self, texts):
        return get_embeddings(self.model_name).embed_documents(texts)

    def embed_query(self, text):
        return get_embeddings(self.model_name).embed_query(text)


@st.cache_resource
def get_reranker(model_name):
    return load_reranker(model_name)


@st.cache_resource
def get_library(data_dir, embedding_model):
    model_key = sha256(embedding_model.encode()).hexdigest()[:16]
    root = data_dir / "libraries" / model_key
    vectorstore = Chroma(
        persist_directory=str(root / "chroma"),
        embedding_function=LazyEmbeddings(embedding_model),
        client_settings=ChromaSettings(anonymized_telemetry=False),
    )
    library = DocumentLibrary(root, vectorstore)
    library.recover_pending()
    return library


@st.cache_data(ttl=10, show_spinner=False)
def check_ollama(url, model):
    return probe_ollama(url, model)


st.set_page_config(page_title="PDF Intelligence", page_icon="📄", layout="wide", initial_sidebar_state="expanded")

try:
    settings = Settings.load()
except ValueError as error:
    st.error(f"Configuration error. {error}")
    st.stop()

library = get_library(settings.data_dir, settings.embedding_model)
documents = {document.id: document for document in library.list_documents()}
ollama_status = check_ollama(settings.ollama_url, settings.ollama_model)
ollama_ready = ollama_status == "ready"

st.session_state.setdefault("chat_turns", [])
st.session_state.setdefault("upload_version", 0)
st.session_state["selected_doc_ids"] = [
    document_id for document_id in st.session_state.get("selected_doc_ids", []) if document_id in documents
]
if st.session_state.get("delete_doc_id") not in documents:
    st.session_state.pop("delete_doc_id", None)

filename_counts = Counter(document.filename for document in documents.values())


def document_label(document_id):
    filename = documents[document_id].filename
    return f"{filename} ({document_id[:8]})" if filename_counts[filename] > 1 else filename


def index_uploads(uploaded_files):
    count = 0
    messages = []
    with st.status("Indexing PDFs. The first run may download the embedding model.", expanded=False) as progress:
        for position, uploaded_file in enumerate(uploaded_files, start=1):
            name = uploaded_file.name
            progress.update(label=f"Indexing file {position} of {len(uploaded_files)}")
            try:
                result = library.index(name, uploaded_file.getvalue())
            except LibraryError as error:
                messages.append(("warning", f"{name}. {error}"))
                continue
            except Timeout:
                messages.append(("warning", f"{name}. The library is busy. Try again shortly."))
                continue
            except Exception:
                logger.exception("Unexpected library error while adding a PDF")
                messages.append(("warning", f"{name}. Indexing failed. Check the local logs and try again."))
                continue

            if result.added:
                count += 1
            else:
                messages.append(("warning", f"{name} is already indexed as {result.document.filename}."))

    if count == 1:
        messages.insert(0, ("success", "Indexed 1 PDF."))
    elif count:
        messages.insert(0, ("success", f"Indexed {count} PDFs."))
    return messages


with st.sidebar:
    st.header("PDF Intelligence", anchor=False)
    st.subheader("Library", anchor=False, divider="gray")
    uploaded_files = st.file_uploader(
        "Add PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploads_{st.session_state.upload_version}",
    )
    if st.button("Index PDFs", type="primary", width="stretch", disabled=not uploaded_files):
        st.session_state.library_messages = index_uploads(uploaded_files)
        st.session_state.upload_version += 1
        st.rerun()

    for status, message in st.session_state.pop("library_messages", []):
        if status == "success":
            st.success(message)
        else:
            st.warning(message)

    selected_ids = []
    selection_mode = "All documents"
    if documents:
        selection_mode = st.radio("Search in", ["All documents", "Selected documents"])
        if selection_mode == "Selected documents":
            selected_ids = st.multiselect(
                "Select documents",
                options=list(documents),
                format_func=document_label,
                key="selected_doc_ids",
            )

        for document in documents.values():
            with st.expander(document_label(document.id)):
                pages = "page" if document.page_count == 1 else "pages"
                st.caption(f"{document.page_count} {pages} · {document.chunk_count} indexed passages")
                if document.summary:
                    st.caption("Opening-page summary")
                    st.write(document.summary)
                elif st.button("Summarize opening pages", key=f"summary_{document.id}", disabled=not ollama_ready):
                    try:
                        with st.spinner("Reading the opening pages..."):
                            text = library.opening_text(document.id)
                            summary = generate_summary(text, settings) if text else ""
                            if summary.strip():
                                library.store_summary(document.id, summary.strip())
                    except Exception:
                        logger.exception("Could not generate a document summary")
                        st.warning("The summary is unavailable. You can try again.")
                    else:
                        if summary.strip():
                            st.rerun()
                        else:
                            st.info("No summary was returned for the opening pages.")
                if document.bookmarks:
                    st.caption("Bookmarks")
                    st.write(document.bookmarks)

        with st.expander("Manage library"):
            delete_id = st.selectbox(
                "Document to delete",
                list(documents),
                format_func=document_label,
                key="delete_doc_id",
            )
            if st.button("Delete document", width="stretch"):
                name = document_label(delete_id)
                try:
                    removed = library.delete(delete_id)
                except LibraryError as error:
                    st.session_state.library_messages = [("warning", f"{name}. {error}")]
                except Timeout:
                    st.session_state.library_messages = [("warning", "The library is busy. Try deleting again shortly.")]
                except Exception:
                    logger.exception("Unexpected library error while deleting a PDF")
                    st.session_state.library_messages = [("warning", f"{name}. Deletion failed. Check the local logs.")]
                else:
                    if removed:
                        st.session_state.library_messages = [("success", f"Deleted {name}.")]
                st.session_state.upload_version += 1
                st.rerun()

    if library.pending_count():
        st.warning("Documents with pending changes are excluded from search.")
        if st.button("Retry cleanup", width="stretch"):
            try:
                library.recover_pending()
            except Timeout:
                st.warning("The library is busy. Try again after indexing completes.")
            else:
                st.rerun()

    with st.expander("Advanced settings"):
        temperature = st.slider("Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.05)
        top_p = st.slider("Top-p", 0.0, 1.0, DEFAULT_TOP_P, 0.05)
        max_tokens = st.slider("Max tokens", 64, 1024, DEFAULT_MAX_TOKENS, 32)
        st.caption(f"Model · {settings.ollama_model}")
        st.caption(f"Reranker · {settings.reranker_model or 'Off'}")


scope = tuple(sorted(selected_ids if selection_mode == "Selected documents" else documents))
turns = st.session_state.chat_turns

title_column, actions_column = st.columns([4, 1], vertical_alignment="center")
with title_column:
    st.title("Chat with your PDFs", anchor=False)
with actions_column:
    with st.popover("Chat actions", width="stretch", disabled=not (turns or st.session_state.get("pending_chat"))):
        if st.button("Clear conversation", width="stretch"):
            turns.clear()
            st.session_state["chat_start"] = 0
            st.session_state.pop("pending_chat", None)
            st.rerun()

        if turns:
            st.download_button(
                "Download Markdown",
                data=export_chat_markdown(turns, documents.keys()),
                file_name=f"chat_export_{int(time.time())}.md",
                mime="text/markdown",
                width="stretch",
                on_click="ignore",
            )

if settings.remote_ollama:
    st.warning("Remote inference is enabled. The configured Ollama service can receive questions and document excerpts.")
if ollama_status == "unreachable":
    st.warning(f"Cannot reach Ollama at {settings.ollama_url}. Start the Ollama app or run `ollama serve`.")
elif ollama_status == "missing_model":
    st.warning(f"Ollama is running. Install the configured model with `ollama pull {settings.ollama_model}`.")

if not ollama_ready:
    st.button("Check Ollama again", on_click=check_ollama.clear)

if not documents:
    with st.container(border=True):
        st.subheader("Start with a PDF", anchor=False)
        st.write("Add files in the Library and select **Index PDFs**. Once they’re ready, ask a question here.")
elif not scope:
    st.info("Select a document in the Library to ask a question.")
else:
    coverage = "selected" if selection_mode == "Selected documents" else "indexed"
    unit = "PDF" if len(scope) == 1 else "PDFs"
    st.caption(f"Searching {len(scope)} {coverage} {unit}")


def render_sources(sources, turn_index):
    if not sources:
        return

    st.caption("Sources")
    for index, source in enumerate(sources):
        document_id = source["document_id"]
        pdf_page = source["page"] + 1
        label = source.get("label")
        prefix = f"{label} · " if label else ""
        if label:
            st.html(f'<span id="{source_anchor(turn_index, label)}"></span>')

        with st.container(border=True):
            if document_id not in documents or source["excerpt"] is None:
                source["excerpt"] = None
                st.caption(f"{prefix}{source['filename']} · PDF page {pdf_page} · Document unavailable")
                continue

            filename = document_label(document_id)
            st.text(f"{prefix}{filename} · PDF page {pdf_page}")
            st.text(source["excerpt"])
            if st.toggle(f"Preview PDF page {pdf_page}", key=f"preview_{turn_index}_{index}"):
                try:
                    image = render_page_as_image(library.pdf_path(document_id), source["page"])
                except (OSError, RuntimeError, ValueError):
                    st.warning("This PDF page is unavailable.")
                else:
                    st.image(image, caption=f"{filename} · PDF page {pdf_page}", width=650)


context_scope = (str(library.root), scope)
if st.session_state.get("chat_scope") != context_scope:
    st.session_state["chat_scope"] = context_scope
    st.session_state["chat_start"] = len(turns)
    st.session_state.pop("pending_chat", None)

for turn_index, turn in enumerate(turns):
    with st.chat_message("human"):
        st.markdown(turn["question"])
    with st.chat_message("ai"):
        st.markdown(link_citations(turn["answer"], turn["sources"], turn_index))
        if turn.get("elapsed") is not None and turn["sources"]:
            st.caption(f"Answered in {turn['elapsed']:.2f}s")
        render_sources(turn["sources"], turn_index)

can_ask = bool(ollama_ready and scope)
pending = st.session_state.get("pending_chat")
retry = False
if pending:
    st.warning(pending["message"])
    retry = st.button("Retry question", disabled=not can_ask)

question = st.chat_input("Ask about your PDFs", disabled=not can_ask)
if retry:
    question = pending["question"]

if question and can_ask:
    active_document_ids = {document.id for document in library.list_documents()}
    if not set(scope).issubset(active_document_ids):
        st.rerun()

    st.session_state["pending_chat"] = {
        "question": question,
        "message": "The previous answer did not finish. You can retry your question.",
    }
    with st.chat_message("human"):
        st.markdown(question)

    with st.chat_message("ai"):
        start_time = time.perf_counter()
        structured = not settings.ollama_model.lower().endswith((":cloud", "-cloud"))
        try:
            with st.spinner("Finding relevant PDF pages..."):
                history = turns[st.session_state["chat_start"]:]
                search_question = question
                if history:
                    rewrite_model = make_llm(settings, temperature=0, num_predict=REWRITE_MAX_TOKENS)
                    search_question = standalone_question(question, history, rewrite_model)
                filenames = {document_id: document_label(document_id) for document_id in scope}
                reranker = get_reranker(settings.reranker_model) if settings.reranker_model else None
                retriever = create_retriever(library.vectorstore, scope, reranker)
                passages = retrieve_passages(retriever, search_question, filenames)

            draft = ""
            if passages:
                answer_model = make_llm(settings, temperature=temperature, top_p=top_p, num_predict=max_tokens)
                answer_placeholder = st.empty()
                previous_preview = ""
                with st.spinner("Writing a cited answer..."):
                    for text in stream_answer(answer_model, search_question, passages, structured=structured):
                        draft += text
                        preview = preview_answer(draft, structured=structured)
                        if preview and preview != previous_preview:
                            answer_placeholder.markdown(preview)
                            previous_preview = preview
        except (ConnectionError, httpx.HTTPError, ResponseError):
            check_ollama.clear()
            st.session_state.pending_chat["message"] = "Ollama could not finish the answer. Check the local model."
            st.rerun()
        except Exception:
            logger.exception("Could not complete the document question")
            st.session_state.pending_chat["message"] = "Could not complete the document search. Check the local logs."
            st.rerun()

        if passages and not draft.strip():
            st.session_state.pending_chat["message"] = "Ollama returned an empty answer. You can retry."
            st.rerun()

        answer, sources = resolve_answer(draft, passages, structured=structured)
        turns.append({
            "question": question,
            "answer": answer,
            "sources": sources,
            "elapsed": time.perf_counter() - start_time,
        })
        st.session_state.pop("pending_chat", None)
        st.rerun()
