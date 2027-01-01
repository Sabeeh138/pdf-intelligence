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
from langchain_ollama import ChatOllama
from ollama import ResponseError

from chat_export import export_chat_markdown
from document_library import DocumentLibrary, LibraryError
from qa import link_citations, preview_answer, resolve_answer, retrieve_passages, source_anchor, standalone_question, stream_answer
from settings import Settings

logger = logging.getLogger(__name__)


def render_page_as_image(file_path, page_number):
    with pymupdf.open(file_path) as doc:
        return doc.load_page(page_number).get_pixmap(dpi=150).tobytes()


def make_llm(settings, **options):
    return ChatOllama(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        client_kwargs={"timeout": 120.0, "trust_env": False, "follow_redirects": False},
        **options,
    )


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
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder

    return CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name=model_name), top_n=4)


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
    try:
        with httpx.Client(timeout=3, trust_env=False, follow_redirects=False) as client:
            response = client.get(f"{url}/api/tags")
            response.raise_for_status()
            models = response.json()["models"]
        names = {entry["name"] for entry in models}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return "unreachable"

    model_name = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    return "ready" if model_name in names else "missing_model"


st.set_page_config(page_title="PDF Intelligence", page_icon="📄", layout="wide")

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


# --- Custom CSS for Modern Sidebar and UI ---
st.markdown("""
    <style>
    /* Global Background and Font */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        color: #f1f5f9 !important;
    }

    /* Deep fix for any remaining white areas */
    body, [data-testid="stAppViewBlockContainer"], [data-testid="stHeader"], [data-testid="stFooter"], footer {
        background-color: transparent !important;
    }

    /* Force the main background to cover everything */
    .stApp {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
    }

    /* Modern Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
        padding-top: 1rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f8fafc !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em !important;
    }

    /* Sidebar Divider */
    hr {
        margin: 1.5rem 0 !important;
        border: 0 !important;
        border-top: 1px solid rgba(255, 255, 255, 0.1) !important;
    }

    /* Sidebar Tab Styling */
    [data-testid="stSidebarNav"] {
        background-color: transparent !important;
    }

    [data-testid="stSidebar"] [data-baseweb="tab-list"] {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border-radius: 12px !important;
        padding: 4px !important;
        gap: 4px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
    }

    [data-testid="stSidebar"] [data-baseweb="tab"] {
        border-radius: 8px !important;
        transition: all 0.2s ease !important;
        padding: 8px 12px !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
    }

    [data-testid="stSidebar"] [aria-selected="true"] {
        background-color: #3b82f6 !important;
        color: white !important;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.2) !important;
    }

    /* Sidebar Component Styling */
    .stSlider label, .stSelectbox label, .stRadio label, .stMultiSelect label {
        color: #e2e8f0 !important;
        font-weight: 500 !important;
        margin-bottom: 0.5rem !important;
    }

    .stSlider > div > div > div {
        background-color: #3b82f6 !important;
    }

    /* Custom Header in Sidebar */
    .sidebar-brand {
        font-size: 1.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
        text-align: left;
        padding-left: 0.5rem;
    }

    /* Sidebar Expander Styling */
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.3) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        color: #f1f5f9 !important;
    }

    /* Button Styling in Sidebar */
    [data-testid="stSidebar"] .stButton>button {
        width: 100% !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background: rgba(30, 41, 59, 0.5) !important;
        color: #f1f5f9 !important;
    }

    [data-testid="stSidebar"] .stButton>button:hover {
        transform: translateY(-1px) !important;
        background: rgba(30, 41, 59, 0.8) !important;
        border-color: #3b82f6 !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.15) !important;
    }

    /* Specific coloring for delete button */
    [data-testid="stSidebar"] button[kind="secondary"] {
        color: #fca5a5 !important;
    }

    [data-testid="stSidebar"] button[kind="secondary"]:hover {
        border-color: #ef4444 !important;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.15) !important;
    }

    /* Main Content Headers */
    h1 {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem !important;
    }

    /* Chat Message Enhancement */
    [data-testid="stChatMessage"] {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        margin-bottom: 1rem !important;
    }

    [data-testid="stChatInput"] {
        background-color: #1e293b !important;
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    </style>
    """, unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="sidebar-brand">PDF Intelligence</div>', unsafe_allow_html=True)
    settings_tab, library_tab, actions_tab = st.tabs(["Settings", "Library", "Actions"])

    with settings_tab:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
        top_p = st.slider("Top-p", 0.0, 1.0, 0.9, 0.05)
        max_tokens = st.slider("Max tokens", 64, 1024, 512, 32)

    with library_tab:
        selection_mode = st.radio("Query mode", ["All documents", "Selected documents"])
        selected_ids = []
        if selection_mode == "Selected documents" and documents:
            selected_ids = st.multiselect(
                "Select documents",
                options=list(documents),
                format_func=document_label,
                key="selected_doc_ids",
            )

        st.subheader("Indexed documents")
        if not documents:
            st.info("Index a PDF to build your library.")
        for document in documents.values():
            with st.expander(document_label(document.id)):
                st.caption(f"{document.page_count} page(s) · {document.chunk_count} passages")
                if document.summary:
                    st.caption("Summary of the opening pages")
                    st.write(document.summary)
                if document.bookmarks:
                    st.write(document.bookmarks)

        if library.pending_count():
            st.warning("Some documents have pending changes. They are excluded from searches.")
            if st.button("Retry cleanup", width="stretch"):
                try:
                    library.recover_pending()
                except Timeout:
                    st.warning("The library is busy. Try again after indexing completes.")
                else:
                    st.rerun()

    with actions_tab:
        st.subheader("Conversation")
        if st.button("Clear conversation", width="stretch"):
            st.session_state.chat_turns.clear()
            st.session_state["chat_start"] = 0
            st.session_state.pop("pending_chat", None)
            st.rerun()

        if st.session_state.chat_turns:
            st.download_button(
                "Download Markdown",
                data=export_chat_markdown(st.session_state.chat_turns, documents.keys()),
                file_name=f"chat_export_{int(time.time())}.md",
                mime="text/markdown",
                width="stretch",
                on_click="ignore",
            )

        st.subheader("Document removal")
        if documents:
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
        else:
            st.info("No documents to manage.")


st.title("Chat with your PDFs")

if settings.remote_ollama:
    st.warning("Remote inference is enabled. The configured Ollama service can receive questions and document excerpts.")
if ollama_status == "unreachable":
    st.warning(f"Cannot reach Ollama at {settings.ollama_url}. Start the Ollama app or run `ollama serve`.")
elif ollama_status == "missing_model":
    st.warning(f"Ollama is running. Install the configured model with `ollama pull {settings.ollama_model}`.")
else:
    st.caption(f"Ollama model ready · {settings.ollama_model}")

if not ollama_ready:
    st.button("Check Ollama again", on_click=check_ollama.clear)

for status, message in st.session_state.pop("library_messages", []):
    if status == "success":
        st.success(message)
    else:
        st.warning(message)

uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"pdf_uploads_{st.session_state.upload_version}",
)

if st.button("Index PDFs", disabled=not uploaded_files):
    count = 0
    messages = []
    with st.spinner("Indexing PDFs. The first run may download the embedding model."):
        for uploaded_file in uploaded_files:
            name = uploaded_file.name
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

            if not result.added:
                messages.append(("warning", f"{name} is already indexed as {result.document.filename}."))
                continue

            count += 1
            if ollama_ready and result.opening_text:
                try:
                    summary = generate_summary(result.opening_text, settings)
                    if isinstance(summary, str) and summary.strip():
                        library.store_summary(result.document.id, summary.strip())
                except Exception:
                    logger.exception("Could not store document summary")
                    messages.append(("warning", f"Could not save a summary for {name}. Its text is indexed."))

    if count:
        messages.insert(0, ("success", f"Indexed {count} new PDF(s)."))
    st.session_state.library_messages = messages
    st.session_state.upload_version += 1
    st.rerun()

scope = tuple(sorted(selected_ids if selection_mode == "Selected documents" else documents))
if not documents:
    st.info("Upload and index a text-based PDF to start.")
elif selection_mode == "Selected documents":
    if scope:
        st.info(f"Searching {len(scope)} selected document(s).")
    else:
        st.info("Select a document in the Library to ask a question.")
else:
    st.info("Searching all indexed documents.")


def create_retriever(document_ids):
    base_retriever = library.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 20 if settings.reranker_model else 4,
            "fetch_k": 30,
            "lambda_mult": 0.5,
            "filter": {"document_id": {"$in": list(document_ids)}},
        },
    )
    if not settings.reranker_model:
        return base_retriever

    from langchain_classic.retrievers import ContextualCompressionRetriever

    return ContextualCompressionRetriever(
        base_compressor=get_reranker(settings.reranker_model),
        base_retriever=base_retriever,
    )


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
                    st.image(image, caption=f"{filename} · PDF page {pdf_page}")


turns = st.session_state.chat_turns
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
                    rewrite_model = make_llm(settings, temperature=0, num_predict=128)
                    search_question = standalone_question(question, history, rewrite_model)
                filenames = {document_id: document_label(document_id) for document_id in scope}
                passages = retrieve_passages(create_retriever(scope), search_question, filenames)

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
