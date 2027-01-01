import time
from hashlib import sha256
from pathlib import Path

import httpx
import pymupdf
import streamlit as st
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError

from settings import Settings


def extract_toc(file_path):
    """Extract the PDF's bookmark outline."""
    with pymupdf.open(file_path) as doc:
        toc = doc.get_toc()
    if not toc:
        return "No bookmarks found in this PDF."
    return "\n".join(f"{'  ' * (level - 1)}- {title} (p. {page})" for level, title, page in toc)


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


def generate_summary(docs, settings):
    text = "\n\n".join(doc.page_content for doc in docs[:3])[:4000]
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
def get_vectorstore(data_dir, embedding_model):
    # Embeddings from different models cannot be compared in the same index.
    model_key = sha256(embedding_model.encode()).hexdigest()[:16]
    return Chroma(
        persist_directory=str(data_dir / "chroma" / model_key),
        embedding_function=LazyEmbeddings(embedding_model),
        client_settings=ChromaSettings(anonymized_telemetry=False),
    )


def pdf_path(data_dir: Path, filename: str) -> Path:
    # Use the supplied name as a display label, never directly as a disk path.
    storage_name = sha256(filename.encode()).hexdigest() + ".pdf"
    return data_dir / "uploads" / storage_name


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


def get_available_sources():
    try:
        metadatas = vectorstore.get(include=["metadatas"]).get("metadatas") or []
        return sorted({meta["source"] for meta in metadatas if meta and meta.get("source")})
    except Exception as error:
        st.warning(f"Could not read the document library. {error}")
        return []


def get_session_history():
    return StreamlitChatMessageHistory(key="langchain_messages")


st.set_page_config(page_title="PDF Intelligence", page_icon="📄", layout="wide")

try:
    settings = Settings.load()
except ValueError as error:
    st.error(f"Configuration error. {error}")
    st.stop()

vectorstore = get_vectorstore(settings.data_dir, settings.embedding_model)
ollama_status = check_ollama(settings.ollama_url, settings.ollama_model)
ollama_ready = ollama_status == "ready"

st.session_state.setdefault("summaries", {})
st.session_state.setdefault("tocs", {})
st.session_state.setdefault("page_previews", {})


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

# --- Sidebar Reorganization ---
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🤖 PDF Intelligence</div>', unsafe_allow_html=True)

    # Use tabs to group sidebar content logically
    sb_tab1, sb_tab2, sb_tab3 = st.tabs(["⚙️ Settings", "📚 Library", "📥 Actions"])

    with sb_tab1:
        st.subheader("Model Parameters")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Creativity: 0.0 is factual, 1.0 is creative."
        )

        top_p = st.slider(
            "Top-p",
            min_value=0.0,
            max_value=1.0,
            value=0.9,
            step=0.05,
            help="Nucleus sampling threshold."
        )

        max_tokens = st.slider(
            "Max tokens",
            min_value=50,
            max_value=1024,
            value=512,
            step=32,
            help="Maximum length of response."
        )

    with sb_tab2:
        st.subheader("Active Documents")
        available_sources = get_available_sources()

        selection_mode = st.radio(
            "Query Mode",
            ["All Documents", "Selected Documents"],
            index=0,
            help="Search across all files or a specific subset."
        )

        selected_sources = []
        if selection_mode == "Selected Documents":
            if not available_sources:
                st.warning("No documents found.")
            else:
                selected_sources = st.multiselect(
                    "Select file(s):",
                    available_sources,
                    default=[available_sources[0]] if available_sources else []
                )

        st.divider()
        st.subheader("Document Overview")
        if st.session_state.tocs:
            for filename, toc in st.session_state.tocs.items():
                with st.expander(f"📄 {filename}"):
                    if summary := st.session_state.summaries.get(filename):
                        st.caption("Summary of the opening pages")
                        st.write(summary)
                    st.write(toc)
        else:
            st.info("Index a PDF to see its bookmarks.")

    with sb_tab3:
        st.subheader("Conversation Management")
        if st.button("🗑️ Clear Conversation", width="stretch"):
            if "langchain_messages" in st.session_state:
                st.session_state.langchain_messages.clear()
            st.success("Conversation cleared!")
            st.rerun()

        st.divider()
        st.subheader("Export History")
        chat_history = get_session_history().messages
        if chat_history:
            # Markdown export
            md_export = "# Chat History\n\n"
            for msg in chat_history:
                role = "AI" if msg.type == "ai" else "Human"
                md_export += f"**{role}**: {msg.content}\n\n"

            st.download_button(
                label="📥 Download Markdown",
                data=md_export,
                file_name=f"chat_export_{int(time.time())}.md",
                mime="text/markdown",
                key="export_md",
                width="stretch",
                on_click="ignore",
            )
        else:
            st.info("No messages to export.")

        st.divider()
        st.subheader("Document Deletion")
        if available_sources:
            file_to_delete = st.selectbox("Select file to delete", available_sources, key="delete_select")
            if st.button(f"❌ Delete {file_to_delete}", type="secondary", width="stretch"):
                try:
                    ids_to_delete = []
                    results = vectorstore.get(where={"source": file_to_delete})
                    if results and results.get("ids"):
                        ids_to_delete = results["ids"]

                    if ids_to_delete:
                        vectorstore.delete(ids=ids_to_delete)
                        st.session_state.summaries.pop(file_to_delete, None)
                        st.session_state.tocs.pop(file_to_delete, None)
                        st.session_state.page_previews.clear()
                        st.success(f"Deleted {file_to_delete}.")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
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

uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
if notice := st.session_state.pop("ingestion_notice", None):
    count, messages = notice
    if count:
        st.success(f"Indexed {count} new PDF(s).")
    for message in messages:
        st.warning(message)

if st.button("Index PDFs", disabled=not uploaded_files):
    count = 0
    messages = []
    source_names = set(available_sources)
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=150)
    with st.spinner("Indexing PDFs. The first run may download the embedding model."):
        for uploaded_file in uploaded_files:
            name = uploaded_file.name
            if name in source_names:
                messages.append(f"{name} is already indexed. Use a distinct filename for another PDF.")
                continue

            path = pdf_path(settings.data_dir, name)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(uploaded_file.getbuffer())
                documents = [doc for doc in PyPDFLoader(path).load() if doc.page_content.strip()]
                if not documents:
                    messages.append(f"{name} has no extractable text.")
                    continue

                for doc in documents:
                    doc.metadata["source"] = name
                toc = extract_toc(path)
                vectorstore.add_documents(splitter.split_documents(documents))
            except Exception as error:
                messages.append(f"Could not index {name}. {error}")
                continue

            source_names.add(name)
            count += 1
            st.session_state.tocs[name] = toc
            if ollama_ready:
                try:
                    st.session_state.summaries[name] = generate_summary(documents, settings)
                except (ConnectionError, httpx.HTTPError, ResponseError):
                    messages.append(f"Ollama could not summarize {name}. Its text is indexed.")

    st.session_state.ingestion_notice = (count, messages)
    st.rerun()

selected_mode = selection_mode == "Selected Documents"
scope_has_documents = bool(selected_sources if selected_mode else available_sources)
active_filter = None
if selected_mode and selected_sources:
    active_filter = {"source": {"$in": selected_sources}}
    st.info(f"Searching {len(selected_sources)} selected document(s).")
elif selected_mode:
    st.info("Select a document in the Library to ask a question.")
elif not available_sources:
    st.info("Upload and index a text-based PDF to start.")
else:
    st.info("Searching all indexed documents.")


def create_retriever():
    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 20 if settings.reranker_model else 4,
            "fetch_k": 30,
            "lambda_mult": 0.5,
            "filter": active_filter,
        },
    )
    if not settings.reranker_model:
        return base_retriever

    from langchain_classic.retrievers import ContextualCompressionRetriever

    return ContextualCompressionRetriever(
        base_compressor=get_reranker(settings.reranker_model),
        base_retriever=base_retriever,
    )


system_prompt = (
    "You are a helpful assistant answering questions based on the provided document(s).\n"
    "Use only the retrieved context below to answer.\n"
    "If the information isn't in the context, say so clearly — do not guess or make up answers.\n"
    "Be concise, accurate, and use bullet points or numbering when it improves clarity.\n\n"
    "{context}"
)

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

def create_chat_chain():
    llm = make_llm(settings, temperature=temperature, top_p=top_p, num_predict=max_tokens)
    answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    retrieval_chain = create_retrieval_chain(create_retriever(), answer_chain)
    return RunnableWithMessageHistory(
        retrieval_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

# ─── Chat UI ───
for message in get_session_history().messages:
    with st.chat_message(message.type):
        st.markdown(message.content)

user_input = st.chat_input("Ask about the document(s)...", disabled=not (ollama_ready and scope_has_documents))

if user_input:
    with st.chat_message("human"):
        st.markdown(user_input)

    with st.chat_message("ai"):
        # We'll collect sources during the stream to display them at the end
        sources_container = []
        start_time = time.time()

        # This generator function will yield tokens for st.write_stream
        def get_stream():
            response_generator = create_chat_chain().stream(
                {"input": user_input},
                config={"configurable": {"session_id": "multi_pdf"}}
            )

            for chunk in response_generator:
                # 'context' chunks contain the retrieved documents
                if "context" in chunk:
                    sources_container.extend(chunk["context"])

                # 'answer' chunks contain the text tokens
                if "answer" in chunk:
                    yield chunk["answer"]

        try:
            with st.spinner("Searching and generating..."):
                st.write_stream(get_stream)
        except (ConnectionError, httpx.HTTPError, ResponseError):
            check_ollama.clear()
            st.error("Ollama could not finish the answer. Check that Ollama and the configured model are running.")
            st.stop()

        # Calculate generation time
        end_time = time.time()
        duration = end_time - start_time

        # Display Usage Metrics as a small caption to avoid major UI changes
        if sources_container:
            st.caption(f"{len(sources_container)} retrieved passages · {duration:.2f}s elapsed")

        # After streaming is complete, display the sources if any were found
        if sources_container:
            with st.expander("📄 Retrieved sources"):
                for i, doc in enumerate(sources_container, 1):
                    src = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", "?")
                    preview = doc.page_content[:350].replace("\n", " ").strip() + "..."
                    st.markdown(f"**{i}**  {src} — page {page}\n\n{preview}")

                    # PDF Previewer
                    # Unique key ensures buttons don't collide if same page is cited multiple times
                    preview_key = f"preview_{src}_{page}_{i}"
                    if st.button(f"🔍 Preview Page {page}", key=preview_key):
                        file_path = pdf_path(settings.data_dir, src)
                        if file_path.is_file():
                            if preview_key not in st.session_state.page_previews:
                                with st.spinner(f"Rendering page {page}..."):
                                    try:
                                        pg_num = int(page)
                                        image_bytes = render_page_as_image(file_path, pg_num)
                                        st.session_state.page_previews[preview_key] = image_bytes
                                    except (ValueError, TypeError, RuntimeError):
                                        st.error("Could not render the selected PDF page.")

                            if preview_key in st.session_state.page_previews and st.session_state.page_previews[preview_key]:
                                st.image(st.session_state.page_previews[preview_key], caption=f"Page {page} of {src}")
                        else:
                            st.error(f"Could not find file: {src}")
