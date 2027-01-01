# PDF Intelligence

Ask questions across one or more text-based PDFs. PDF Intelligence uses Streamlit for the interface, Chroma for passage retrieval, and Ollama to generate answers with retrieved source excerpts.

## Run locally

Use Python 3.11, [uv](https://docs.astral.sh/uv/getting-started/installation/), and [Ollama](https://ollama.com/download). The dependency lock installs a CPU build of PyTorch on Windows and Linux. Ollama can use compatible hardware acceleration independently.

From the project directory, install the locked Python dependencies.

```powershell
uv sync --locked --python 3.11
```

Start Ollama. On Windows the installed Ollama app usually starts its server automatically. To start a local-only server from a terminal, first quit the Ollama tray app if it is running, then use these PowerShell commands.

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_NO_CLOUD = "1"
ollama serve
```

In a second terminal, pull the default model and start Streamlit.

```powershell
ollama pull qwen2.5:1.5b
uv run --locked streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501), choose one or more PDFs, and click **Index PDFs**. The first indexing operation downloads the embedding model. Ask a question in chat, then expand **Retrieved sources** to see the matching passages.

## Configuration

The defaults work without an `.env` file. See [the example configuration](.env.example) for overrides. Environment variables take precedence over local file values.

| Setting | Default |
| --- | --- |
| `PDF_INTELLIGENCE_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `PDF_INTELLIGENCE_OLLAMA_MODEL` | `qwen2.5:1.5b` |
| `PDF_INTELLIGENCE_ALLOW_REMOTE_OLLAMA` | `false` |
| `PDF_INTELLIGENCE_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |
| `PDF_INTELLIGENCE_RERANKER_MODEL` | Empty, which uses MMR retrieval without a cross-encoder |
| `PDF_INTELLIGENCE_DATA_DIR` | `.pdf-intelligence/` |

To try reranking, set `PDF_INTELLIGENCE_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` and restart the app. It loads when you first search. Changing the embedding model creates a separate index, so re-index your PDFs for the new model.

If the app reports that it cannot reach Ollama, start the server and click **Check Ollama again**. If the server is reachable but the model is missing, use the displayed `ollama pull` command and recheck.

## Local data and project status

The app binds Streamlit to `127.0.0.1` and uses a single-user local library. Uploads, extracted text, embeddings, and Chroma data stay in the ignored `.pdf-intelligence/` directory with the default configuration. If you put a custom data directory inside the repository, add it to your local Git excludes. For a full reset, stop Streamlit and remove the app data directory after backing up anything you want to retain.

Chat and opening-page summaries use the same Ollama settings. Enabling remote Ollama permits that service to receive questions and document excerpts. Keep Ollama's cloud features disabled for local-only use. [Ollama FAQ](https://docs.ollama.com/faq)

This milestone establishes the runnable local prototype. Complete document deletion, history-aware retrieval, and persistent citations and previews are planned for subsequent milestones. Use text-based PDFs and distinct filenames for now. Chat transcripts can be exported as Markdown.
