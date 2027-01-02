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

Open [the local app](http://127.0.0.1:8501). In the Library sidebar, choose one or more PDFs and click **Index PDFs**. The first indexing operation downloads the embedding model. Use **Search in** to switch between all indexed PDFs and only the PDFs you select.

Ask a question in chat, then follow up naturally. For example, after asking how long a permit is valid, ask “What about renewals?” The app uses recent turns to clarify the search question. Changing the set of documents being searched starts a fresh context for follow-ups.

Click an inline citation such as **S1** to jump to its source card. Each card shows the document name, one-based PDF page, and supporting excerpt. Use **Preview PDF page** to open the page from the chat. If the retrieved passages lack the requested information, the app says so.

Open a PDF in the Library to view its bookmarks or generate a summary of its opening pages. **Chat actions** contains Markdown export and conversation clearing. **Advanced settings** contains model controls.

Local Ollama answers use structured output for per-claim source labels. Cloud-tagged models use plain citation tags, which the app also checks against the retrieved passages. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Try the demo

Index the fictional [Cedar policy](examples/cedar-permit.pdf) and [Birch policy](examples/birch-permit.pdf) together.

1. Ask “Compare the garden permit renewal durations in Cedar and Birch.” Open either citation to see its policy on PDF page 2.
2. Select just Cedar. Ask “How many days is the initial garden permit valid?” Then ask “What about renewals?”
3. Ask “What is the email address of the Cedar permit office?” The policy does not specify one.

The [evaluation report](docs/evaluation.md) records the 14-question comparison of baseline retrieval and cross-encoder reranking. With local Ollama running, reproduce it using `uv run --locked python benchmark.py`.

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

The app binds Streamlit to `127.0.0.1` and uses a single-user local library. Uploaded PDFs, the SQLite catalog, summaries, and Chroma data live in the ignored `.pdf-intelligence/libraries/` directory by default. Each embedding model has its own library. If you configure another data directory inside the repository, add it to your local Git excludes.

Use text-based PDFs up to 50 MB per file. Uploading the same PDF bytes again reuses the existing library entry. Different PDFs with the same filename get separate entries, with short IDs in their labels. Corrupt, encrypted, empty, and image-only PDFs are reported individually while the rest of the batch can finish.

Use **Library → Manage library** to delete a PDF, its passages, bookmarks, and summary. Its source cards in the current transcript show that the document is unavailable. Markdown export includes answer text and the cited filenames and page numbers. Use **Clear conversation** to remove the transcript from the current session.

The catalog uses a fresh layout. To bring back material indexed by an earlier prototype, re-upload the original PDFs or explicitly select saved copies from the earlier upload directory. For a full reset, stop Streamlit and remove the app data directory after backing up anything you want to retain.

Chat and opening-page summaries use the same Ollama settings. Enabling remote Ollama permits that service to receive questions and document excerpts. Keep Ollama's cloud features disabled for local-only use. [Ollama FAQ](https://docs.ollama.com/faq)

The library and its metadata persist across restarts. Chat turns and source cards last for the current browser session. An interrupted answer can be retried from the chat.

Run the document library and question-answering regression tests with `uv run --locked python -m unittest discover -s tests`.
