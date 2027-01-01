"""Configuration for the local Streamlit entry point."""

import os
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"


def is_loopback(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    ollama_model: str
    remote_ollama: bool
    embedding_model: str
    reranker_model: str
    data_dir: Path

    @classmethod
    def load(cls) -> "Settings":
        file_values = dotenv_values(PROJECT_DIR / ".env", interpolate=False)

        def value(name: str, default: str = "") -> str:
            key = f"PDF_INTELLIGENCE_{name}"
            return (os.environ.get(key, file_values.get(key)) or "").strip() or default

        ollama_url = value("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
        url = urlsplit(ollama_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Set PDF_INTELLIGENCE_OLLAMA_URL to an HTTP(S) Ollama base URL without credentials.")
        # Accessing the parsed port also validates its format and range.
        port = url.port
        if port == 0:
            raise ValueError("Set PDF_INTELLIGENCE_OLLAMA_URL to a valid Ollama port.")

        ollama_model = value("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        remote_model = ollama_model.lower().endswith((":cloud", "-cloud"))
        remote_ollama = not is_loopback(url.hostname) or remote_model
        allow_remote = value("ALLOW_REMOTE_OLLAMA").lower() == "true"
        if remote_ollama and not allow_remote:
            raise ValueError(
                "Remote Ollama is disabled. Use a loopback URL and local model or explicitly enable "
                "PDF_INTELLIGENCE_ALLOW_REMOTE_OLLAMA in .env."
            )

        data_dir = Path(value("DATA_DIR", ".pdf-intelligence")).expanduser()
        return cls(
            ollama_url=ollama_url,
            ollama_model=ollama_model,
            remote_ollama=remote_ollama,
            embedding_model=value("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            reranker_model=value("RERANKER_MODEL"),
            data_dir=(PROJECT_DIR / data_dir).resolve(),
        )
