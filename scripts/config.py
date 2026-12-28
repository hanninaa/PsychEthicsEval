"""Portable environment-based configuration; never store credentials in source."""
import os

BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "local")
EMBED_MODEL_PATH = os.getenv("EMBED_MODEL_PATH", "BAAI/bge-small-en-v1.5")
EMBED_POOLING = os.getenv("EMBED_POOLING", "cls")
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", BASE_URL)
EMBED_API_MODEL = os.getenv("EMBED_API_MODEL", "text-embedding-3-small")


def get_key():
    key = os.getenv("CHAT_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set CHAT_API_KEY or OPENAI_API_KEY before inference")
    return key


def get_embed_key():
    return os.getenv("EMBED_API_KEY") or get_key()
